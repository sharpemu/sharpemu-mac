// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Acm;
using Xunit;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// The shared-ring mix (every filter channel that reads one cached mono history ring mixed in one pass) and the
/// skipped transforms of all-zero data (SHARPEMU_ACM_REVERB_SHARED_MIX, SHARPEMU_ACM_REVERB_ZERO_FFT) against the
/// reference job: the same bits in every output, tail and history, the same result codes, and each shortcut really
/// taken (or refused, where the one-by-one order matters).
/// </summary>
[Collection(AcmStateCollection.Name)]
public sealed class AcmReverbSharedMixTests
{
    private static readonly AcmExports.ReverbPaths Off = new(SharedMix: false, ZeroFft: false);
    private static readonly AcmExports.ReverbPaths On = new(SharedMix: true, ZeroFft: true);

    [Theory]
    [InlineData(2, AcmConvolution.FormatHalf, false)]
    [InlineData(2, AcmConvolution.FormatHalf, true)]
    [InlineData(3, AcmConvolution.FormatHalf, true)]
    [InlineData(4, AcmConvolution.FormatHalf, false)]
    [InlineData(4, AcmConvolution.FormatHalf, true)]
    [InlineData(4, AcmConvolution.FormatFloat, true)]
    [InlineData(6, AcmConvolution.FormatHalf, true)]
    [InlineData(7, AcmConvolution.FormatFloat, false)]
    public void SharedMix_IsTakenAndMatchesTheReferenceBitForBit(int filterChannels, uint format, bool packedSizes)
    {
        var outputs = new[]
        {
            new AcmReverbOutputSpec(filterChannels, 10, format, 0.5f, GainTable: true, PartitionSizes: packedSizes),
            new AcmReverbOutputSpec(1, 4, format ^ 1, 1f),
        };
        var counts = RunAgainstReference(filterChannels, outputs, roundDown: false, out _);
        Assert.True(counts.On.SharedMixes > 0, "the shared mix was never taken");
        Assert.True(counts.On.SharedRefusals == 0, $"refused: {AcmReverbStats.LastSharedMixRefusal}");
        Assert.True(counts.On.ZeroTransforms > 0, "no transform of zeros was skipped");
        Assert.Equal((0L, 0L, 0L), counts.Off);
    }

    /// <summary>
    /// Under the control a guest worker runs with (flush-to-zero, denormals-are-zero), and with rounding down, where
    /// a transform of +0 is not +0 everywhere: the zero shortcut must then stay off, and the bits still match.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SharedMix_MatchesTheReferenceUnderTheGuestFloatingPointControl(bool roundDown)
    {
        if (!GuestFloatingPointControl.IsSupported)
        {
            return;
        }

        var outputs = new[]
        {
            new AcmReverbOutputSpec(4, 10, AcmConvolution.FormatHalf, 0.75f, GainTable: true, PartitionSizes: true),
            new AcmReverbOutputSpec(2, 6, AcmConvolution.FormatFloat, -1.25f),
        };
        var counts = RunAgainstReference(4, outputs, roundDown, out var flushed);
        Assert.True(flushed, "The thread did not take the guest's control, so the check proved nothing.");
        Assert.True(counts.On.SharedMixes > 0);
        if (roundDown)
        {
            Assert.Equal(0, counts.On.ZeroTransforms);
        }
        else
        {
            Assert.True(counts.On.ZeroTransforms > 0);
        }
    }

    [Fact]
    public void ZeroTransforms_AreZeroAndOffWhenRoundingDown()
    {
        foreach (var n in new[] { 16, 256, 1024 })
        {
            var real = Enumerable.Repeat(1f, n).ToArray();
            var imaginary = Enumerable.Repeat(1f, n).ToArray();
            AcmConvolution.ForwardBlock(new float[n], real, imaginary);
            Assert.True(AcmConvolution.IsPositiveZero(real) && AcmConvolution.IsPositiveZero(imaginary), $"forward {n}");

            var samples = Enumerable.Repeat(1f, n * 2).ToArray();
            AcmConvolution.InverseBlockPlanar(new float[n], new float[n], samples);
            Assert.True(AcmConvolution.IsPositiveZero(samples), $"inverse planar {n}");
            samples.AsSpan().Fill(1f);
            AcmConvolution.InverseBlock(new float[n * 2], samples);
            Assert.True(AcmConvolution.IsPositiveZero(samples), $"inverse {n}");
        }

        Assert.False(AcmConvolution.IsPositiveZero([0f, -0f]));
        Assert.True(AcmConvolution.ZeroTransformsToZero());
        if (GuestFloatingPointControl.IsSupported)
        {
            using (GuestFloatingPointControl.Enter(roundDown: false))
            {
                Assert.True(AcmConvolution.ZeroTransformsToZero());
            }

            using (GuestFloatingPointControl.Enter(roundDown: true))
            {
                Assert.False(AcmConvolution.ZeroTransformsToZero());
            }
        }
    }

    /// <summary>
    /// A channel's output or tail written over what a later channel of the same output reads: the one-by-one mix reads
    /// the written bytes, so the shared mix must not be taken, and the bits (and result codes) must match.
    /// </summary>
    [Theory]
    [InlineData("filter")]
    [InlineData("impulse-entry")]
    [InlineData("tail-pointer")]
    [InlineData("tail-over-filter")]
    public void SharedMix_IsRefusedWhenAnOutputOverlapsALaterChannelsReads(string target)
    {
        var outputs = new[] { new AcmReverbOutputSpec(2, 8, AcmConvolution.FormatFloat, 0.5f) };
        var reference = new AcmReverbJob(9, 64, 8, 1, AcmConvolution.FormatFloat, outputs);
        var cached = new AcmReverbJob(9, 64, 8, 1, AcmConvolution.FormatFloat, outputs);
        foreach (var job in new[] { reference, cached })
        {
            var layout = job.Outputs[0];
            switch (target)
            {
                case "filter":
                    job.Redirect(0, 0, layout.FilterBases[1]);
                    break;
                case "impulse-entry":
                    job.Redirect(0, 0, layout.ImpulseEntries[1]);
                    break;
                case "tail-pointer":
                    job.Redirect(0, 0, layout.Tails);
                    break;
                default:
                    job.Redirect(0, 0, layout.FilterBases[1] + 64, tail: true);
                    break;
            }
        }

        var cache = new AcmSpectrumCache();
        var before = AcmReverbStats.ThreadCounts;
        for (var block = 0; block < 12; block++)
        {
            reference.NextInput();
            cached.NextInput();
            var expected = reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false));
            var actual = cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache, On));
            Assert.Equal(expected, actual);
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, cached.Memory, $"{target}, block {block}");
        }

        var after = AcmReverbStats.ThreadCounts;
        Assert.True(after.SharedRefusals > before.SharedRefusals, "the overlap was not refused");
    }

    /// <summary>
    /// A later channel's tail cannot be read: the one-by-one mix writes the channels before it and then fails; the
    /// shared mix must leave the same memory and return the same code.
    /// </summary>
    [Fact]
    public void SharedMix_FailsLikeTheOneByOneMixOnAnUnreadableTail()
    {
        var outputs = new[] { new AcmReverbOutputSpec(4, 6, AcmConvolution.FormatHalf, 1f) };
        var reference = new AcmReverbJob(4, 64, 6, 1, AcmConvolution.FormatHalf, outputs);
        var cached = new AcmReverbJob(4, 64, 6, 1, AcmConvolution.FormatHalf, outputs);
        var cache = new AcmSpectrumCache();
        for (var block = 0; block < 10; block++)
        {
            if (block == 5)
            {
                reference.Redirect(0, 2, 0x10, tail: true);
                cached.Redirect(0, 2, 0x10, tail: true);
            }

            reference.NextInput();
            cached.NextInput();
            var expected = reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false));
            var actual = cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache, On));
            Assert.Equal(block < 5, expected == 0);
            Assert.Equal(expected, actual);
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, cached.Memory, $"block {block}");
        }
    }

    /// <summary>
    /// The title moves a filter channel to a rebuilt copy, makes two channels read one filter, and rewrites single
    /// values of filters and the ring between blocks: each must be seen on the next block.
    /// </summary>
    [Fact]
    public void SharedMix_FollowsMovedSharedAndRewrittenFilters()
    {
        var outputs = new[] { new AcmReverbOutputSpec(4, 8, AcmConvolution.FormatHalf, 0.5f, GainTable: true) };
        var reference = new AcmReverbJob(21, 64, 8, 1, AcmConvolution.FormatHalf, outputs);
        var cached = new AcmReverbJob(21, 64, 8, 1, AcmConvolution.FormatHalf, outputs);
        var cache = new AcmSpectrumCache();
        var random = new System.Random(8);
        var before = AcmReverbStats.ThreadCounts;
        for (var block = 0; block < 40; block++)
        {
            foreach (var job in new[] { reference, cached })
            {
                if (block == 10)
                {
                    job.MoveFilter(0, 1, 0.375f);
                }
                else if (block == 20)
                {
                    job.ShareFilter(0, from: 0, to: 3);
                }
                else if (block == 30)
                {
                    job.MoveFilter(0, 0, -0.25f);
                }
            }

            if (block % 3 == 2)
            {
                var (spectrum, value, sample) = (random.Next(64), random.Next(1 << 20), (float)random.NextDouble() - 0.5f);
                reference.Poke(spectrum, value, sample);
                cached.Poke(spectrum, value, sample);
            }

            reference.NextInput(silent: block is >= 14 and < 26);
            cached.NextInput(silent: block is >= 14 and < 26);
            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            Assert.Equal(0, cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache, On)));
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, cached.Memory, $"block {block}");
        }

        var after = AcmReverbStats.ThreadCounts;
        Assert.Equal(40, after.SharedMixes - before.SharedMixes);
    }

    private static ((long ZeroTransforms, long SharedMixes, long SharedRefusals) On,
        (long ZeroTransforms, long SharedMixes, long SharedRefusals) Off) RunAgainstReference(
        int filterChannels, AcmReverbOutputSpec[] outputs, bool roundDown, out bool flushed)
    {
        const int Partitions = 12;
        var seed = (filterChannels * 31) + (int)outputs[0].Format + (roundDown ? 7 : 0);
        var reference = new AcmReverbJob(seed, 64, Partitions, 1, AcmConvolution.FormatHalf, outputs);
        var on = new AcmReverbJob(seed, 64, Partitions, 1, AcmConvolution.FormatHalf, outputs);
        var off = new AcmReverbJob(seed, 64, Partitions, 1, AcmConvolution.FormatHalf, outputs);
        var onCache = new AcmSpectrumCache();
        var offCache = new AcmSpectrumCache();
        var random = new System.Random(seed);
        (long, long, long) onCounts = default;
        (long, long, long) offCounts = default;
        flushed = !roundDown;
        for (var block = 0; block < 60; block++)
        {
            // Loud, then long enough a silence that the ring holds only zeros, then loud again.
            var silent = block is >= 15 and < 40;
            foreach (var job in new[] { reference, on, off })
            {
                job.NextInput(silent: silent);
            }

            if (block % 7 == 6)
            {
                var (spectrum, value, sample) = (random.Next(64), random.Next(1 << 20), (float)random.NextDouble() - 0.5f);
                foreach (var job in new[] { reference, on, off })
                {
                    job.Poke(spectrum, value, sample);
                }
            }

            int expected;
            int actualOn;
            int actualOff;
            using (GuestFloatingPointControl.IsSupported ? GuestFloatingPointControl.Enter(roundDown) : null)
            {
                if (GuestFloatingPointControl.IsSupported)
                {
                    flushed = GuestFloatingPointControl.SubnormalsReadAsZero();
                }

                expected = reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false));
                var start = AcmReverbStats.ThreadCounts;
                actualOn = on.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, onCache, On));
                onCounts = Add(onCounts, Subtract(AcmReverbStats.ThreadCounts, start));
                start = AcmReverbStats.ThreadCounts;
                actualOff = off.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, offCache, Off));
                offCounts = Add(offCounts, Subtract(AcmReverbStats.ThreadCounts, start));
            }

            Assert.Equal(0, expected);
            Assert.Equal(expected, actualOn);
            Assert.Equal(expected, actualOff);
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, off.Memory, $"block {block}, off");
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, on.Memory, $"block {block}, on");
        }

        return (onCounts, offCounts);

        static (long, long, long) Subtract((long, long, long) left, (long, long, long) right) =>
            (left.Item1 - right.Item1, left.Item2 - right.Item2, left.Item3 - right.Item3);

        static (long, long, long) Add((long, long, long) left, (long, long, long) right) =>
            (left.Item1 + right.Item1, left.Item2 + right.Item2, left.Item3 + right.Item3);
    }
}
