// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE;
using SharpEmu.Libs.Acm;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// The optimised convolution reverb against the reference it replaced (<see cref="AcmConvReverbReference"/>): every
/// kernel performs the reference's floating-point operations in the same order, so the outputs, tails and histories
/// must be the same bits. The one allowed difference is the bit pattern of a NaN (a - b and a + (-b) can return
/// differently signed NaNs); a NaN must still meet a NaN.
/// </summary>
[Collection(AcmStateCollection.Name)]
public sealed class AcmConvReverbEquivalenceTests
{
    private readonly ITestOutputHelper _output;

    public AcmConvReverbEquivalenceTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void HalfToSingle_MatchesTheScalarConversionForEveryHalf()
    {
        for (var bits = 0; bits <= ushort.MaxValue; bits += 8)
        {
            var lanes = new uint[8];
            for (var lane = 0; lane < 8; lane++)
            {
                lanes[lane] = (uint)(bits + lane);
            }

            var narrow = AcmConvolution.HalfToSingle(Vector128.Create(lanes.AsSpan(0, 4)));
            var wide = AcmConvolution.HalfToSingle(Vector256.Create(lanes));
            for (var lane = 0; lane < 8; lane++)
            {
                var expected = (float)BitConverter.UInt16BitsToHalf((ushort)lanes[lane]);
                if (lane < 4)
                {
                    AssertSameValue(expected, narrow[lane], $"half 0x{lanes[lane]:X4} (128)");
                }

                AssertSameValue(expected, wide[lane], $"half 0x{lanes[lane]:X4} (256)");
            }
        }
    }

    [Fact]
    public void HalfToSingleSpan_WidensEveryHalfExactly()
    {
        // An odd count leaves a scalar tail after the vector loop.
        var halves = new byte[(ushort.MaxValue + 1) * 2 - 2];
        for (var bits = 0; bits < halves.Length / 2; bits++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(halves.AsSpan(bits * 2), (ushort)bits);
        }

        var singles = new float[halves.Length / 2];
        AcmConvolution.HalfToSingle(halves, singles);
        for (var bits = 0; bits < singles.Length; bits++)
        {
            AssertSameValue((float)BitConverter.UInt16BitsToHalf((ushort)bits), singles[bits], $"half 0x{bits:X4}");
        }
    }

    /// <summary>
    /// Single to half against the scalar conversion: every half's own value, the values around the middle between it and
    /// the next one (where the rounding turns), and a sweep over all singles, infinities and NaNs included.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SingleToHalf_IsTheScalarConversion(bool guestControl)
    {
        if (guestControl && !GuestFloatingPointControl.IsSupported)
        {
            return;
        }

        var singles = new List<uint>();
        for (var bits = 0; bits <= ushort.MaxValue; bits++)
        {
            var value = BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf((ushort)bits));
            var next = BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf((ushort)Math.Min(bits + 1, ushort.MaxValue)));
            var middle = value + ((next - value) / 2);
            singles.AddRange([value, middle - 1, middle, middle + 1]);
        }

        for (var bits = 0UL; bits <= uint.MaxValue; bits += 4099)
        {
            singles.Add((uint)bits);
        }

        while (singles.Count % 4 != 0)
        {
            singles.Add(0);
        }

        var source = singles.ToArray();
        var expected = new uint[source.Length];
        var actual = new uint[source.Length];
        using (guestControl ? GuestFloatingPointControl.Enter() : null)
        {
            for (var i = 0; i < source.Length; i++)
            {
                expected[i] = BitConverter.HalfToUInt16Bits((Half)BitConverter.UInt32BitsToSingle(source[i]));
            }

            for (var i = 0; i < source.Length; i += 4)
            {
                AcmConvolution.SingleToHalf(Vector128.Create(source.AsSpan(i, 4)).AsSingle()).CopyTo(actual.AsSpan(i));
            }
        }

        for (var i = 0; i < source.Length; i++)
        {
            if (expected[i] != actual[i])
            {
                Assert.Fail($"single 0x{source[i]:X8}: expected 0x{expected[i]:X4}, got 0x{actual[i]:X4}");
            }
        }
    }

    /// <summary>Split and interleaved spectra: each bin's two values, for counts with and without a scalar tail.</summary>
    [Theory]
    [InlineData(AcmConvolution.FormatHalf, 256)]
    [InlineData(AcmConvolution.FormatHalf, 7)]
    [InlineData(AcmConvolution.FormatFloat, 256)]
    [InlineData(AcmConvolution.FormatFloat, 7)]
    public void DeinterleaveAndWriteBins_KeepEveryValue(uint format, int bins)
    {
        var spectrum = RandomSpectrum(new System.Random(bins), bins, format);
        var split = new float[bins * 2];
        AcmConvolution.Deinterleave(spectrum, format, split);
        for (var bin = 0; bin < bins; bin++)
        {
            for (var part = 0; part < 2; part++)
            {
                var index = (2 * bin) + part;
                var value = format == AcmConvolution.FormatFloat
                    ? BinaryPrimitives.ReadSingleLittleEndian(spectrum.AsSpan(index * 4))
                    : (float)BinaryPrimitives.ReadHalfLittleEndian(spectrum.AsSpan(index * 2));
                AssertSameValue(value, split[(part * bins) + bin], $"bin {bin}, part {part}");
            }
        }

        var written = new byte[spectrum.Length];
        AcmConvolution.WriteBins(split.AsSpan(0, bins), split.AsSpan(bins), format, written);
        Assert.Equal(spectrum, written);
    }

    /// <summary>
    /// The conversion under the control an export runs with (see <see cref="GuestFloatingPointControl"/>): a subnormal
    /// half must not be read as zero, and rounding down must not turn a positive zero negative.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HalfToSingle_IsExactUnderTheGuestFloatingPointControl(bool roundDown)
    {
        if (!GuestFloatingPointControl.IsSupported)
        {
            return;
        }

        const int Count = ushort.MaxValue + 1;
        var expected = new float[Count];
        var halves = new byte[Count * 2];
        for (var bits = 0; bits < Count; bits++)
        {
            expected[bits] = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
            BinaryPrimitives.WriteUInt16LittleEndian(halves.AsSpan(bits * 2), (ushort)bits);
        }

        var narrow = new float[Count];
        var wide = new float[Count];
        var span = new float[Count];
        var lanes = new uint[8];
        bool flushed;
        using (GuestFloatingPointControl.Enter(roundDown))
        {
            flushed = GuestFloatingPointControl.SubnormalsReadAsZero();
            for (var bits = 0; bits < Count; bits += 8)
            {
                for (var lane = 0; lane < 8; lane++)
                {
                    lanes[lane] = (uint)(bits + lane);
                }

                AcmConvolution.HalfToSingle(Vector128.Create(lanes.AsSpan(0, 4))).CopyTo(narrow.AsSpan(bits));
                AcmConvolution.HalfToSingle(Vector128.Create(lanes.AsSpan(4, 4))).CopyTo(narrow.AsSpan(bits + 4));
                AcmConvolution.HalfToSingle(Vector256.Create(lanes)).CopyTo(wide.AsSpan(bits));
            }

            AcmConvolution.HalfToSingle(halves, span);
        }

        Assert.True(flushed, "The thread did not take the guest's control, so the check proved nothing.");
        for (var bits = 0; bits < Count; bits++)
        {
            AssertSameValue(expected[bits], narrow[bits], $"half 0x{bits:X4} (128)");
            AssertSameValue(expected[bits], wide[bits], $"half 0x{bits:X4} (256)");
            AssertSameValue(expected[bits], span[bits], $"half 0x{bits:X4} (span)");
        }
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(8)]
    [InlineData(32)]
    [InlineData(2048)]
    [InlineData(8192)]
    public void Transform_IsTheTextbookLoopBitForBit(int size)
    {
        var random = new System.Random(size);
        foreach (var inverse in new[] { false, true })
        {
            var re = new float[size];
            var im = new float[size];
            for (var i = 0; i < size; i++)
            {
                re[i] = (float)((random.NextDouble() * 2) - 1);
                im[i] = (float)((random.NextDouble() * 2) - 1);
            }

            var expectedRe = re.ToArray();
            var expectedIm = im.ToArray();
            AcmConvReverbReference.Transform(expectedRe, expectedIm, inverse);
            AcmConvolution.Transform(re, im, inverse);
            Assert.Equal(Bits(expectedRe), Bits(re));
            Assert.Equal(Bits(expectedIm), Bits(im));
        }
    }

    [Theory]
    [InlineData(16)]
    [InlineData(1024)]
    [InlineData(4096)]
    public void ForwardAndInverseBlocks_AreTheReferenceBitForBit(int n)
    {
        var random = new System.Random(n);
        var block = Enumerable.Range(0, n).Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray();
        var expectedReal = new float[n];
        var expectedImaginary = new float[n];
        var real = new float[n];
        var imaginary = new float[n];
        AcmConvReverbReference.ForwardBlock(block, expectedReal, expectedImaginary);
        AcmConvolution.ForwardBlock(block, real, imaginary);
        Assert.Equal(Bits(expectedReal), Bits(real));
        Assert.Equal(Bits(expectedImaginary), Bits(imaginary));

        var interleaved = new float[n * 2];
        for (var k = 0; k < n; k++)
        {
            interleaved[2 * k] = real[k];
            interleaved[(2 * k) + 1] = imaginary[k] * 0.5f;
            expectedImaginary[k] = imaginary[k] * 0.5f;
        }

        var expectedSamples = new float[n * 2];
        var samples = new float[n * 2];
        AcmConvReverbReference.InverseBlock(expectedReal, expectedImaginary, expectedSamples);
        AcmConvolution.InverseBlock(interleaved, samples);
        Assert.Equal(Bits(expectedSamples), Bits(samples));

        var planar = new float[n * 2];
        AcmConvolution.InverseBlockPlanar(expectedReal, expectedImaginary, planar);
        Assert.Equal(Bits(expectedSamples), Bits(planar));
    }

    [Fact]
    public void MultiplyAccumulatePlanar_IsTheInterleavedKernelBitForBit()
    {
        var random = new System.Random(13);
        foreach (var inputFormat in new[] { AcmConvolution.FormatFloat, AcmConvolution.FormatHalf })
        {
            foreach (var filterFormat in new[] { AcmConvolution.FormatFloat, AcmConvolution.FormatHalf })
            {
                foreach (var bins in new[] { 1, 3, 4, 5, 8, 9, 255, 1024 })
                {
                    foreach (var gain in new[] { 1f, 0.37f, -2.5f, 0f, 3e38f })
                    {
                        var input = RandomSpectrum(random, bins, inputFormat);
                        var filter = RandomSpectrum(random, bins, filterFormat);
                        var expected = Enumerable.Range(0, bins * 2).Select(_ => (float)random.NextDouble()).ToArray();
                        var real = new float[bins];
                        var imaginary = new float[bins];
                        for (var bin = 0; bin < bins; bin++)
                        {
                            real[bin] = expected[2 * bin];
                            imaginary[bin] = expected[(2 * bin) + 1];
                        }

                        var x = new float[bins * 2];
                        var h = new float[bins * 2];
                        AcmConvolution.Deinterleave(input, inputFormat, x);
                        AcmConvolution.Deinterleave(filter, filterFormat, h);
                        AcmConvolution.MultiplyAccumulate(input, inputFormat, filter, filterFormat, gain, expected);
                        AcmConvolution.MultiplyAccumulatePlanar(
                            x.AsSpan(0, bins), x.AsSpan(bins), h.AsSpan(0, bins), h.AsSpan(bins), gain, real, imaginary);
                        for (var bin = 0; bin < bins; bin++)
                        {
                            AssertSameValue(expected[2 * bin], real[bin], $"bin {bin} real, {bins} bins, gain {gain}");
                            AssertSameValue(expected[(2 * bin) + 1], imaginary[bin], $"bin {bin} imaginary");
                        }

                        var samples = new float[bins * 4];
                        var planarSamples = new float[bins * 4];
                        if (bins >= 2 && (bins & (bins - 1)) == 0)
                        {
                            AcmConvolution.InverseBlock(expected, samples);
                            AcmConvolution.InverseBlockPlanar(real, imaginary, planarSamples);
                            Assert.Equal(Bits(samples), Bits(planarSamples));
                        }
                    }
                }
            }
        }
    }

    [Fact]
    public void MultiplyAccumulate_IsTheScalarReferenceBitForBit()
    {
        var random = new System.Random(11);
        foreach (var inputFormat in new[] { AcmConvolution.FormatFloat, AcmConvolution.FormatHalf })
        {
            foreach (var filterFormat in new[] { AcmConvolution.FormatFloat, AcmConvolution.FormatHalf })
            {
                foreach (var bins in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 31, 64, 255, 1024 })
                {
                    foreach (var gain in new[] { 1f, 0.37f, -2.5f, 0f })
                    {
                        var input = RandomSpectrum(random, bins, inputFormat);
                        var filter = RandomSpectrum(random, bins, filterFormat);
                        var expected = Enumerable.Range(0, bins * 2).Select(_ => (float)random.NextDouble()).ToArray();
                        var actual = expected.ToArray();
                        AcmConvReverbReference.MultiplyAccumulate(input, inputFormat, filter, filterFormat, gain, expected);
                        AcmConvolution.MultiplyAccumulate(input, inputFormat, filter, filterFormat, gain, actual);
                        Assert.Equal(Bits(expected), Bits(actual));
                    }
                }
            }
        }
    }

    [Fact]
    public void IsFiniteSpectrum_FindsEveryNonFiniteValueTheReferenceFinds()
    {
        var random = new System.Random(5);
        foreach (var format in new[] { AcmConvolution.FormatFloat, AcmConvolution.FormatHalf })
        {
            foreach (var bins in new[] { 1, 3, 4, 8, 15, 16, 17, 33, 100, 1024 })
            {
                for (var position = -1; position < bins * 2; position += position < 0 ? 1 : Math.Max(1, bins / 5))
                {
                    var spectrum = RandomSpectrum(random, bins, format);
                    if (position >= 0)
                    {
                        WriteValue(spectrum, format, position, position % 3 == 0 ? float.NaN :
                            position % 3 == 1 ? float.PositiveInfinity : float.NegativeInfinity);
                    }

                    Assert.Equal(
                        AcmConvReverbReference.IsFiniteSpectrum(spectrum, format),
                        AcmConvolution.IsFiniteSpectrum(spectrum, format));
                    Assert.Equal(position < 0, AcmConvolution.IsFiniteSpectrum(spectrum, format));
                }
            }
        }
    }

    public static IEnumerable<object[]> RandomJobs()
    {
        for (var seed = 1; seed <= 48; seed++)
        {
            yield return [seed];
        }
    }

    [Theory]
    [MemberData(nameof(RandomJobs))]
    public void SharedInput_MatchesTheReferenceOnRandomJobs(int seed)
    {
        var random = new System.Random(seed * 7919);
        var blockSize = new[] { 16, 32, 64, 256, 1024 }[random.Next(5)];
        var partitions = random.Next(1, 9);
        var channels = new[] { 1, 1, 2, 2, 4, 6 }[random.Next(6)];
        var format = (uint)random.Next(2);
        var outputs = new List<AcmReverbOutputSpec>();
        for (var index = random.Next(1, 4); index > 0; index--)
        {
            var impulseChannels = channels == 1 ? new[] { 1, 2, 4 }[random.Next(3)] : random.Next(2) == 0 ? 1 : channels;
            outputs.Add(new AcmReverbOutputSpec(
                impulseChannels,
                random.Next(1, partitions + 3),
                (uint)random.Next(2),
                Gain: new[] { 1f, 0.5f, 0f, -1.25f }[random.Next(4)],
                GainTable: random.Next(2) == 0,
                PartitionSizes: random.Next(2) == 0,
                NonFinitePartition: random.Next(4) == 0 ? random.Next(partitions + 2) : -1));
        }

        var outputGains = random.Next(3) != 0;
        var nonFiniteInput = random.Next(6) == 0;
        var reference = new AcmReverbJob(seed, blockSize, partitions, channels, format, outputs, outputGains);
        var optimised = new AcmReverbJob(seed, blockSize, partitions, channels, format, outputs, outputGains);
        var cached = new AcmReverbJob(seed, blockSize, partitions, channels, format, outputs, outputGains);
        var cache = new AcmSpectrumCache();
        Assert.Equal(reference.Memory.Storage, optimised.Memory.Storage);
        for (var block = 0; block < (2 * partitions) + 3; block++)
        {
            // Silence now and then, so whole rings of zero partitions build up and the cached job skips them.
            var silent = random.Next(3) == 0;
            reference.NextInput(nonFiniteInput, silent);
            optimised.NextInput(nonFiniteInput, silent);
            cached.NextInput(nonFiniteInput, silent);
            if (random.Next(4) == 0)
            {
                // The title rewrites a filter or a ring between blocks: the cache must see it.
                var (spectrum, value, sample) = (random.Next(64), random.Next(1 << 20), (float)random.NextDouble() - 0.5f);
                reference.Poke(spectrum, value, sample);
                optimised.Poke(spectrum, value, sample);
                cached.Poke(spectrum, value, sample);
            }

            var expected = reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false));
            var actual = optimised.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache: null));
            var actualCached = cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache));
            Assert.Equal(0, expected);
            Assert.Equal(expected, actual);
            Assert.Equal(expected, actualCached);
            AssertSameMemory(reference.Memory, optimised.Memory, $"seed {seed}, block {block}");
            AssertSameMemory(reference.Memory, cached.Memory, $"seed {seed}, block {block}, cached");
        }
    }

    /// <summary>
    /// Whole jobs in the half format under the control an export runs with: both sides see flush-to-zero and
    /// denormals-are-zero, as they do in a game, and must still write the same bits.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(6)]
    public void SharedInput_MatchesTheReferenceUnderTheGuestFloatingPointControl(int seed)
    {
        if (!GuestFloatingPointControl.IsSupported)
        {
            return;
        }

        var outputs = new[]
        {
            new AcmReverbOutputSpec(2, 4, AcmConvolution.FormatHalf, 0.75f, GainTable: true),
            new AcmReverbOutputSpec(1, 4, AcmConvolution.FormatHalf, PartitionSizes: true),
        };
        var reference = new AcmReverbJob(seed, 64, 4, 2, AcmConvolution.FormatHalf, outputs);
        var optimised = new AcmReverbJob(seed, 64, 4, 2, AcmConvolution.FormatHalf, outputs);
        for (var block = 0; block < 7; block++)
        {
            reference.NextInput();
            optimised.NextInput();
            int expected;
            int actual;
            bool flushed;
            using (GuestFloatingPointControl.Enter())
            {
                flushed = GuestFloatingPointControl.SubnormalsReadAsZero();
                expected = reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false));
                actual = optimised.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true));
            }

            Assert.True(flushed, "The thread did not take the guest's control, so the check proved nothing.");
            Assert.Equal(0, expected);
            Assert.Equal(expected, actual);
            AssertSameMemory(reference.Memory, optimised.Memory, $"seed {seed}, block {block}");
        }
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void SharedInput_MatchesTheReferenceWithSpecialPartitionGains(float special)
    {
        foreach (var format in new[] { AcmConvolution.FormatFloat, AcmConvolution.FormatHalf })
        {
            var outputs = new[]
            {
                new AcmReverbOutputSpec(2, 6, format, 0.75f, FixedPartitionGains: [1f, special, 0.5f]),
                new AcmReverbOutputSpec(1, 6, format ^ 1, FixedPartitionGains: [0.25f, 1f, special, 2f]),
            };
            var reference = new AcmReverbJob(3, 64, 6, 2, format, outputs);
            var optimised = new AcmReverbJob(3, 64, 6, 2, format, outputs);
            for (var block = 0; block < 8; block++)
            {
                reference.NextInput();
                optimised.NextInput();
                Assert.Equal(
                    reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)),
                    optimised.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true)));
                AssertSameMemory(reference.Memory, optimised.Memory, $"gain {special}, block {block}");
            }
        }
    }

    /// <summary>
    /// A long ring fed silence fills with zero partitions, which the cached job skips; a filter and a ring rewritten
    /// by the title are read again. Every block must still be the reference bit for bit, with in-place compares, with
    /// memory that cannot compare (every call reads), with a cache that keeps the ring and evicts filters all the time,
    /// and with one too small to keep anything.
    /// </summary>
    [Theory]
    [InlineData(AcmConvolution.FormatHalf, true, AcmSpectrumCache.DefaultBudgetBytes)]
    [InlineData(AcmConvolution.FormatFloat, true, AcmSpectrumCache.DefaultBudgetBytes)]
    [InlineData(AcmConvolution.FormatHalf, false, AcmSpectrumCache.DefaultBudgetBytes)]
    [InlineData(AcmConvolution.FormatHalf, true, 40L * 1024)]
    [InlineData(AcmConvolution.FormatHalf, true, 1L)]
    public void SharedInput_CachedJobMatchesTheReferenceThroughSilenceAndRewrites(uint format, bool compare, long budget)
    {
        var outputs = new[]
        {
            new AcmReverbOutputSpec(2, 24, format, 0.5f, GainTable: true, PartitionSizes: true),
            new AcmReverbOutputSpec(1, 32, format ^ 1, 1f),
        };
        var reference = new AcmReverbJob(11, 64, 32, 1, format, outputs);
        var cached = new AcmReverbJob(11, 64, 32, 1, format, outputs);
        cached.Memory.SupportsCompare = compare;
        var cache = new AcmSpectrumCache(budget);
        var random = new System.Random(5);
        for (var block = 0; block < 120; block++)
        {
            // Loud, then a long silence (the ring empties), then loud again.
            var silent = block is >= 20 and < 90;
            reference.NextInput(silent: silent);
            cached.NextInput(silent: silent);
            if (block % 17 == 16)
            {
                var (spectrum, value, sample) = (random.Next(64), random.Next(1 << 20), (float)random.NextDouble());
                reference.Poke(spectrum, value, sample);
                cached.Poke(spectrum, value, sample);
            }

            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            Assert.Equal(0, cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache)));
            AssertSameMemory(reference.Memory, cached.Memory, $"block {block}");
        }

        // The ring (64 bins x 32 partitions, half) is 24 KB cached: below that nothing is kept, compared or skipped.
        var ringCached = budget >= 24 * 1024;
        Assert.Equal(compare && ringCached, cached.Memory.Compares > 0);
        Assert.Equal(ringCached, cache.ZeroPartitionsSkipped > 0);
        Assert.True(cache.Bytes <= budget, $"cache holds {cache.Bytes} bytes");
        Assert.Equal(cache.FootprintOfEntries(), cache.Bytes);
    }

    /// <summary>
    /// Partitions of silence in an impulse response are not mixed, and the output stays the reference's; with a history
    /// that is not finite they are, as a zero times an infinity is not zero.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    [InlineData(2, true)]
    public void SharedInput_SkipsFilterPartitionsOfZeros(int filters, bool nonFinite)
    {
        const int N = 64;
        const int Partitions = 6;
        var outputs = new[] { new AcmReverbOutputSpec(filters, Partitions, AcmConvolution.FormatHalf) };
        var reference = new AcmReverbJob(17, N, Partitions, 1, AcmConvolution.FormatHalf, outputs);
        var cached = new AcmReverbJob(17, N, Partitions, 1, AcmConvolution.FormatHalf, outputs);
        var spectrumBytes = N * AcmConvolution.BinBytes(AcmConvolution.FormatHalf);
        foreach (var job in new[] { reference, cached })
        {
            foreach (var filter in job.Outputs[0].FilterBases)
            {
                // The last two of six: the silence that fills up an impulse response.
                Assert.True(job.Memory.TryWrite(filter + (ulong)(4 * spectrumBytes), new byte[2 * spectrumBytes]));
            }
        }

        var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        for (var block = 0; block < Partitions + 2; block++)
        {
            reference.NextInput();
            cached.NextInput();
            if (nonFinite)
            {
                foreach (var job in new[] { reference, cached })
                {
                    Assert.True(job.Memory.TryWrite(
                        job.InputBlock(0) + 40, BitConverter.GetBytes(float.PositiveInfinity)));
                }
            }

            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            Assert.Equal(0, cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache)));
            AssertSameMemory(reference.Memory, cached.Memory, $"block {block}");
        }

        // Blocks 4 and later mix the fifth partition, blocks 5 and later the sixth.
        Assert.Equal(nonFinite ? 0 : 7 * filters, cache.ZeroPartitionsSkipped);
    }

    [Fact]
    public void CanSkipZeroHistory_RefusesANegativeZeroAccumulatorAndAnOverflowingScale()
    {
        var accumulator = new float[16];
        bool? known = false;
        Assert.True(AcmExports.CanSkipZeroHistory(1f, 4f, accumulator, ref known));

        // -0 + (+0) is +0, so a skip would keep a sign the mix clears.
        accumulator[5] = -0f;
        known = null;
        Assert.False(AcmExports.CanSkipZeroHistory(1f, 4f, accumulator, ref known));
        Assert.True(known);

        // gain * h may overflow to infinity, and 0 * infinity is NaN.
        accumulator[5] = 0f;
        known = null;
        Assert.False(AcmExports.CanSkipZeroHistory(float.MaxValue, 4f, accumulator, ref known));
        Assert.False(AcmExports.CanSkipZeroHistory(2f, float.MaxValue, accumulator, ref known));
        Assert.True(AcmExports.CanSkipZeroHistory(1e19f, 1e18f, accumulator, ref known));
    }

    /// <summary>
    /// Rounding down, +0 + -0 is -0, so a mix of zeros can turn a +0 accumulator value into -0: the skip must be
    /// refused (the cached job wrote +0 where the reference wrote -0 before this was checked).
    /// </summary>
    [Fact]
    public void CanSkipZeroHistory_RefusesWhenRoundingDown()
    {
        if (!GuestFloatingPointControl.IsSupported)
        {
            return;
        }

        var accumulator = new float[16];
        bool? known = false;
        bool roundingDown;
        float mixed;
        using (GuestFloatingPointControl.Enter(roundDown: true))
        {
            roundingDown = !AcmExports.CanSkipZeroHistory(1f, 4f, accumulator, ref known);
            // What the skipped mix would have done to a +0 accumulator value: +0 + ((+0 * h) - (+0 * h)).
            mixed = accumulator[0] + ((accumulator[1] * 4f) - (accumulator[2] * 4f));
        }

        Assert.True(roundingDown);
        Assert.Equal(0x8000_0000u, BitConverter.SingleToUInt32Bits(mixed));
    }

    [Fact]
    public void SpectrumFacts_AreExact()
    {
        Assert.True(AcmConvolution.IsZero([0f, -0f, 0f, 0f, -0f, 0f, 0f, 0f, -0f]));
        Assert.False(AcmConvolution.IsZero([0f, -0f, 0f, 0f, -0f, 0f, 0f, 0f, float.Epsilon]));
        Assert.False(AcmConvolution.IsZero([0f, 1e-30f, 0f]));
        Assert.True(AcmConvolution.ContainsNegativeZero([0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, -0f]));
        Assert.False(AcmConvolution.ContainsNegativeZero([0f, 1f, -2f, 3f, 4f, 5f, 6f, 7f, 0f]));
        Assert.Equal(9f, AcmConvolution.MaxMagnitude([1f, -2f, 3f, -9f, 4f, 0f, -0f, 8f, 2f]));
        Assert.Equal(11f, AcmConvolution.MaxMagnitude([1f, -2f, 3f, -9f, 4f, 0f, -0f, 8f, -11f]));
        Assert.Equal(0f, AcmConvolution.MaxMagnitude([-0f, 0f]));
    }

    /// <summary>
    /// Milliseconds per call of the reference and the optimised job at the job shapes Demon's Souls runs. Skipped
    /// (passes) unless SHARPEMU_ACM_BENCH=1; run it in the x64 process to measure what the game pays under Rosetta 2.
    /// SHARPEMU_ACM_BENCH_JOBS=N rotates the calls over N jobs (one shared cache, budget large enough for all), so
    /// their data comes from memory rather than the core's caches, as in a game; SHARPEMU_ACM_BENCH_SHAPE=text runs only
    /// the shapes whose name contains it; SHARPEMU_ACM_BENCH_SILENT=1 feeds
    /// stretches of silence (loud 150 blocks, silent 100), so rings hold zero partitions as they do in a game.
    /// SHARPEMU_ACM_STATS=1 adds the per-phase split of the cached arms. The cached job is timed with the exact
    /// shortcuts off and on (<see cref="AcmExports.ReverbPaths"/>), in the order off, on, on, off.
    /// </summary>
    [Fact]
    public void Benchmark_ReportsMillisecondsPerCall()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH") != "1")
        {
            return;
        }

        var jobs = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH_JOBS"), out var count) ? count : 1;
        var silent = Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH_SILENT") == "1";
        _output.WriteLine(
            $"arch={RuntimeInformation.ProcessArchitecture} vector128={Vector128.IsHardwareAccelerated} " +
            $"vector256={Vector256.IsHardwareAccelerated} jobs={jobs} silent={silent}");
        var off = new AcmExports.ReverbPaths(SharedMix: false, ZeroFft: false);
        var only = Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH_SHAPE");
        foreach (var shape in AcmReverbBenchShapes.All)
        {
            if (only is not null && !shape.Name.Contains(only, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            if (jobs == 1)
            {
                var reference = Measure(shape, 1, silent, ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false), out _);
                var optimised = Measure(
                    shape, 1, silent, ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache: null), out _);
                _output.WriteLine($"{shape.Name}: reference {reference:F4} ms/call, optimised {optimised:F4} ms/call");
            }

            var budget = jobs == 1 ? AcmSpectrumCache.DefaultBudgetBytes : 1L << 30;
            var offCache = new AcmSpectrumCache(budget);
            var onCache = new AcmSpectrumCache(budget);
            var (offMs, onMs, offSplit, onSplit) = MeasurePair(
                shape,
                jobs,
                silent,
                ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, offCache, off),
                ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, onCache, AcmExports.DefaultReverbPaths));
            _output.WriteLine(
                $"{shape.Name}: cached median ms/call, calls alternated: off {offMs:F4}, on {onMs:F4} ({offMs / onMs:F2}x)");
            if (offSplit is not null)
            {
                _output.WriteLine($"  off split (mean): {offSplit}");
                _output.WriteLine($"  on  split (mean): {onSplit}");
            }

            if (Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH_XOR_COMPARE") == "1")
            {
                // The same job and paths, with the memory's compare kernel as the only difference.
                var plainCache = new AcmSpectrumCache(budget);
                var xorCache = new AcmSpectrumCache(budget);
                var (plainMs, xorMs, plainSplit, xorSplit) = MeasurePair(
                    shape,
                    jobs,
                    silent,
                    ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, plainCache),
                    ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, xorCache),
                    (job, arm) => job.Memory.XorCompare = arm == 1);
                _output.WriteLine(
                    $"{shape.Name}: compare kernel median ms/call: SequenceEqual {plainMs:F4}, xor-or {xorMs:F4} " +
                    $"({plainMs / xorMs:F2}x)");
                if (plainSplit is not null)
                {
                    _output.WriteLine($"  SequenceEqual split (mean): {plainSplit}");
                    _output.WriteLine($"  xor-or split (mean): {xorSplit}");
                }
            }
        }
    }

    private static double Measure(
        AcmReverbBenchShape shape, int jobCount, bool silent, Func<CpuContext, int> export, out string? split)
    {
        var (ms, _, splitOf, _) = MeasurePair(shape, jobCount, silent, export, null);
        split = splitOf;
        return ms;
    }

    // Times two implementations call by call, alternating (each on its own twin jobs), so machine load moves both
    // alike; returns the median ms per call of each and, with SHARPEMU_ACM_STATS=1, the per-phase split (mean ms).
    private static (double First, double Second, string? FirstSplit, string? SecondSplit) MeasurePair(
        AcmReverbBenchShape shape,
        int jobCount,
        bool silent,
        Func<CpuContext, int> first,
        Func<CpuContext, int>? second,
        Action<AcmReverbJob, int>? configure = null)
    {
        var arms = second is null ? new[] { first } : new[] { first, second };
        var jobs = arms.Select((_, arm) => Enumerable.Range(1, jobCount)
                // Each job at its own guest addresses, as a game's voices are (the cache is keyed by address).
                .Select(seed => new AcmReverbJob(
                    seed, shape.BlockSize, shape.Partitions, shape.Channels, shape.Format, shape.Outputs,
                    baseAddress: 0x2_0000_0000UL + ((ulong)seed << 32)))
                .Select(job =>
                {
                    configure?.Invoke(job, arm);
                    return job;
                })
                .ToArray())
            .ToArray();
        var blocks = new int[jobCount];
        var times = arms.Select(_ => new List<double>()).ToArray();
        var phaseSums = arms.Select(_ => new double[(int)AcmReverbStats.Phase.Count]).ToArray();
        var counts = arms.Select(_ => new long[4]).ToArray();
        var turn = 0;
        var total = Stopwatch.StartNew();
        var timing = false;
        while (true)
        {
            if (!timing && total.Elapsed.TotalSeconds >= 0.75 && turn >= jobCount * shape.Partitions)
            {
                // Warmed up past tiered compilation with every ring filled: time from here.
                timing = true;
                total.Restart();
            }
            else if (timing && total.Elapsed.TotalSeconds >= 3)
            {
                break;
            }

            var index = turn++ % jobCount;
            var quiet = silent && blocks[index]++ % 250 >= 150;
            for (var arm = 0; arm < arms.Length; arm++)
            {
                var job = jobs[arm][index];
                job.NextInput(silent: quiet);
                AcmReverbStats.TakePhases();
                AcmReverbStats.TakePartitionCounts();
                var skippedBefore = AcmReverbStats.ThreadCounts.ZeroTransforms;
                var start = Stopwatch.GetTimestamp();
                Assert.Equal(0, job.Run(arms[arm]));
                var ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                var (phases, compared) = AcmReverbStats.TakePhases();
                var (mixed, skipped) = AcmReverbStats.TakePartitionCounts();
                if (!timing)
                {
                    continue;
                }

                times[arm].Add(ms);
                for (var phase = 0; phase < phases.Length; phase++)
                {
                    phaseSums[arm][phase] += phases[phase];
                }

                counts[arm][0] += compared;
                counts[arm][1] += mixed;
                counts[arm][2] += skipped;
                counts[arm][3] += AcmReverbStats.ThreadCounts.ZeroTransforms - skippedBefore;
            }
        }

        string? Split(int arm)
        {
            if (!AcmReverbStats.Enabled)
            {
                return null;
            }

            double calls = times[arm].Count;
            return string.Join(' ', Enum.GetValues<AcmReverbStats.Phase>().Where(phase => phase != AcmReverbStats.Phase.Count)
                       .Select(phase => $"{phase}={phaseSums[arm][(int)phase] / calls:F4}")) +
                   $" untimed={(times[arm].Sum() - phaseSums[arm].Sum()) / calls:F4} " +
                   $"compared_kb={counts[arm][0] / 1024.0 / calls:F0} mixed={counts[arm][1] / calls:F0} " +
                   $"zero_skipped={counts[arm][2] / calls:F0} zero_transforms={counts[arm][3] / calls:F2} calls={calls}";
        }

        double Median(int arm)
        {
            var sorted = times[arm].Order().ToArray();
            return sorted[sorted.Length / 2];
        }

        return arms.Length == 1
            ? (Median(0), 0, Split(0), null)
            : (Median(0), Median(1), Split(0), Split(1));
    }

    private static byte[] RandomSpectrum(System.Random random, int bins, uint format)
    {
        var bytes = new byte[bins * AcmConvolution.BinBytes(format)];
        for (var i = 0; i < bins * 2; i++)
        {
            WriteValue(bytes, format, i, (float)((random.NextDouble() * 2) - 1) * 4);
        }

        return bytes;
    }

    private static void WriteValue(byte[] spectrum, uint format, int index, float value)
    {
        if (format == AcmConvolution.FormatFloat)
        {
            BinaryPrimitives.WriteSingleLittleEndian(spectrum.AsSpan(index * 4), value);
        }
        else
        {
            BinaryPrimitives.WriteHalfLittleEndian(spectrum.AsSpan(index * 2), (Half)value);
        }
    }

    private static uint[] Bits(float[] values) => values.Select(BitConverter.SingleToUInt32Bits).ToArray();

    private static void AssertSameValue(float expected, float actual, string what)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{what}: expected NaN, got {actual}");
            return;
        }

        Assert.True(
            BitConverter.SingleToUInt32Bits(expected) == BitConverter.SingleToUInt32Bits(actual),
            $"{what}: expected {expected} (0x{BitConverter.SingleToUInt32Bits(expected):X8}), " +
            $"got {actual} (0x{BitConverter.SingleToUInt32Bits(actual):X8})");
    }

    // Byte for byte, except that a NaN may meet a NaN of another pattern: as a half inside a half-format history,
    // as a float everywhere else the job writes (float histories, output blocks, tails).
    internal static void AssertSameMemory(AcmArrayMemory expectedMemory, AcmArrayMemory actualMemory, string what)
    {
        var expected = expectedMemory.Storage;
        var actual = actualMemory.Storage;
        Assert.Equal(expected.Length, actual.Length);
        for (var offset = 0; offset < expected.Length; offset += 4)
        {
            var left = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan(offset));
            var right = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(offset));
            if (left == right)
            {
                continue;
            }

            var same = expectedMemory.HoldsHalves(offset)
                ? SameHalf((ushort)left, (ushort)right) && SameHalf((ushort)(left >> 16), (ushort)(right >> 16))
                : float.IsNaN(BitConverter.UInt32BitsToSingle(left)) && float.IsNaN(BitConverter.UInt32BitsToSingle(right));
            Assert.True(same, $"{what}: memory differs at +0x{offset:X}: expected 0x{left:X8}, got 0x{right:X8}");
        }

        static bool SameHalf(ushort left, ushort right) =>
            left == right ||
            (Half.IsNaN(BitConverter.UInt16BitsToHalf(left)) && Half.IsNaN(BitConverter.UInt16BitsToHalf(right)));
    }
}

internal sealed record AcmReverbBenchShape(
    string Name, int BlockSize, int Partitions, int Channels, uint Format, AcmReverbOutputSpec[] Outputs);

internal static class AcmReverbBenchShapes
{
    // The shapes Demon's Souls (v01.005) runs, from SHARPEMU_LOG_ACM=1 (acm.conv_reverb_shape): one mono half-format
    // input of 248 partitions of 1024 bins feeding one output, with partition gain tables and packed partition sizes
    // (taken here as all full, the most work).
    public static readonly AcmReverbBenchShape[] All =
    [
        new("DS: block 1024, 248 partitions, mono half input, stereo filter of 248 partitions", 1024, 248, 1,
            AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(2, 248, AcmConvolution.FormatHalf, 0.5f, GainTable: true, PartitionSizes: true,
                FixedPartitionGains: [1f], FullPartitionSizes: true)]),
        new("DS: block 1024, 248 partitions, mono half input, 4-channel filter of 135 partitions", 1024, 248, 1,
            AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(4, 135, AcmConvolution.FormatHalf, 0.5f, GainTable: true, PartitionSizes: true,
                FixedPartitionGains: [1f], FullPartitionSizes: true)]),
        new("DS: block 1024, 248 partitions, mono half input, mono filter of 1 partition", 1024, 248, 1,
            AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(1, 1, AcmConvolution.FormatHalf, 0.5f, GainTable: true, PartitionSizes: true,
                FixedPartitionGains: [1f], FullPartitionSizes: true)]),
        new("float spectra: block 1024, 248 partitions, mono input, stereo filter", 1024, 248, 1,
            AcmConvolution.FormatFloat,
            [new AcmReverbOutputSpec(2, 248, AcmConvolution.FormatFloat, 0.5f, GainTable: true)]),
        // An open-world title's: one mono room per job, blocks of the audio output's 256-sample grain, whole partitions.
        new("room: block 256, 68 partitions, mono half", 256, 68, 1, AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(1, 68, AcmConvolution.FormatHalf, GainTable: true)]),
        new("room: block 256, 400 partitions, mono half", 256, 400, 1, AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(1, 400, AcmConvolution.FormatHalf, GainTable: true)]),
        new("room: block 256, 68 partitions, mono float", 256, 68, 1, AcmConvolution.FormatFloat,
            [new AcmReverbOutputSpec(1, 68, AcmConvolution.FormatFloat, GainTable: true)]),
    ];
}
