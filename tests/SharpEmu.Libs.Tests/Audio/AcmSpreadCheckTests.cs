// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Acm;
using Xunit;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// The reverb cache with its check spread over several jobs (SHARPEMU_ACM_REVERB_CHECK_BLOCKS): the same output while the
/// title leaves its filters and rings alone, a rewrite seen at once, any other change after that many jobs at most.
/// </summary>
[Collection(AcmStateCollection.Name)]
public sealed class AcmSpreadCheckTests
{
    private const int N = 256;
    private const int Partitions = 80;
    private const int Spread = 8;
    private const int SpectrumBytes = N * 4;

    private static readonly AcmExports.ReverbPaths Spreading = AcmExports.DefaultReverbPaths with { CheckBlocks = Spread };

    private static AcmReverbJob NewJob(int filters = 1) => new(
        41, N, Partitions, 1, AcmConvolution.FormatHalf,
        [new AcmReverbOutputSpec(filters, Partitions, AcmConvolution.FormatHalf, 0.5f, GainTable: true)]);

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void AJobWhoseSpectraStayTheTitlesOwnWritesTheReferencesBits(int filters)
    {
        var reference = NewJob(filters);
        var exact = NewJob(filters);
        var spread = NewJob(filters);
        var exactCache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        var spreadCache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        for (var block = 0; block < Partitions + 20; block++)
        {
            // Past the ring's end and through a silence.
            var silent = block is > 30 and < 50;
            foreach (var job in new[] { reference, exact, spread })
            {
                job.NextInput(silent: silent);
            }

            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            Assert.Equal(0, exact.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, true, exactCache, AcmExports.DefaultReverbPaths)));
            Assert.Equal(0, spread.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, true, spreadCache, Spreading)));
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, spread.Memory, $"block {block}");
        }

        Assert.InRange(spread.Memory.ComparedBytes, 1, exact.Memory.ComparedBytes / 3);
    }

    [Fact]
    public void AChangeAnywhereInAFilterIsFoundWithinTheSpread()
    {
        var layout = Enumerable.Repeat(SpectrumBytes, Partitions).ToArray();
        for (var partition = 0; partition < Partitions; partition++)
        {
            var job = NewJob();
            var filter = job.Outputs[0].FilterBases[0];
            var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
            var entry = cache.TryAcquire(
                AcmSpectrumCache.Kind.Filter, filter, Partitions * SpectrumBytes, AcmConvolution.FormatHalf)!;
            Assert.True(cache.Refresh(job.Memory, entry, layout, out _, Spread));
            // The last value of the partition: no place that is looked at every time.
            Assert.True(job.Memory.TryWrite(filter + (ulong)(((partition + 1) * SpectrumBytes) - 2), [0x12, 0x34]));
            var calls = 0;
            bool hit;
            do
            {
                Assert.True(cache.Refresh(job.Memory, entry, layout, out hit, Spread));
                calls++;
            }
            while (hit && calls <= Spread);

            Assert.False(hit, $"partition {partition} was not found in {calls} checks");
            Assert.InRange(calls, 1, Spread);
            var guest = new byte[Partitions * SpectrumBytes];
            Assert.True(job.Memory.TryRead(filter, guest));
            Assert.Equal(guest, entry.Raw);
            cache.Release(entry);
        }
    }

    [Fact]
    public void AFilterFilledAnewIsSeenByTheNextJob()
    {
        var reference = NewJob();
        var spread = NewJob();
        var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        var random = new System.Random(3);
        for (var block = 0; block < 24; block++)
        {
            if (block % 5 == 4)
            {
                var bytes = new byte[Partitions * SpectrumBytes];
                for (var i = 0; i < bytes.Length; i += 2)
                {
                    BitConverter.TryWriteBytes(bytes.AsSpan(i), (Half)(random.NextDouble() - 0.5));
                }

                Assert.True(reference.Memory.TryWrite(reference.Outputs[0].FilterBases[0], bytes));
                Assert.True(spread.Memory.TryWrite(spread.Outputs[0].FilterBases[0], bytes));
            }

            reference.NextInput();
            spread.NextInput();
            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            Assert.Equal(0, spread.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, true, cache, Spreading)));
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, spread.Memory, $"block {block}");
        }
    }

    // sceAcm_FFT writes a filter a few partitions at a time: the next check compares everything, whoever's turn it is.
    [Fact]
    public void AWriteTheEmulatorMadeIsSeenByTheNextCheck()
    {
        var job = NewJob();
        var filter = job.Outputs[0].FilterBases[0];
        var layout = Enumerable.Repeat(SpectrumBytes, Partitions).ToArray();
        var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        var entry = cache.TryAcquire(
            AcmSpectrumCache.Kind.Filter, filter, Partitions * SpectrumBytes, AcmConvolution.FormatHalf)!;
        Assert.True(cache.Refresh(job.Memory, entry, layout, out _, Spread));
        // Far from the part whose turn comes next.
        var changed = filter + (ulong)((Partitions - 3) * SpectrumBytes) + 100;
        Assert.True(job.Memory.TryWrite(changed, [0x12, 0x34]));
        cache.Rewritten(filter - 0x1000, 0x1000);
        Assert.True(cache.Refresh(job.Memory, entry, layout, out var hit, Spread));
        Assert.True(hit);
        cache.Rewritten(changed, 2);
        Assert.True(cache.Refresh(job.Memory, entry, layout, out hit, Spread));
        Assert.False(hit);
        cache.Release(entry);
    }

    // Partitions of a ring that no job compared or wrote come into use when a longer filter does.
    [Fact]
    public void ARingPartitionThatWasNeverCheckedIsComparedInFull()
    {
        var job = NewJob();
        var (ring, _, _) = job.Spectra[0];
        var layout = Enumerable.Repeat(SpectrumBytes, Partitions).ToArray();
        var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        var entry = cache.TryAcquire(
            AcmSpectrumCache.Kind.History, ring, Partitions * SpectrumBytes, AcmConvolution.FormatHalf)!;
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, 40, out _, Spread));
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, 40, out var hit, Spread));
        Assert.True(hit);
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, Partitions, out hit, Spread));
        Assert.False(hit);
        var guest = new byte[Partitions * SpectrumBytes];
        Assert.True(job.Memory.TryRead(ring, guest));
        Assert.Equal(guest, entry.Raw);
        cache.Release(entry);
    }

    [Theory]
    [InlineData(null, 1)]
    [InlineData("8", 8)]
    [InlineData("0", null)]
    [InlineData("33", null)]
    [InlineData("on", null)]
    public void TheSwitchTakesOneToThirtyTwo(string? value, int? expected)
    {
        if (expected is { } blocks)
        {
            Assert.Equal(blocks, LiveSwitches.ParseAcmCheckBlocksEnvironment(value));
        }
        else
        {
            Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParseAcmCheckBlocksEnvironment(value));
        }
    }
}
