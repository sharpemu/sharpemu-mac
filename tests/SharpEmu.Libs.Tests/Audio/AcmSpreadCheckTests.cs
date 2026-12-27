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

    // Partitions of a ring that no job compared or wrote come into use when a longer filter does. The value that differs
    // lies outside the part whose turn it is and the places that are looked at every time.
    [Fact]
    public void ARingPartitionThatWasNeverCheckedIsComparedInFull()
    {
        var (job, ring, cache, entry, layout) = RingOfZeros();
        Assert.True(job.Memory.TryWrite(ring + UnsampledValue, [0x12, 0x34]));
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, 40, out _, Spread));
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, 40, out var hit, Spread));
        Assert.True(hit);
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, Partitions, out hit, Spread));
        Assert.False(hit);
        AssertHoldsTheGuestsBytes(job, ring, entry);
        cache.Release(entry);
    }

    // The job right after the emulator's write mixes other partitions only: the one that was written is still compared in
    // full when a job uses it again.
    [Fact]
    public void AWriteOutsideTheMixedPartitionsIsSeenWhenTheyAreUsedAgain()
    {
        var (job, ring, cache, entry, layout) = RingOfZeros();
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, Partitions, out var hit, Spread));
        Assert.True(hit);
        Assert.True(job.Memory.TryWrite(ring + UnsampledValue, [0x12, 0x34]));
        cache.Rewritten(ring + UnsampledValue, 2);
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, 40, out hit, Spread));
        Assert.True(hit);
        Assert.True(cache.RefreshRing(job.Memory, entry, layout, 0, Partitions, out hit, Spread));
        Assert.False(hit);
        AssertHoldsTheGuestsBytes(job, ring, entry);
        cache.Release(entry);
    }

    /// <summary>
    /// A job that finds its ring's entry busy writes the newest partition from a private copy; the jobs after it must not
    /// mix the partition of the lap before, which the entry still holds. The two partitions are given the same first line,
    /// as two blocks that differ only in high frequencies could have: that is a place every check looks at.
    /// </summary>
    [Fact]
    public void AJobOnAPrivateCopyOfABusyRingIsSeenByTheNextJobs()
    {
        var reference = NewJob();
        var spread = NewJob();
        var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        var ring = spread.Spectra[0].Address;
        for (var block = 0; block < 3 * Partitions; block++)
        {
            reference.NextInput();
            spread.NextInput();
            var busy = block > Partitions && block % 11 == 0;
            var newest = ring + (ulong)(NewestPartition(spread) * SpectrumBytes);
            var firstLine = new byte[64];
            Assert.True(spread.Memory.TryRead(newest, firstLine));
            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            using (busy ? new BusyRing(cache, ring) : null)
            {
                Assert.Equal(0, spread.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, true, cache, Spreading)));
            }

            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, spread.Memory, $"block {block}");
            if (busy)
            {
                Assert.True(reference.Memory.TryWrite(newest, firstLine));
                Assert.True(spread.Memory.TryWrite(newest, firstLine));
            }
        }
    }

    /// <summary>Another job, on its own thread, that holds a ring's cache entry until this is disposed.</summary>
    private sealed class BusyRing : IDisposable
    {
        private readonly ManualResetEventSlim _done = new();
        private readonly Thread _holder;

        public BusyRing(AcmSpectrumCache cache, ulong ring)
        {
            using var held = new ManualResetEventSlim();
            AcmSpectrumCache.Entry? entry = null;
            _holder = new Thread(() =>
            {
                entry = cache.TryAcquire(
                    AcmSpectrumCache.Kind.History, ring, Partitions * SpectrumBytes, AcmConvolution.FormatHalf);
                held.Set();
                _done.Wait();
                if (entry is not null)
                {
                    cache.Release(entry);
                }
            }) { IsBackground = true };
            _holder.Start();
            Assert.True(held.Wait(TimeSpan.FromSeconds(20)));
            Assert.NotNull(entry);
        }

        public void Dispose()
        {
            _done.Set();
            Assert.True(_holder.Join(TimeSpan.FromSeconds(20)));
            _done.Dispose();
        }
    }

    // In partition 60 of 80: part 6 of 8, and between two of the places a check of the whole ring looks at.
    private const ulong UnsampledValue = (60 * SpectrumBytes) + 100;

    private static (AcmReverbJob Job, ulong Ring, AcmSpectrumCache Cache, AcmSpectrumCache.Entry Entry, int[] Layout) RingOfZeros()
    {
        var job = NewJob();
        var ring = job.Spectra[0].Address;
        Assert.True(job.Memory.TryWrite(ring, new byte[Partitions * SpectrumBytes]));
        var cache = new AcmSpectrumCache(AcmSpectrumCache.DefaultBudgetBytes);
        var entry = cache.TryAcquire(
            AcmSpectrumCache.Kind.History, ring, Partitions * SpectrumBytes, AcmConvolution.FormatHalf)!;
        return (job, ring, cache, entry, Enumerable.Repeat(SpectrumBytes, Partitions).ToArray());
    }

    private static void AssertHoldsTheGuestsBytes(AcmReverbJob job, ulong address, AcmSpectrumCache.Entry entry)
    {
        var guest = new byte[Partitions * SpectrumBytes];
        Assert.True(job.Memory.TryRead(address, guest));
        Assert.Equal(guest, entry.Raw);
    }

    // The partition the job's next block goes to: the one before the current one, from the ring's end at the start.
    private static int NewestPartition(AcmReverbJob job)
    {
        var state = new byte[8];
        Assert.True(job.Memory.TryRead(job.Request().InputAddress + 0x10, state));
        var current = BitConverter.ToInt32(state, 0);
        return (BitConverter.ToInt32(state, 4) == 0 || current == 0 ? Partitions : current) - 1;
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
