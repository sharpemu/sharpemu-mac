// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Libs.Acm;
using Xunit;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// The spectrum cache shared by many guest job threads, as a title runs the reverb (Demon's Souls: about ten job
/// threads, 234 calls per second). Jobs of the same shape on different threads name the same rings and filters with
/// the same bytes (shared entries, cross-thread hits); jobs of other shapes name the same addresses with other lengths
/// and formats; a small budget evicts all the time, so entries are added, refreshed, evicted and re-added while others
/// are in use. Every output, tail and history must stay the reference's bits.
/// </summary>
[Collection(AcmStateCollection.Name)]
public sealed class AcmSpectrumCacheConcurrencyTests
{
    private static readonly (int BlockSize, int Partitions, int Channels, uint Format, AcmReverbOutputSpec[] Outputs)[] Shapes =
    [
        (64, 8, 1, AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(2, 8, AcmConvolution.FormatHalf, 0.5f, GainTable: true)]),
        (64, 12, 2, AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(2, 10, AcmConvolution.FormatHalf, 1f, PartitionSizes: true),
             new AcmReverbOutputSpec(1, 12, AcmConvolution.FormatFloat, 0.25f)]),
        (32, 16, 1, AcmConvolution.FormatFloat,
            [new AcmReverbOutputSpec(4, 16, AcmConvolution.FormatHalf, 1f)]),
        (128, 6, 2, AcmConvolution.FormatHalf,
            [new AcmReverbOutputSpec(2, 6, AcmConvolution.FormatHalf, -1.25f, GainTable: true, PartitionSizes: true)]),
    ];

    [Theory]
    [InlineData(48L * 1024)]
    [InlineData(160L * 1024)]
    [InlineData(AcmSpectrumCache.DefaultBudgetBytes)]
    public void ManyThreads_SharingRingsAndFilters_MatchTheReference(long budget)
    {
        const int Threads = 12;
        const int Blocks = 160;
        var cache = new AcmSpectrumCache(budget);
        var failures = new ConcurrentQueue<string>();
        using var start = new Barrier(Threads);
        var workers = new Thread[Threads];
        for (var index = 0; index < Threads; index++)
        {
            var thread = index;
            workers[index] = new Thread(() =>
            {
                try
                {
                    RunWorker(thread, cache, start, Blocks);
                }
                catch (Exception exception)
                {
                    failures.Enqueue($"thread {thread}: {exception}");
                }
            });
            workers[index].Start();
        }

        foreach (var worker in workers)
        {
            worker.Join();
        }

        Assert.True(failures.IsEmpty, string.Join(Environment.NewLine, failures.Take(3)));
        Assert.True(cache.Bytes <= budget, $"cache holds {cache.Bytes} bytes over a budget of {budget}");
        Assert.Equal(cache.FootprintOfEntries(), cache.Bytes);
        if (budget < 1024 * 1024)
        {
            Assert.True(cache.Evictions > 0, "the budget evicted nothing");
        }
    }

    private static void RunWorker(int thread, AcmSpectrumCache cache, Barrier start, int blocks)
    {
        var shape = Shapes[thread % Shapes.Length];
        // The same seed per shape: every thread of a shape builds the same bytes at the same addresses.
        var seed = 100 + (thread % Shapes.Length);
        var reference = new AcmReverbJob(seed, shape.BlockSize, shape.Partitions, shape.Channels, shape.Format, shape.Outputs);
        var cached = new AcmReverbJob(seed, shape.BlockSize, shape.Partitions, shape.Channels, shape.Format, shape.Outputs);
        var random = new System.Random(thread);
        start.SignalAndWait();
        for (var block = 0; block < blocks; block++)
        {
            var silent = block % 40 >= 25;
            reference.NextInput(silent: silent);
            cached.NextInput(silent: silent);
            if (random.Next(8) == 0)
            {
                // This thread's copy diverges from its twins on other threads: the shared entry must see it.
                var (spectrum, value, sample) = (random.Next(64), random.Next(1 << 20), (float)random.NextDouble() - 0.5f);
                reference.Poke(spectrum, value, sample);
                cached.Poke(spectrum, value, sample);
            }

            Assert.Equal(0, reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false)));
            Assert.Equal(0, cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache)));
            AcmConvReverbEquivalenceTests.AssertSameMemory(
                reference.Memory, cached.Memory, $"thread {thread}, block {block}");
        }
    }

    [Fact]
    public void AnEntryLargerThanTheBudget_IsNotCached()
    {
        var outputs = new[] { new AcmReverbOutputSpec(2, 16, AcmConvolution.FormatHalf, 1f) };
        var reference = new AcmReverbJob(3, 64, 16, 1, AcmConvolution.FormatHalf, outputs);
        var cached = new AcmReverbJob(3, 64, 16, 1, AcmConvolution.FormatHalf, outputs);
        // The ring (64 bins x 16 partitions, half) is 4 KB raw and 8 KB widened; nothing here fits 1 KB.
        var cache = new AcmSpectrumCache(1024);
        for (var block = 0; block < 20; block++)
        {
            reference.NextInput();
            cached.NextInput();
            var expected = reference.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: false));
            var actual = cached.Run(ctx => AcmExports.ConvReverbSharedInput(ctx, fast: true, cache));
            Assert.True(expected == 0 && actual == 0, $"block {block}: reference returned {expected}, cached {actual}");
            AcmConvReverbEquivalenceTests.AssertSameMemory(reference.Memory, cached.Memory, $"block {block}");
        }

        // Small ranges (a filter channel's short partitions) still fit; the ring and the large filters must not.
        Assert.True(cache.Bytes <= 1024, $"{cache.Count} entries cached ({cache.Bytes} bytes) over a budget of 1 KB");
        Assert.Equal(cache.FootprintOfEntries(), cache.Bytes);
        Assert.True(cache.Oversize > 0, "no range was refused as larger than the budget");
    }

    /// <summary>
    /// The stats' thread CPU clock counts real nanoseconds. Under Rosetta 2 (an x86-64 test host)
    /// CLOCK_THREAD_CPUTIME_ID returns Mach ticks instead (1/41.67 of the real figure), which this catches whatever
    /// the machine load: a spin until the clock says 50 ms would then take at least 2 s of wall time.
    /// </summary>
    [Fact]
    public void ThreadCpuClock_CountsASpinInNanoseconds()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var wall = System.Diagnostics.Stopwatch.StartNew();
        var cpuStart = AcmReverbStats.ThreadCpuNanoseconds();
        var cpuNs = 0L;
        var sink = 0.0;
        while (cpuNs < 50_000_000 && wall.ElapsedMilliseconds < 1500)
        {
            for (var i = 0; i < 10_000; i++)
            {
                sink += Math.Sqrt(i + sink);
            }

            cpuNs = AcmReverbStats.ThreadCpuNanoseconds() - cpuStart;
        }

        var wallMs = wall.Elapsed.TotalMilliseconds;
        Assert.True(sink > 0);
        Assert.True(cpuNs >= 50_000_000, $"thread CPU {cpuNs / 1e6:F1} ms after {wallMs:F0} ms of spinning");
        Assert.True(cpuNs / 1e6 <= wallMs + 2, $"thread CPU {cpuNs / 1e6:F1} ms over wall {wallMs:F1} ms");
    }
}
