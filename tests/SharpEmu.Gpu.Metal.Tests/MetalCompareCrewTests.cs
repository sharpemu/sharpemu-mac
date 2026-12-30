// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>The threads that share the comparison of a large texture heap (MetalRenderHost.HeapCompare.cs) and the meshlet
/// build of a large index range (MeshletChunkBuilder).</summary>
public sealed class MetalCompareCrewTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(MetalCompareCrew.MaxHelpers)]
    public void EveryBlockIsLookedAtOnceBeforeTheCallReturns(int helpers)
    {
        using var crew = new MetalCompareCrew("test crew");
        var looks = new int[200];
        // Many short jobs, one right after the other: a helper that wakes late finds the next one, or nothing.
        for (var job = 0; job < 4000; job++)
        {
            var count = job % 7 == 0 ? 0 : 1 + (job * 31 % looks.Length);
            var round = job;
            Array.Clear(looks);
            crew.Run(count, helpers, block => Interlocked.Add(ref looks[block], round + 1));
            for (var block = 0; block < looks.Length; block++)
            {
                Assert.True(looks[block] == (block < count ? round + 1 : 0), $"job={job} count={count} block={block} looks={looks[block]}");
            }
        }
    }

    [Fact]
    public void TheHelpersTakePartAndEndWithIt()
    {
        var threads = new System.Collections.Concurrent.ConcurrentDictionary<int, bool>();
        var crew = new MetalCompareCrew("test crew");
        for (var job = 0; job < 50 && threads.Count < 2; job++)
        {
            crew.Run(64, 2, _ =>
            {
                threads.TryAdd(Environment.CurrentManagedThreadId, true);
                Thread.SpinWait(20_000);
            });
        }

        Assert.True(threads.Count >= 2, "no helper ever took a block");
        crew.Dispose();
        // Afterwards the caller does it all.
        threads.Clear();
        crew.Run(8, 2, _ => threads.TryAdd(Environment.CurrentManagedThreadId, true));
        Assert.Equal(Environment.CurrentManagedThreadId, Assert.Single(threads).Key);
    }

    // A job for one helper after one for four: those still awake have no place in it.
    [Fact]
    public void NoMoreHelpersTakePartThanAJobAsksFor()
    {
        using var crew = new MetalCompareCrew("test crew");
        var most = 0;
        for (var round = 0; round < 2000; round++)
        {
            var threads = new System.Collections.Concurrent.ConcurrentDictionary<int, bool>();
            crew.Run(64, MetalCompareCrew.MaxHelpers, static _ => Thread.SpinWait(300));
            crew.Run(25, 1, _ =>
            {
                threads.TryAdd(Environment.CurrentManagedThreadId, true);
                Thread.SpinWait(2000);
            });
            most = Math.Max(most, threads.Count);
        }

        output.WriteLine($"asked for 1 helper, up to {most} threads took blocks");
        Assert.InRange(most, 1, 2);
    }

    // What helpers with no block left cost while the caller is still at a long one.
    [Fact]
    public void AHelperWithoutABlockCostsNoProcessorTime()
    {
        using var crew = new MetalCompareCrew("test crew");
        const int Jobs = 50, Milliseconds = 4;
        crew.Run(64, 2, static _ => Thread.SpinWait(20_000));
        Thread.Sleep(50);
        using var process = Process.GetCurrentProcess();
        var before = process.TotalProcessorTime;
        for (var job = 0; job < Jobs; job++)
        {
            crew.Run(3, 2, static block =>
            {
                if (block != 0) return;
                var end = Stopwatch.GetTimestamp() + (Milliseconds * Stopwatch.Frequency / 1000);
                while (Stopwatch.GetTimestamp() < end) Thread.SpinWait(20);
            });
        }

        process.Refresh();
        var spent = (process.TotalProcessorTime - before).TotalMilliseconds;
        output.WriteLine($"{spent:F0} ms of processor time for {Jobs * Milliseconds} ms of work");
        Assert.True(spent < 1.5 * Jobs * Milliseconds, $"{spent:F0} ms for {Jobs * Milliseconds} ms of work");
    }

    // Each second job ends only when all its helpers are in it: one that fell asleep during the uneven job before it, or was
    // about to, has to be woken.
    [Theory]
    [InlineData(1)]
    [InlineData(MetalCompareCrew.MaxHelpers)]
    public void AHelperThatSleptDuringAJobTakesPartInTheNext(int helpers)
    {
        using var crew = new MetalCompareCrew("test crew");
        for (var round = 0; round < 3000; round++)
        {
            var spins = round % 60 * 10;
            crew.Run(helpers + 1, helpers, block => Thread.SpinWait(block == 0 ? spins : 1));
            var present = 0;
            var late = false;
            crew.Run(helpers + 1, helpers, _ =>
            {
                Interlocked.Increment(ref present);
                var waited = Stopwatch.GetTimestamp();
                var spin = new SpinWait();
                while (Volatile.Read(ref present) <= helpers && !Volatile.Read(ref late))
                {
                    spin.SpinOnce(sleep1Threshold: -1);
                    if (Stopwatch.GetElapsedTime(waited).TotalSeconds > 20) Volatile.Write(ref late, true);
                }
            });
            Assert.False(late, $"round={round}: {present} of {helpers + 1} threads came");
        }
    }

    /// <summary>
    /// SHARPEMU_COMPARE_CREW_BENCH=&lt;rounds&gt; times the compare of a heap in 64 KB blocks with 0, 2 and 4 helpers: the first
    /// after 10 ms (the helpers asleep, as in a game) and eleven more, each so long after the one before it. The arms are in ABBA order.
    /// </summary>
    [Fact]
    public void TheWorkersTimeOfACompareByHelpers()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_COMPARE_CREW_BENCH"), out var rounds) || rounds <= 0) return;
        using var crew = new MetalCompareCrew("test crew");
        const int BlockBytes = 64 << 10;
        int[] arms = [0, 2, 4];
        foreach (var blocks in (int[])[16, 64])
        foreach (var gap in (int[])[0, 3, 30, 300])
        {
            var held = new byte[blocks * BlockBytes];
            new Random(1).NextBytes(held);
            var memory = (byte[])held.Clone();
            var same = new bool[blocks];
            Action<int> look = block => same[block] = held.AsSpan(block * BlockBytes, BlockBytes).SequenceEqual(memory.AsSpan(block * BlockBytes, BlockBytes));
            var first = arms.Select(static _ => new List<double>()).ToArray();
            var next = arms.Select(static _ => new List<double>()).ToArray();
            for (var round = -4; round < rounds; round++)
            for (var at = 0; at < arms.Length; at++)
            {
                var arm = (round & 1) == 0 ? at : arms.Length - 1 - at;
                for (var compare = 0; compare < 12; compare++)
                {
                    var ready = Stopwatch.GetTimestamp() + ((compare == 0 ? 10_000L : gap) * Stopwatch.Frequency / 1_000_000);
                    while (Stopwatch.GetTimestamp() < ready) Thread.SpinWait(4);
                    var started = Stopwatch.GetTimestamp();
                    crew.Run(blocks, arms[arm], look);
                    var took = Stopwatch.GetElapsedTime(started).TotalMicroseconds;
                    if (round >= 0) (compare == 0 ? first : next)[arm].Add(took);
                }
            }

            static double At(List<double> values, double part) => values.Order().ElementAt((int)((values.Count - 1) * part));
            for (var arm = 0; arm < arms.Length; arm++)
            {
                output.WriteLine($"COMPARE blocks={blocks} gap_us={gap} helpers={arms[arm]} first={At(first[arm], 0.5):F1} first_p90={At(first[arm], 0.9):F1} " +
                    $"next={At(next[arm], 0.5):F1} next_p90={At(next[arm], 0.9):F1}");
            }
        }
    }
}
