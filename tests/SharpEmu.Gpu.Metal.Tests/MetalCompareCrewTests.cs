// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>The threads that share the comparison of a large texture heap (MetalRenderHost.HeapCompare.cs).</summary>
public sealed class MetalCompareCrewTests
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
}
