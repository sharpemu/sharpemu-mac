// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using static SharpEmu.Gpu.Metal.V2.ManagedHeapRelief;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed class ManagedHeapReliefTests
{
    private const long GiB = 1L << 30;
    private static readonly TimeSpan NoWait = TimeSpan.Zero;

    private static TimeSpan At(double seconds) => TimeSpan.FromSeconds(seconds);

    [Fact]
    public void AMacWithMemoryLeftIsLeftAlone()
    {
        var relief = new ManagedHeapRelief();
        foreach (var pressure in new[] { MetalMemoryPressure.Unknown, MetalMemoryPressure.Normal })
        {
            Assert.Equal(Step.Rest, relief.Decide(At(1), 20 * GiB, 20 * GiB, pressure, At(5)));
        }
    }

    [Fact]
    public void UnderPressureItWaitsForACompileAndThenForSoLong()
    {
        var relief = new ManagedHeapRelief();
        Assert.Equal(Step.Rest, relief.Decide(At(1), GiB - 1, GiB - 1, MetalMemoryPressure.Warn, At(5)));
        Assert.Equal(Step.Wait, relief.Decide(At(2), 3 * GiB, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Wait, relief.Decide(At(3), 3 * GiB, 3 * GiB, MetalMemoryPressure.Warn, StallBefore / 2));
        Assert.Equal(Step.Compact, relief.Decide(At(4), 3 * GiB, 3 * GiB, MetalMemoryPressure.Critical, StallBefore));

        Assert.Equal(Step.Wait, relief.Decide(At(2) + Patience - At(1), 3 * GiB, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Compact, relief.Decide(At(2) + Patience, 3 * GiB, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
    }

    [Fact]
    public void TheNextOneNeedsGrowthAndTime()
    {
        var relief = new ManagedHeapRelief();
        relief.Compacted(At(100), 3 * GiB);
        var after = At(100) + Between;

        Assert.Equal(Step.Rest, relief.Decide(after - At(1), 9 * GiB, 9 * GiB, MetalMemoryPressure.Warn, At(5)));
        // Half of 3 GiB more, not 1.
        Assert.Equal(Step.Rest, relief.Decide(after, 4 * GiB, 4 * GiB, MetalMemoryPressure.Warn, At(5)));
        Assert.Equal(Step.Compact, relief.Decide(after, 4 * GiB + GiB / 2, 4 * GiB + GiB / 2, MetalMemoryPressure.Warn, At(5)));
    }

    [Fact]
    public void ThePatienceStartsAgainWhenThePressureComesBack()
    {
        var relief = new ManagedHeapRelief();
        Assert.Equal(Step.Wait, relief.Decide(At(1), 3 * GiB, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Rest, relief.Decide(At(30), 3 * GiB, 3 * GiB, MetalMemoryPressure.Normal, NoWait));
        Assert.Equal(Step.Wait, relief.Decide(At(1) + Patience, 3 * GiB, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
    }

    [Fact]
    public void ALongStallTakesAHeapFarAboveWhatIsLive()
    {
        var relief = new ManagedHeapRelief();
        relief.Compacted(At(0), 2 * GiB);
        const long live = GiB;

        // Below the growth that would stop the game as well (3 GiB), and 1 GiB above what is live.
        const long loose = 2 * GiB + GiB / 2;
        Assert.Equal(Step.Wait, relief.Decide(At(40), loose, live, MetalMemoryPressure.Warn, LongStall - At(0.01)));
        Assert.Equal(Step.Compact, relief.Decide(At(41), loose, live, MetalMemoryPressure.Warn, LongStall));
        // It never runs out of patience: without a long stall the game is left alone.
        Assert.Equal(Step.Wait, relief.Decide(At(41) + Patience * 5, loose, live, MetalMemoryPressure.Warn, NoWait));

        Assert.Equal(Step.Rest, relief.Decide(At(42), loose, live, MetalMemoryPressure.Normal, At(5)));
        Assert.Equal(Step.Rest, relief.Decide(At(42), loose, live, MetalMemoryPressure.Warn, At(5), longStalls: false));
        // Waits that follow one another count as one, over frames the game showed meanwhile: it is not standing.
        Assert.Equal(Step.Wait, relief.Decide(At(42), loose, live, MetalMemoryPressure.Warn, At(5), sinceFrame: LongStall - At(0.01)));
        Assert.Equal(Step.Compact, relief.Decide(At(42), loose, live, MetalMemoryPressure.Warn, At(5), sinceFrame: LongStall));
        Assert.Equal(Step.Rest, relief.Decide(At(42), loose, loose - Slack + 1, MetalMemoryPressure.Warn, At(5)));
        // No full collection yet: nothing says how much is live.
        Assert.Equal(Step.Rest, relief.Decide(At(42), loose, 0, MetalMemoryPressure.Warn, At(5)));
    }

    [Fact]
    public void SlackACompactionCannotTakeDoesNotAskForAnother()
    {
        var relief = new ManagedHeapRelief();
        relief.Compacted(At(100), 3 * GiB);
        var after = At(100) + Between;
        const long live = GiB;
        Assert.Equal(Step.Rest, relief.Decide(after, 3 * GiB, live, MetalMemoryPressure.Warn, At(5)));

        // The collector gave more back in the seconds after it, which counts from then on, whatever the pressure was.
        relief.Compacted(At(200), 3 * GiB);
        after = At(200) + Between;
        Assert.Equal(Step.Rest, relief.Decide(At(204), 2 * GiB + GiB / 4, live, MetalMemoryPressure.Normal, NoWait));
        Assert.Equal(Step.Rest, relief.Decide(after, 2 * GiB + GiB / 4 + SlackGrowth - 1, live, MetalMemoryPressure.Warn, At(5)));
        Assert.Equal(Step.Compact, relief.Decide(after, 2 * GiB + GiB / 4 + SlackGrowth, live, MetalMemoryPressure.Warn, At(5)));
        // The rule that may stop a game that draws still counts from what the compaction itself left.
        Assert.Equal(Step.Wait, relief.Decide(after, 4 * GiB, live, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Wait, relief.Decide(after + Patience, 4 * GiB, live, MetalMemoryPressure.Warn, NoWait));
    }

    [Fact]
    public void ABackgroundCollectionStartsAfterAQuarterMoreHeap()
    {
        var relief = new ManagedHeapRelief();
        Assert.False(relief.WantsSweep(At(1), 9 * GiB, 4 * GiB, MetalMemoryPressure.Normal));
        Assert.False(relief.WantsSweep(At(1), 5 * GiB - 1, 4 * GiB, MetalMemoryPressure.Warn));
        // A small heap has to grow by half a GiB all the same.
        Assert.False(relief.WantsSweep(At(1), GiB - 1, GiB / 2, MetalMemoryPressure.Critical));
        Assert.True(relief.WantsSweep(At(1), 5 * GiB, 4 * GiB, MetalMemoryPressure.Warn));

        Assert.False(relief.WantsSweep(At(1) + BetweenSweeps - At(0.1), 9 * GiB, 4 * GiB, MetalMemoryPressure.Critical));
        Assert.True(relief.WantsSweep(At(1) + BetweenSweeps, 5 * GiB, 4 * GiB, MetalMemoryPressure.Warn));
    }

    [Fact]
    public void WhatAFullCollectionLeftIsKnownAfterIt()
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true);
        Assert.InRange(InUseAfterFull, 1, GC.GetGCMemoryInfo(GCKind.FullBlocking).HeapSizeBytes);
    }
}
