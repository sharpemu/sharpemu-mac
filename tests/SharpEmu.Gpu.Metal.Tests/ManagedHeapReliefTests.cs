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
            Assert.Equal(Step.Rest, relief.Decide(At(1), 20 * GiB, pressure, At(5)));
        }
    }

    [Fact]
    public void UnderPressureItWaitsForACompileAndThenForSoLong()
    {
        var relief = new ManagedHeapRelief();
        Assert.Equal(Step.Rest, relief.Decide(At(1), GiB - 1, MetalMemoryPressure.Warn, At(5)));
        Assert.Equal(Step.Wait, relief.Decide(At(2), 3 * GiB, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Wait, relief.Decide(At(3), 3 * GiB, MetalMemoryPressure.Warn, StallBefore / 2));
        Assert.Equal(Step.Compact, relief.Decide(At(4), 3 * GiB, MetalMemoryPressure.Critical, StallBefore));

        Assert.Equal(Step.Wait, relief.Decide(At(2) + Patience - At(1), 3 * GiB, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Compact, relief.Decide(At(2) + Patience, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
    }

    [Fact]
    public void TheNextOneNeedsGrowthAndTime()
    {
        var relief = new ManagedHeapRelief();
        relief.Compacted(At(100), 3 * GiB);
        var after = At(100) + Between;

        Assert.Equal(Step.Rest, relief.Decide(after - At(1), 9 * GiB, MetalMemoryPressure.Warn, At(5)));
        // Half of 3 GiB more, not 1.
        Assert.Equal(Step.Rest, relief.Decide(after, 4 * GiB, MetalMemoryPressure.Warn, At(5)));
        Assert.Equal(Step.Compact, relief.Decide(after, 4 * GiB + GiB / 2, MetalMemoryPressure.Warn, At(5)));
    }

    [Fact]
    public void ThePatienceStartsAgainWhenThePressureComesBack()
    {
        var relief = new ManagedHeapRelief();
        Assert.Equal(Step.Wait, relief.Decide(At(1), 3 * GiB, MetalMemoryPressure.Warn, NoWait));
        Assert.Equal(Step.Rest, relief.Decide(At(30), 3 * GiB, MetalMemoryPressure.Normal, NoWait));
        Assert.Equal(Step.Wait, relief.Decide(At(1) + Patience, 3 * GiB, MetalMemoryPressure.Warn, NoWait));
    }
}
