// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Libs.Tests;

public sealed class AllocationMeasurementTests
{
    [Fact]
    public void MeasurementDetectsAnAllocationInEveryRound()
    {
        Assert.True(AllocationMeasurement.LeastOnCurrentThread(() => GC.KeepAlive(new byte[32])) >= 32);
        Assert.True(AllocationMeasurement.SteadyState(null, () => GC.KeepAlive(new byte[32])) >= 32);
    }

    [Fact]
    public void MeasurementSupportsAllocationsAboveOneMegabyte()
    {
        Assert.True(AllocationMeasurement.LeastOnCurrentThread(() => GC.KeepAlive(new byte[2 * 1024 * 1024])) >= 2 * 1024 * 1024);
    }

    // A collection charges the thread's unused allocation context to one round; it must not fail the measurement.
    [Fact]
    public void AOneOffChargeInOneRoundIsIgnored()
    {
        var rounds = 0;
        Assert.Equal(0, AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            if (rounds++ == 0) GC.KeepAlive(new byte[8000]);
        }));
        Assert.Equal(2, rounds);

        rounds = 0;
        Assert.Equal(0, AllocationMeasurement.SteadyState(null, () =>
        {
            if (rounds++ == 0) GC.KeepAlive(new byte[8000]);
        }));
    }

    [Fact]
    public void ARealCollectionDuringARoundDoesNotFailTheMeasurement()
    {
        var rounds = 0;
        Assert.Equal(0, AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            if (rounds++ == 0) GC.Collect();
        }));
    }

    [Fact]
    public void FailuresInTheRoundPropagate()
    {
        var failure = new InvalidOperationException("Allocation measurement test.");
        Assert.Same(failure, Assert.Throws<InvalidOperationException>(() =>
            AllocationMeasurement.LeastOnCurrentThread(() => throw failure)));
        Assert.Same(failure, Assert.Throws<InvalidOperationException>(() =>
            AllocationMeasurement.SteadyState(null, () => throw failure)));
    }
}
