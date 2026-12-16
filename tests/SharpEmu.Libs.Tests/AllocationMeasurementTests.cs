// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime;
using Xunit;

namespace SharpEmu.Libs.Tests;

[Collection(AllocationMeasurementCollection.Name)]
public sealed class AllocationMeasurementTests
{
    [Fact]
    public void MeasurementDetectsAnAllocation()
    {
        var allocated = AllocationMeasurementCollection.Measure(() => GC.KeepAlive(new byte[32]));
        Assert.True(allocated >= 32);
    }

    [Fact]
    public void MeasurementSupportsAllocationsAboveOneMegabyte()
    {
        var allocated = AllocationMeasurementCollection.Measure(() => GC.KeepAlive(new byte[2 * 1024 * 1024]));
        Assert.True(allocated >= 2 * 1024 * 1024);
    }

    [Fact]
    public void CollectionInvalidatesMeasurement()
    {
        var previousMode = GCSettings.LatencyMode;
        var failure = Record.Exception(() => AllocationMeasurementCollection.Measure(() => GC.Collect()));
        Assert.NotNull(failure);
        Assert.Contains("Collection invalidated", failure.Message);
        Assert.Equal(previousMode, GCSettings.LatencyMode);
    }

    [Fact]
    public void FailedOperationAfterCollectionKeepsOriginalException()
    {
        var failure = new InvalidOperationException("Allocation measurement test.");
        Assert.Same(failure, Assert.Throws<InvalidOperationException>(() =>
            AllocationMeasurementCollection.Measure(() =>
            {
                GC.Collect();
                throw failure;
            })));
    }

    [Fact]
    public void FailedOperationRestoresCollectionMode()
    {
        var previousMode = GCSettings.LatencyMode;
        var failure = new InvalidOperationException("Allocation measurement test.");
        Assert.Same(failure, Assert.Throws<InvalidOperationException>(() =>
            AllocationMeasurementCollection.Measure(() => throw failure)));
        Assert.Equal(previousMode, GCSettings.LatencyMode);
    }

    // A collection another thread induced during one attempt must not fail the test that was being measured.
    [Fact]
    public void ACollectionInOneAttemptIsMeasuredAgain()
    {
        var runs = 0;
        var allocated = AllocationMeasurementCollection.Measure(() =>
        {
            if (runs++ == 0) GC.Collect();
        });
        Assert.Equal(2, runs);
        Assert.Equal(0, allocated);
    }

    // A region an earlier measurement left open made every later one throw "already in progress".
    [Fact]
    public void ARegionLeftOpenDoesNotBreakTheNextMeasurement()
    {
        var previousMode = GCSettings.LatencyMode;
        Assert.True(GC.TryStartNoGCRegion(1024 * 1024));
        var allocated = AllocationMeasurementCollection.Measure(() => GC.KeepAlive(new byte[32]));
        Assert.True(allocated >= 32);
        Assert.Equal(previousMode, GCSettings.LatencyMode);
    }
}
