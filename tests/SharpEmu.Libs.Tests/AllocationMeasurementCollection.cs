// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime;
using Xunit;

namespace SharpEmu.Libs.Tests;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class AllocationMeasurementCollection
{
    public const string Name = "AllocationMeasurement";

    // A collection during the region says nothing about the operation: another thread of the test process induced it
    // or used up the budget. The measurement is then taken again, so the operation must be repeatable.
    private const int Attempts = 5;

    internal static long Measure(Action operation)
    {
        for (var attempt = 1; ; attempt++)
        {
            // An attempt a collection ended can leave the region open while the latency mode already reads otherwise.
            EndRegion();
            // Background collection can charge unused allocation space to the thread counter.
            // The process-wide budget must also cover allocations from background workers.
            Assert.True(GC.TryStartNoGCRegion(64 * 1024 * 1024), "The allocation measurement could not start.");
            try
            {
                var before = GC.GetAllocatedBytesForCurrentThread();
                operation();
                var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
                if (GCSettings.LatencyMode == GCLatencyMode.NoGCRegion)
                {
                    return allocated;
                }

                Assert.True(attempt < Attempts,
                    $"Collection invalidated the allocation measurement in each of {Attempts} attempts.");
            }
            finally
            {
                EndRegion();
            }
        }
    }

    private static void EndRegion()
    {
        try
        {
            GC.EndNoGCRegion();
        }
        catch (InvalidOperationException)
        {
            // No region is open, or a collection already ended it.
        }
    }
}
