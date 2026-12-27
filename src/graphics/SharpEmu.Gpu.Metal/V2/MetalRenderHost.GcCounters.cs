// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

// gc=[...] on the PERF line: the process's garbage collections in the window, by generation, the time they paused it
// (every managed thread, the GPU worker included, stops for a blocking collection), the bytes allocated and the heap
// after them. A sampling profiler cannot tell these pauses from its own suspensions; these counters can. unstored is what
// MetalUnstoredLibraries keeps: the libraries that are not on disk yet and the KB of their packed sources.
internal sealed partial class MetalRenderHost
{
    private int _gcGen0, _gcGen1, _gcGen2;
    private TimeSpan _gcPause;
    private long _gcAllocated;

    private string FormatGcCounters()
    {
        int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        var pause = GC.GetTotalPauseDuration();
        var allocated = GC.GetTotalAllocatedBytes(precise: false);
        // As of the last collection: what is committed, the holes in it, and what the last full collection left in use. The
        // difference between heap_mb and full_mb is mostly garbage no full collection has seen yet.
        var last = GC.GetGCMemoryInfo(GCKind.Any);
        var unstored = MetalUnstoredLibraries.Waiting;
        var text = string.Create(CultureInfo.InvariantCulture,
            $"g0={gen0 - _gcGen0} g1={gen1 - _gcGen1} g2={gen2 - _gcGen2} pause_ms={(pause - _gcPause).TotalMilliseconds:F0} " +
            $"alloc_mb={(allocated - _gcAllocated) / 1048576.0:F0} heap_mb={GC.GetTotalMemory(false) / 1048576.0:F0} " +
            $"committed_mb={last.TotalCommittedBytes >> 20} holes_mb={last.FragmentedBytes >> 20} full_mb={ManagedHeapRelief.InUseAfterFull >> 20} " +
            $"sweeps={ManagedHeapRelief.Sweeps} unstored={unstored.Count}/{unstored.Bytes >> 10}kb");
        (_gcGen0, _gcGen1, _gcGen2, _gcPause, _gcAllocated) = (gen0, gen1, gen2, pause, allocated);
        return text;
    }
}
