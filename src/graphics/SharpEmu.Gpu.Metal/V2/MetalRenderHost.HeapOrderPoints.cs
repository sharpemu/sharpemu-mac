// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Order points a compare of a heap view already stands for.
//
// A view's records are compared again after every point the guest CPU orders its stores against (a slice of a submission
// begins, a wait met by a label in guest memory, a rewind). The command thread interprets the stream ahead of the worker, so
// when the worker compares a view, the next order points are often queued already. The stores such a point stands for were in
// memory before the command thread saw the point and queued it, so a compare that begins after that has read them: when the
// worker comes to the point, the view need not be compared for it. One open-world title compares a heap of 7 MB some 30
// times a frame, and one compare in a hundred finds a changed record.
//
// A compare stands for the order points queued before it began (HeapRecordScan.Compared), while nothing else may have changed
// the records since:
//  * the compare read what they hold once every write recorded before it has landed (HeapBytesAreMemorys, or the refusal of
//    TryReadResidentGuestBytes), and
//  * memory holds what a read of them returns now, too (HeapBytesAreMemorys): an image the GPU wrote over them is in no write
//    log before it is published, and a completion may still owe them a store, and
//  * no GPU write was logged over them since (MetalGpuWriteRanges.LoggedWriteSince), and
//  * the host stored nothing into them itself since (NoteHeapHostStore), which the worker does in the order of the queue, so
//    behind the compare and still before an order point that was queued already, and
//  * the epoch moved for order points of the queue only (_heapOtherEpoch), not for a command write on the records.
// Everything else is compared as before, and so is the first use of a view in each frame.
internal sealed partial class MetalRenderHost
{
    // Tests set it: the live switch otherwise (SHARPEMU_METAL_V2_HEAP_ORDER_POINTS_COVERED).
    internal bool? HeapOrderPointsCoveredForTest { get; set; }

    private bool HeapOrderPointsCovered => HeapOrderPointsCoveredForTest ?? LiveSwitches.HeapOrderPointsCovered.Value != 0;

    // A smaller view costs about as much to ask about as to compare. Tests set it.
    internal ulong HeapCoveredMinBytes { get; set; } = 64 << 10;

    // Worker: the queue position of the last order point that came through the command thread's queue, and the epoch of the
    // last change that was not one.
    private long _heapOrderPosition;
    private long _heapOtherEpoch;

    // The records of the views whose compares may stand for order points, for the threads that store into guest memory, and
    // how many stores of the host's own touched one of them.
    private volatile (ulong Start, ulong End)[] _heapStoreRanges = [];
    private long _heapHostStores;

    // Report counters (worker): uses of a view that an earlier compare stood for, and those it did not stand for because
    // the records may have been written since.
    internal long HeapComparesCovered, HeapComparesUncoveredByWrite;

    // Worker: the stream passed a point the guest CPU orders its stores against.
    private void NoteHeapOrderPoint()
    {
        if (_commandThread?.RunningPosition is not (> 0 and var position))
        {
            NoteHeapMemoryChanged();
            return;
        }

        _heapOrderPosition = position;
        _heapMemoryEpoch++;
        _heapPointerEpoch++;
    }

    // Any thread, right behind a store the host made into guest memory itself.
    private void NoteHeapHostStore(ulong start, ulong end)
    {
        // A compare that this read finds no range of begins behind the store (BeginHeapCompare).
        Interlocked.MemoryBarrier();
        foreach (var range in _heapStoreRanges)
        {
            if (start < range.End && end > range.Start)
            {
                Interlocked.Increment(ref _heapHostStores);
                return;
            }
        }
    }

    // Before a compare of the whole view reads its first byte: the order points queued by now are the ones it stands for, and
    // whatever is written from here on is told by the logs.
    private (long Position, ulong Writes, long Stores) BeginHeapCompare(HeapRecordScan scan, BindlessHeapViewTable.Region region)
    {
        var size = (ulong)scan.Words.Length;
        if (size < HeapCoveredMinBytes)
        {
            return default;
        }

        var start = region.View.DescriptorAddress(region.Heap, 0);
        if (scan.StoreRange != (start, start + size))
        {
            scan.StoreRange = (start, start + size);
            _heapStoreRanges = [.. _heapRecordScans.Values.Select(static held => held.StoreRange).Where(static range => range.End != 0)];
            Interlocked.MemoryBarrier();
        }

        return (HeapQueuedPosition, _gpuWrites.WriteLogVersion, Volatile.Read(ref _heapHostStores));
    }

    private long HeapQueuedPosition => _commandThread?.QueuedPosition ?? 0;

    // Takes the epochs since the view's last compare as compared when that compare stands for all of them.
    private void TakeCoveredOrderPoints(BindlessHeapViewTable.Region region, HeapRegionEntries entries, long frame)
    {
        if (!HeapEpochEnabled || entries.ValidatedEpoch == _heapMemoryEpoch || !HeapOrderPointsCovered ||
            !_heapRecordScans.TryGetValue(region, out var scan) || scan.LastAttempt is not { } attempt ||
            attempt.Frame != frame || attempt.Epoch != entries.ValidatedEpoch || _heapOtherEpoch > entries.ValidatedEpoch ||
            _heapOrderPosition > scan.Compared.Position || scan.Unsynced.Count != 0 || !scan.EntriesSynced || !ScanCovers(scan, region))
        {
            return;
        }

        // The owners of the bytes first: a store a completion owed them is counted before it is owed no more.
        var (address, size) = (region.View.DescriptorAddress(region.Heap, 0), (ulong)scan.Words.Length);
        if (!HeapBytesAreMemorys(address, size) || Volatile.Read(ref _heapHostStores) != scan.Compared.Stores ||
            _gpuWrites.LoggedWriteSince(scan.Compared.Writes, address, size))
        {
            HeapComparesUncoveredByWrite++;
            return;
        }

        HeapComparesCovered++;
        entries.ValidatedEpoch = _heapMemoryEpoch;
        scan.LastAttempt = attempt with { Epoch = _heapMemoryEpoch };
        // A compare that finds nothing also looks again at the entries without a texture.
        RetryUnresolvedHeapEntries(entries);
    }
}
