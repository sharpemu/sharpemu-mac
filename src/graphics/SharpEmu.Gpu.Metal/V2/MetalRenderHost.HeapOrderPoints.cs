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
// A compare stands for the order points queued before it began (HeapRecordScan.ComparedPosition), while nothing else may have
// changed the records since:
//  * the compare read what they hold once every write recorded before it has landed (HeapBytesAreMemorys, or the refusal of
//    TryReadResidentGuestBytes), and
//  * no write of the GPU or the host was logged over them since (MetalGpuWriteRanges.LoggedWriteSince), and
//  * the epoch moved for order points of the queue only (_heapOtherEpoch), not for a command write on the records.
// Everything else is compared as before, and so is the first use of a view in each frame.
internal sealed partial class MetalRenderHost
{
    // Tests set it: the live switch otherwise (SHARPEMU_METAL_V2_HEAP_ORDER_POINTS_COVERED).
    internal bool? HeapOrderPointsCoveredForTest { get; set; }

    private bool HeapOrderPointsCovered => HeapOrderPointsCoveredForTest ?? LiveSwitches.HeapOrderPointsCovered.Value != 0;

    // Worker: the queue position of the last order point that came through the command thread's queue, and the epoch of the
    // last change that was not one.
    private long _heapOrderPosition;
    private long _heapOtherEpoch;

    // Report counters (worker): uses of a view that an earlier compare stood for, and those it did not stand for because a
    // write was logged over the records.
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

    // Read before a compare reads its first byte: the order points queued by now are the ones it stands for.
    private long HeapQueuedPosition => _commandThread?.QueuedPosition ?? 0;

    // After a compare of the whole view as memory holds it, begun at this position and with this write log.
    private static void NoteHeapCompared(HeapRecordScan scan, long position, ulong writes)
    {
        scan.ComparedPosition = position;
        scan.ComparedWrites = writes;
    }

    // Takes the epochs since the view's last compare as compared when that compare stands for all of them.
    private void TakeCoveredOrderPoints(BindlessHeapViewTable.Region region, HeapRegionEntries entries)
    {
        if (!HeapEpochEnabled || entries.ValidatedEpoch == _heapMemoryEpoch || !HeapOrderPointsCovered ||
            !_heapRecordScans.TryGetValue(region, out var scan) || scan.LastAttempt is not { } attempt ||
            attempt.Epoch != entries.ValidatedEpoch || _heapOtherEpoch > entries.ValidatedEpoch ||
            _heapOrderPosition > scan.ComparedPosition || scan.Unsynced.Count != 0 || !scan.EntriesSynced || !ScanCovers(scan, region))
        {
            return;
        }

        if (_gpuWrites.LoggedWriteSince(scan.ComparedWrites, region.View.DescriptorAddress(region.Heap, 0), (ulong)scan.Words.Length))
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
