// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

// A large heap view that stays where it is has its record pages watched (MetalHeapRecordWatch), so a heap memory epoch in
// which nothing wrote them compares nothing. One title's heap is compared some 60 times a frame, and a handful
// of its records change in a second.
//
// Why a page the watch calls untouched holds what the scan's copy holds:
//  * A read of the bytes returns what memory holds (HeapBytesAreMemorys, asked at every compare); while it does not, the
//    whole view is compared as it reads, and no mark is taken.
//  * Whoever writes the memory marks the page (MetalHeapRecordWatch): the guest CPU before its store lands, everyone else
//    where they tell the staged range cache, whose copies of guest bytes stand on the same notices.
//  * The mark was cleared, and the page armed, before the bytes were read into the copy.
// The first compare of each frame still reads the whole view, so a writer that tells nobody (a second mapping of the same
// memory, a notice someone forgets) shows for the rest of a frame at most. It also shows that the watch is wrong: a
// record that changed on a page nobody marked, and that nobody has marked by the next frame, is a miss. The first one ends
// the watch for good, and every epoch compares the views again.
internal sealed partial class MetalRenderHost
{
    // SHARPEMU_METAL_V2_HEAP_WATCH=0 turns the watch off: a view's records are compared at every epoch and no page is armed.
    // The first run that ever armed heap pages ended in the guest calling a pure virtual function, and what led there is not
    // known; the next one, which switched the watch on and off, did not. =verify (diagnostic) arms the pages too, compares all
    // of the records every time all the same (so it skips nothing: HeapWatchUntouched counts what it would have skipped),
    // counts and names the records the watch would have missed, and never ends the watch. Live (InitializeLive): a view's pages
    // are let go at the first compare after it went off, and a watch that missed a write stays ended.
    // Tests set them. A scene's memory is written without page faults: one that turns the watch on tells of each write.
    internal bool HeapWatchEnabled { get; set; } = LiveSwitches.HeapWatch.Value != 0;
    internal bool HeapWatchVerify { get; set; } = LiveSwitches.HeapWatch.Value == 2;

    // A view smaller than this costs about as much to ask about as to compare, and one that moves with every frame would
    // only have its pages armed for nothing: a view is watched after this many compares at one place.
    internal ulong HeapWatchMinBytes { get; set; } = 64 << 10;
    internal int HeapWatchAfterCompares { get; set; } = 32;

    private readonly MetalHeapRecordWatch? _heapRecordWatch;
    private readonly List<(int From, int To)> _heapWatchRuns = [];

    // A changed record on a page nobody had marked when it was read: a miss, unless the page's notice was on its way.
    private readonly record struct HeapWatchSuspect(int Page, long Notices, int Record, long Frame);

    // Report counters (worker): compares a view's watch answered without reading a byte, those that read only the pages it
    // named, the pages they read, whole compares of a watched view, and the records the watch missed.
    // HeapWatchUntouched: the compares, whole or left out, before which nothing had written the view.
    internal long HeapWatchSkips, HeapWatchPartial, HeapWatchPages, HeapWatchWhole, HeapWatchUntouched, HeapWatchMissed;
    private long _heapWatchFaults, _heapWatchArmed;

    internal MetalHeapRecordWatch? HeapRecordWatch => _heapRecordWatch;

    // The watch of a view whose bytes are memory's, made once the view has stayed in its place for a while.
    private MetalHeapRecordWatch.View? HeapWatchOf(HeapRecordScan scan, ulong address, ulong size)
    {
        if (scan.Watch is { } held)
        {
            if (HeapWatchEnabled && held.Address == address && held.Size == size)
            {
                return held;
            }

            DropHeapWatch(scan);
        }

        if (!HeapWatchEnabled || _heapRecordWatch is not { } watch || size < HeapWatchMinBytes ||
            ++scan.SettledCompares < HeapWatchAfterCompares || !HeapMemoryIsGuarded(address, size))
        {
            return null;
        }

        return scan.Watch = watch.Add(address, size);
    }

    // Whether the bytes lie in memory the guest registered for its GPU: the page guard keeps the protection of those pages,
    // and a guest store that faults on one finds its way back to the watch. Anywhere else it would end the guest. Mappings
    // change on the GPU queue, which is this thread, so the answer holds until the pages are armed.
    private static bool HeapMemoryIsGuarded(ulong address, ulong size) =>
        SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.Current?.Covers(address, size) == true;

    private void DropHeapWatch(HeapRecordScan scan)
    {
        scan.SettledCompares = 0;
        scan.Suspects.Clear();
        if (scan.Watch is { } view)
        {
            scan.Watch = null;
            _heapRecordWatch?.Remove(view);
        }
    }

    // TryFindChangedRecords for a watched view: the records of the pages that may have been written, and all of them at the
    // frame's first compare.
    private bool TryFindChangedWatchedRecords(MetalHeapRecordWatch.View view, HeapRecordScan scan,
        BindlessHeapViewTable.Region region, long frame, bool first)
    {
        var whole = first || HeapWatchVerify;
        var untouched = !MetalHeapRecordWatch.MayHaveChanged(view);
        HeapWatchUntouched += untouched ? 1 : 0;
        if (!whole && untouched)
        {
            HeapWatchSkips++;
            return true;
        }

        _heapRecordWatch!.TakeChanged(view, frame, _heapWatchRuns, arm: HeapMemoryIsGuarded(view.Address, view.Size));
        if (whole)
        {
            HeapWatchWhole++;
            if (!TryCompareHeapBytes(scan, region, 0, scan.Words.Length))
            {
                return LoseHeapWatchMarks(view);
            }

            AuditHeapWatch(view, scan, region, frame);
            return true;
        }

        HeapWatchPartial++;
        var recordBytes = (int)region.Heap.DescriptorBytes;
        var end = 0;
        foreach (var (from, to) in _heapWatchRuns)
        {
            HeapWatchPages += to - from;
            // The records any byte of these pages belongs to: one across a page's edge is compared with either page, once.
            var start = Math.Max(HeapWatchRecordFloor(view, from, recordBytes), end);
            end = Math.Min(HeapWatchRecordFloor(view, to, recordBytes, roundUp: true), scan.Words.Length);
            if (!TryCompareHeapBytes(scan, region, start, end))
            {
                return LoseHeapWatchMarks(view);
            }
        }

        return true;
    }

    // Marks were taken for bytes that then could not be read: every page counts as written again.
    private bool LoseHeapWatchMarks(MetalHeapRecordWatch.View view)
    {
        _heapRecordWatch!.OnWritten(view.Address, view.Size);
        return false;
    }

    // The byte of the view its record at this page's start begins at, or, rounded up, the next record's.
    internal static int HeapWatchRecordFloor(MetalHeapRecordWatch.View view, int page, int recordBytes, bool roundUp = false)
    {
        var at = view.FirstPageAddress + (ulong)page * SharpEmu.HLE.GpuMemory.TrackerLayout.PageBytes;
        if (at <= view.Address)
        {
            return 0;
        }

        var offset = (long)Math.Min(at - view.Address, view.Size) + (roundUp ? recordBytes - 1 : 0);
        return checked((int)(offset / recordBytes * recordBytes));
    }

    // After a whole compare: a changed record must lie on a page the watch had named. A managed write's notice can follow
    // the write by a moment, so a page nobody has marked is held against its next notice until a later frame.
    private void AuditHeapWatch(MetalHeapRecordWatch.View view, HeapRecordScan scan, BindlessHeapViewTable.Region region, long frame)
    {
        var watch = _heapRecordWatch!;
        for (var index = scan.Suspects.Count - 1; index >= 0; index--)
        {
            var suspect = scan.Suspects[index];
            if (watch.NoticesOf(view, suspect.Page) == suspect.Notices)
            {
                if (suspect.Frame == frame)
                {
                    continue;
                }

                if (HeapWatchMissed++ < 32)
                {
                    Console.Error.WriteLine($"[METAL-V2][WARN] A write to a watched bindless heap record was not noticed: " +
                        $"record=0x{view.Address + (ulong)suspect.Record * region.Heap.DescriptorBytes:X} heap=0x{view.Address:X}+0x{view.Size:X}" +
                        (HeapWatchVerify ? "" : "; the heap's records are compared at every epoch from here on."));
                }
            }

            scan.Suspects.RemoveAt(index);
        }

        if (HeapWatchMissed != 0 && !HeapWatchVerify)
        {
            HeapWatchEnabled = false;
            DropHeapWatch(scan);
            return;
        }

        var recordBytes = region.Heap.DescriptorBytes;
        foreach (var record in _heapChangedRecords)
        {
            var start = view.Address + (ulong)record * recordBytes;
            var from = (int)(start / SharpEmu.HLE.GpuMemory.TrackerLayout.PageBytes - view.FirstPage);
            var to = (int)((start + recordBytes - 1) / SharpEmu.HLE.GpuMemory.TrackerLayout.PageBytes - view.FirstPage);
            // A record across two pages was named when either was.
            if (scan.Suspects.Count < 64 && !WatchNamed(from) && !WatchNamed(to) && !watch.IsMarked(view, from) && !watch.IsMarked(view, to))
            {
                scan.Suspects.Add(new HeapWatchSuspect(from, watch.NoticesOf(view, from), record, frame));
            }
        }

        bool WatchNamed(int page)
        {
            foreach (var (from, to) in _heapWatchRuns)
            {
                if (page >= from && page < to)
                {
                    return true;
                }
            }

            return false;
        }
    }

    private string FormatHeapWatchCounters()
    {
        var (pages, armed) = _heapRecordWatch?.Gauges() ?? default;
        var faults = Volatile.Read(ref _heapRecordWatch!.Faults);
        var arms = Volatile.Read(ref _heapRecordWatch.Armed);
        var text = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"watch=(on:{(HeapWatchEnabled ? 1 : 0)},pages:{pages},armed:{armed},skips:{Interlocked.Exchange(ref HeapWatchSkips, 0)}," +
            $"untouched:{Interlocked.Exchange(ref HeapWatchUntouched, 0)}," +
            $"partial:{Interlocked.Exchange(ref HeapWatchPartial, 0)},pages_read:{Interlocked.Exchange(ref HeapWatchPages, 0)}," +
            $"whole:{Interlocked.Exchange(ref HeapWatchWhole, 0)},guest_faults:{faults - _heapWatchFaults},pages_armed:{arms - _heapWatchArmed}," +
            $"missed_total:{HeapWatchMissed})");
        _heapWatchFaults = faults;
        _heapWatchArmed = arms;
        return text;
    }
}
