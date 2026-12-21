// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>
/// The commit-hold census without a page guard: the hold set is what was in flight when the first post-present buffer
/// was committed; each post-buffer read is classed by its last writer (same buffer, earlier post buffer, hold set,
/// front, none); post writes the hold set reads or writes are counted; in the window after the present completes,
/// guest faults and host record-time copies are attributed to hold-set ranges, and every watch is given back.
/// </summary>
public sealed class HoldWindowCensusTests
{
    private const ulong Page = TrackerLayout.PageBytes;

    private sealed class FakeWatches : IFrameOverlapWatches
    {
        public readonly Dictionary<(ulong Page, bool Reads), int> Counts = new();

        public bool IsReadWatched(ulong page) => false;

        public void Add(ulong blockBase, in PageMask pages, bool blockReads) => Change(blockBase, pages, blockReads, 1);

        public void Remove(ulong blockBase, in PageMask pages, bool blockReads) => Change(blockBase, pages, blockReads, -1);

        public bool StillBlocks(ulong page, FaultKind kind) => false;

        private void Change(ulong blockBase, PageMask pages, bool reads, int delta)
        {
            for (var index = 0; index < TrackerLayout.PagesPerBlock; index++)
            {
                if (pages.Get(index))
                {
                    var key = (blockBase + (ulong)index * Page, reads);
                    var count = Counts.GetValueOrDefault(key) + delta;
                    Assert.True(count >= 0);
                    Counts[key] = count;
                }
            }
        }

        public bool Watched(ulong address, bool reads) => Counts.GetValueOrDefault((address & ~(Page - 1), reads)) != 0;

        public int Live => Counts.Values.Sum();
    }

    private long _now = 1;
    private readonly List<string> _lines = new();

    private static long Ms(double ms) => (long)(ms * Stopwatch.Frequency / 1000.0);

    private HoldWindowCensus Create(FakeWatches watches) =>
        new(watches, () => _now, sampleEvery: 1, windowMs: 40, afterSeconds: 0, gapMs: 4, maxPages: 100000, armReads: true)
        {
            Output = _lines.Add,
        };

    // Serial 1: the front writes 0x100000 and renders an image at 0x800000. Serials 2 and 3 (3 the present) are the
    // tail: 2 samples the image and writes 0x300000; 3 writes 0x400000. Serial 1 completes before the first post buffer.
    private void RecordFrontAndTail(HoldWindowCensus census)
    {
        census.NoteWrite(0x100000, 0x100, OverlapWrite.Storage, OverlapTag.StorageWritten, 0xF1);
        census.NoteImage(0x800000, 0x10000, written: true);
        census.EndOp();
        census.OnCommit(1, present: false);
        census.NoteImage(0x800000, 0x10000, written: false);
        census.NoteWrite(0x300000, 0x100, OverlapWrite.Storage, OverlapTag.StorageWritten, 0xA2);
        census.EndOp();
        census.OnCommit(2, present: false);
        census.NoteWrite(0x400000, 0x40, OverlapWrite.Copy, OverlapTag.Other, 0);
        census.EndOp();
        census.OnCommit(3, present: true);
        census.OnCompleted(1);
    }

    [Fact]
    public void PostReadsAreClassedByTheirLastWriter()
    {
        var census = Create(new FakeWatches());
        RecordFrontAndTail(census);

        // P+1 reads the front's range, the tail's range and one nothing wrote, and writes 0x600000.
        census.NoteOpProgram(0xB1);
        census.MarkRead(0x100010, 0x10, OverlapTag.Constant, staged: false);
        census.MarkRead(0x300020, 0x10, OverlapTag.StorageRead, staged: false);
        census.MarkRead(0x500000, 0x10, OverlapTag.Constant, staged: false);
        census.NoteWrite(0x600000, 0x40, OverlapWrite.Storage, OverlapTag.StorageWritten, 0xB1);
        census.EndOp();
        _now += Ms(1);
        census.OnCommit(4, present: false);
        // P+2 reads what P+1 wrote and stores into the image the tail samples (the tail would see it if reordered).
        census.MarkRead(0x600000, 0x40, OverlapTag.StorageRead, staged: false);
        census.NoteWrite(0x800100, 0x10, OverlapWrite.Storage, OverlapTag.StorageWritten, 0xB2);
        census.EndOp();
        _now += Ms(1);
        census.OnCommit(5, present: false);
        // The stream paused: the next frame's first buffer closes the post-present buffers.
        _now += Ms(10);
        census.OnCommit(6, present: false);

        var line = Assert.Single(_lines, l => l.StartsWith("[HOLD-CENSUS] A ", StringComparison.Ordinal));
        Assert.Contains("hold=P-1..P (2)", line);
        Assert.Contains("post=2", line);
        Assert.Contains("reads=4 same_buffer=0 post=1 hold=1 front=1 older=0 none=1", line);
        Assert.Contains("war=1 waw=0", line);
        Assert.Contains(_lines, l => l.Contains("read_of_hold_write post=P+1") && l.Contains("range=0x300020+0x10") && l.Contains("writer=P-1"));
    }

    [Fact]
    public void WindowAttributesGuestAndHostAccessesAndGivesEveryWatchBack()
    {
        var watches = new FakeWatches();
        var census = Create(watches);
        RecordFrontAndTail(census);
        census.OnCommit(4, present: false);

        // The present completes: the hold set's writes are read-watched, its reads (the image) write-watched.
        census.OnCompleted(3);
        Assert.True(watches.Watched(0x300000, reads: true));
        Assert.True(watches.Watched(0x400000, reads: true));
        Assert.True(watches.Watched(0x800000, reads: false));
        Assert.False(watches.Watched(0x100000, reads: true));

        _now += Ms(2);
        Assert.True(census.TryHandleFault(FaultKind.Read, 0x300010, out _));
        Assert.False(watches.Watched(0x300000, reads: true));
        Assert.True(census.TryHandleFault(FaultKind.Write, 0x800200, out _));
        // A store on a page the census does not hold is seen but left to its owner.
        Assert.False(census.TryHandleFault(FaultKind.Write, 0x900000, out _));
        // The host copies a range the hold set writes while recording the next frame.
        census.MarkRead(0x400000, 0x20, OverlapTag.Constant, staged: true);

        _now += Ms(50);
        census.OnCommit(5, present: false);
        Assert.Equal(0, watches.Live);
        var window = Assert.Single(_lines, l => l.StartsWith("[HOLD-CENSUS] B ", StringComparison.Ordinal));
        Assert.Contains("load_data=1", window);
        Assert.Contains("store_into_hold_read=1", window);
        Assert.Contains("other_faults_store=1", window);
        Assert.Contains("host_staged=1", window);
        Assert.Contains("hazard_ms=2.0,2.0", window);
        Assert.Contains(_lines, l => l.Contains("guest_load_of_hold_write") && l.Contains("writer_prog=00000000000000A2"));
    }

    [Fact]
    public void LabelLoadsAreWaitsNotHazards()
    {
        var census = Create(new FakeWatches());
        census.OnCommit(1, present: false);
        census.OnCompleted(1);
        census.NoteWrite(0x200000, 8, OverlapWrite.EopLabel, OverlapTag.Other, 0);
        census.OnCommit(2, present: true);
        census.OnCommit(3, present: false);
        census.OnCompleted(2);
        Assert.True(census.TryHandleFault(FaultKind.Read, 0x200000, out _));
        _now += Ms(50);
        census.OnCommit(4, present: false);
        var window = Assert.Single(_lines, l => l.StartsWith("[HOLD-CENSUS] B ", StringComparison.Ordinal));
        Assert.Contains("load_label=1 load_data=0", window);
        Assert.Contains("hazard_ms= ", window + " ");
    }

    // Eight job threads fault on one read-watched page at once: the first is attributed and lets the page go, the
    // others (and a fault after the window closed, before the guest applied the release) are retried, not declined.
    [Fact]
    public void ConcurrentAndLateFaultsOnAReleasedPageAreRetried()
    {
        var watches = new FakeWatches();
        var census = Create(watches);
        RecordFrontAndTail(census);
        census.OnCommit(4, present: false);
        census.OnCompleted(3);
        Assert.True(census.TryHandleFault(FaultKind.Read, 0x300010, out _));
        for (var thread = 0; thread < 7; thread++)
        {
            Assert.True(census.TryHandleFault(FaultKind.Read, 0x300010, out _));
        }

        _now += Ms(50);
        census.OnCommit(5, present: false);
        Assert.Equal(0, watches.Live);
        Assert.True(census.TryHandleFault(FaultKind.Read, 0x400000, out _));
        // A page the census never held is left to its owner.
        Assert.False(census.TryHandleFault(FaultKind.Read, 0x900000, out _));
        var window = Assert.Single(_lines, l => l.StartsWith("[HOLD-CENSUS] B ", StringComparison.Ordinal));
        Assert.Contains("load_data=1 ", window);
        Assert.Contains("late_faults=7 ", window);
    }

    // A present that completes while another window is open is skipped, never armed later.
    [Fact]
    public void APresentCompletedDuringAnOpenWindowIsNotArmedLate()
    {
        var watches = new FakeWatches();
        var census = Create(watches);
        RecordFrontAndTail(census);
        census.OnCommit(4, present: false);
        census.OnCompleted(3);
        census.NoteWrite(0x700000, 0x40, OverlapWrite.Storage, OverlapTag.StorageWritten, 0xC1);
        census.OnCommit(5, present: true);
        census.OnCommit(6, present: false);
        census.OnCompleted(5);
        _now += Ms(50);
        census.OnCompleted(6);
        Assert.Equal(0, watches.Live);
        Assert.Contains(_lines, l => l.StartsWith("[HOLD-CENSUS] B ", StringComparison.Ordinal) && l.Contains("stale_skipped=1 "));
    }
}
