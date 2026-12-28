// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using System.Diagnostics;
using System.Text.Json;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The rule a command-processor read depends on: a read of bytes the GPU is still
/// writing must wait for exactly the submission writing them, and a read of any
/// other bytes must not wait at all.
/// </summary>
public sealed class MetalGpuWriteRangesTests
{
    // The cap the folding tests were written for; production keeps more records (MetalGpuWriteRanges).
    private const int FoldCap = 512;

    [Fact]
    public void AReadOutsideEveryRecordedRangeNeverWaits()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x1000, serial: 5);
        Assert.Equal(0UL, ranges.PendingSerial(0x2_0000, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x0_F000, 0x1000, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x1_1000, 0x1000, completed: 0));
    }

    // The writes over a constant are listed only when each is some program's whole binding of an arena. A write with a range of
    // its own next to them, whatever made it and wherever it came in the order, is one more reason to wait.
    [Theory]
    [InlineData("none", true)]
    [InlineData("small-store-after", false)]
    [InlineData("small-store-before", false)]
    [InlineData("copy", false)]
    [InlineData("exact-copy", false)]
    [InlineData("fill", false)]
    [InlineData("label", false)]
    [InlineData("writeback", false)]
    [InlineData("address-store", false)]
    [InlineData("unbounded", false)]
    [InlineData("unknown-program", false)]
    [InlineData("small-store-beside", true)]
    [InlineData("small-store-landed", true)]
    public void OnlyWholeBindingsAreListedAsSuch(string other, bool listed)
    {
        const ulong arena = 0x100_0000;
        const ulong constant = arena + 0x1_FD48;
        var ranges = new MetalGpuWriteRanges { KeepsWholeBindingsApart = true };
        void Whole(ulong program, ulong serial)
        {
            ranges.Writer = program;
            ranges.Note(arena, 0x20_0000, serial);
            ranges.Writer = 0;
        }

        if (other == "small-store-before") Small(constant, 7);
        if (other == "small-store-landed") Small(constant, 4);
        Whole(0xA, 7);
        switch (other)
        {
            case "small-store-after": Small(constant, 7); break;
            case "small-store-beside": Small(constant + 0x100, 7); break;
            case "copy": ranges.Note(constant, 16, 7, MetalGpuWriteOrigin.Copy); break;
            case "exact-copy": ranges.Note(constant, 16, 7, MetalGpuWriteOrigin.Copy, exact: true); break;
            case "fill": ranges.Note(constant - 0x100, 0x200, 7, MetalGpuWriteOrigin.Fill); break;
            case "label": ranges.Note(constant, 8, 7, MetalGpuWriteOrigin.EndOfPipeLabel); break;
            case "writeback": ranges.Note(arena, 0x20_0000, 7, MetalGpuWriteOrigin.ImageWriteback); break;
            case "address-store": ranges.Note(arena, 0x20_0000, 7, MetalGpuWriteOrigin.DeviceAddress); break;
            case "unbounded": ranges.NoteUnbounded(7); break;
            case "unknown-program": Whole(0, 7); break;
        }

        Whole(0xB, 8);
        var writes = new List<(ulong Writer, ulong Bytes, ulong Serial)>();
        Assert.Equal(listed, ranges.TryListWholeBindings(constant, 16, completed: 5, writes));
        Assert.Equal(8UL, ranges.PendingSerial(constant, 16, completed: 5));
        if (listed)
        {
            Assert.Equal([(0xAUL, 0x20_0000UL, 7UL), (0xBUL, 0x20_0000UL, 8UL)], writes);
        }

        // Everything landed: there is nothing to list, and nothing to wait for.
        Assert.False(ranges.TryListWholeBindings(constant, 16, completed: 8, writes));

        void Small(ulong address, ulong serial)
        {
            ranges.Writer = 0xC;
            ranges.Note(address, 16, serial);
            ranges.Writer = 0;
        }
    }

    // An answer kept about a range holds until a write that could reach it is recorded; one elsewhere, and one that lands,
    // leave it.
    [Fact]
    public void AWatchedRangeIsToldOfEveryWriteThatCouldReachIt()
    {
        var ranges = new MetalGpuWriteRanges { Writer = 0xA };
        ranges.Note(0x100_0000, 0x20_0000, serial: 3);
        ranges.Watch(0x110_0000, 0x112_0000);
        var stamp = ranges.WatchStamp;
        void Moved(bool moved)
        {
            Assert.Equal(moved, ranges.WatchStamp != stamp);
            stamp = ranges.WatchStamp;
        }

        ranges.Note(0x112_0000, 0x1000, serial: 4);
        ranges.Note(0x10F_F000, 0x1000, serial: 4, MetalGpuWriteOrigin.EndOfPipeLabel);
        Moved(false);
        ranges.Retire(3);
        Moved(false);
        ranges.Note(0x111_FFFF, 1, serial: 4);
        Moved(true);
        ranges.Note(0x110_0000, 8, serial: 4, MetalGpuWriteOrigin.EndOfPipeLabel);
        Moved(true);
        // The same binding again: its record stays, its order moves.
        ranges.Note(0x100_0000, 0x20_0000, serial: 5);
        Moved(true);
        ranges.Note(0x100_0000, 0x20_0000, serial: 5);
        Moved(true);
        ranges.NoteUnbounded(5);
        Moved(true);
        ranges.Watch(0, 0x1000);
        Moved(true);
    }

    // With the records not kept apart, as they are without the switch, a store taken into an arena's record leaves its mark,
    // also when the switch is set afterwards.
    [Fact]
    public void ARecordThatTookAnotherWriteInIsNoWholeBinding()
    {
        var ranges = new MetalGpuWriteRanges { Writer = 0xA };
        ranges.Note(0x100_0000, 0x20_0000, serial: 7);
        ranges.Note(0x100_1000, 16, serial: 7);
        Assert.Equal(1, ranges.Count);
        ranges.KeepsWholeBindingsApart = true;
        var writes = new List<(ulong Writer, ulong Bytes, ulong Serial)>();
        Assert.False(ranges.TryListWholeBindings(0x100_1000, 4, completed: 0, writes));

        ranges.Note(0x100_0000, 0x20_0000, serial: 8);
        ranges.Note(0x100_0000, 0x20_0000, serial: 8);
        Assert.Equal(2, ranges.Count);
        Assert.True(ranges.TryListWholeBindings(0x100_1000, 4, completed: 7, writes));
        Assert.Equal([(0xAUL, 0x20_0000UL, 8UL)], writes);
    }

    // Folding the oldest records joins spans of different writes.
    [Fact]
    public void AFoldedRecordIsNoWholeBinding()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap) { KeepsWholeBindingsApart = true, Writer = 0xA };
        for (var index = 0; index < FoldCap + 8; index++)
        {
            ranges.Note(0x100_0000 + ((ulong)index * 0x20_0000), 0x10_0000, serial: 7);
        }

        Assert.NotEqual(0, ranges.Folds);
        var writes = new List<(ulong Writer, ulong Bytes, ulong Serial)>();
        Assert.False(ranges.TryListWholeBindings(0x100_0000, 4, completed: 0, writes));
        Assert.True(ranges.TryListWholeBindings(0x100_0000 + ((ulong)(FoldCap + 7) * 0x20_0000), 4, completed: 0, writes));
    }

    // Asked with every command buffer that completes: it allocates only for the bindings whose reach it takes back.
    [Fact]
    public void RetiringRecordsAllocatesNothing()
    {
        var ranges = new MetalGpuWriteRanges();
        var serial = 0ul;
        Assert.Equal(0, SharpEmu.Tests.Shared.AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            for (var round = 0; round < 100; round++)
            {
                ranges.Note(0x9000, 0x100, ++serial);
                ranges.Retire(serial);
            }
        }));
    }

    // One title's BVH finalize: one submission writes 8 bytes at +0x90 of a header, then rewrites the
    // whole header. The second write widens the first's record; a read below +0x90 must still find it pending,
    // including once older records retire and the bounds shrink to the live ones.
    [Fact]
    public void AWriteMergedIntoASmallerRecordOfItsSubmissionCoversEveryByteItGained()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x9000, 0x100, serial: 1);
        ranges.Retire(1);

        ranges.Note(0x1090, 0x8, serial: 2);
        ranges.Note(0x1000, 0x100, serial: 2);

        Assert.True(ranges.MayCover(0x1060, 4));
        Assert.Equal(2UL, ranges.PendingSerial(0x1060, 4, completed: 1));
        Assert.Equal(2UL, ranges.PendingSerial(0x10F8, 8, completed: 1));
        Assert.Equal(0UL, ranges.PendingSerial(0x1100, 4, completed: 1));
    }

    // Writes of one submission that touch share a record, and with it the newest one's sequence. A copy whose bytes the host
    // answers reads from (MetalRenderHost.CopyReads.cs) keeps its own, before and after the writes next to it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnExactWriteKeepsItsOwnRecordBesideTheWritesItTouches(bool exact)
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1000, 0x100, serial: 2);
        var copy = ranges.Note(0x1100, 0x40, serial: 2, MetalGpuWriteOrigin.Copy, exact);
        var after = ranges.Note(0x1140, 0x100, serial: 2);

        Assert.Equal(exact ? copy : after, ranges.LatestSequence(0x1100, 0x40));
        Assert.Equal(after, ranges.LatestSequence(0x1140, 4));
        Assert.Equal(2UL, ranges.PendingSerial(0x1000, 4, completed: 1));
        Assert.Equal(2UL, ranges.PendingSerial(0x113C, 4, completed: 1));
        Assert.Equal(2UL, ranges.PendingSerial(0x1140, 4, completed: 1));

        // A store over a part of it is newer there, and the same copy made again is newer than that.
        var store = ranges.Note(0x1120, 4, serial: 2);
        Assert.Equal(store, ranges.LatestSequence(0x1100, 0x40));
        Assert.Equal(exact ? copy : store, ranges.LatestSequence(0x1100, 0x20));
        var count = ranges.Count;
        var again = ranges.Note(0x1100, 0x40, serial: 2, MetalGpuWriteOrigin.Copy, exact);
        Assert.Equal(again, ranges.LatestSequence(0x1100, 0x40));
        Assert.Equal(count, ranges.Count);

        ranges.Retire(2);
        Assert.Equal(0UL, ranges.LatestSequence(0x1000, 0x1000));
    }

    // The log a dispatch's prefetched resolution is checked against (MetalRenderHost.IsConcurrentResolveStillCurrentAcrossDispatches).
    [Fact]
    public void TheWriteLogKeepsAWriteAfterItsRecordRetires()
    {
        var ranges = new MetalGpuWriteRanges();
        var before = ranges.WriteLogVersion;
        Assert.False(ranges.LoggedWriteSince(before, 0x1000, 0x100));

        ranges.Note(0x1080, 0x40, serial: 3);
        ranges.Retire(3);
        Assert.Equal(0UL, ranges.PendingSerial(0x1080, 0x40, completed: 3));
        // Retired, but written after `before`: a read of these bytes from before it is stale.
        Assert.True(ranges.LoggedWriteSince(before, 0x1000, 0x100));
        Assert.False(ranges.LoggedWriteSince(before, 0x2000, 0x100));
        Assert.False(ranges.LoggedWriteSince(ranges.WriteLogVersion, 0x1000, 0x100));

        // A write for a serial already retired is logged too.
        var after = ranges.WriteLogVersion;
        ranges.Note(0x3000, 0x10, serial: 2);
        Assert.True(ranges.LoggedWriteSince(after, 0x3000, 4));

        // An unbounded write covers every range.
        var unbounded = ranges.WriteLogVersion;
        ranges.NoteUnbounded(serial: 4);
        Assert.True(ranges.LoggedWriteSince(unbounded, 0x7000_0000, 4));

        // Past what the log holds, every range counts as written.
        for (var index = 0; index < 5000; index++)
        {
            ranges.Note(0x900000 + ((ulong)index * 0x100), 0x10, serial: 10);
        }

        Assert.True(ranges.LoggedWriteSince(after, 0x5000, 4));
    }

    // Labels are looked up by page: a narrow read finds one on its page, including one that
    // straddles a page boundary, and finds none once it retires; a wide read scans them all.
    [Fact]
    public void ALabelIsFoundThroughItsPagesUntilItRetires()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x10_0FFC, 8, serial: 3, MetalGpuWriteOrigin.EndOfPipeLabel);
        ranges.Note(0x50_0000, 4, serial: 7, MetalGpuWriteOrigin.EndOfPipeLabel);
        Assert.Equal(3UL, ranges.PendingSerial(0x10_0FF0, 0x10, completed: 0));
        Assert.Equal(3UL, ranges.PendingSerial(0x10_1000, 4, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_2000, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));
        Assert.Equal(7UL, ranges.PendingSerial(0x50_0000, 4, completed: 0));
        // 0x100 pages: past the page look-ups, so the labels are scanned.
        Assert.Equal(7UL, ranges.PendingSerial(0x4F_0000, 0x10_0000 + 0x1000, completed: 0));

        Assert.Equal(0UL, ranges.PendingSerial(0x10_0FF0, 0x10, completed: 3));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_1000, 4, completed: 3));
        Assert.Equal(7UL, ranges.PendingSerial(0x50_0000, 4, completed: 3));
        Assert.Equal(0UL, ranges.PendingSerial(0x50_0000, 4, completed: 7));
    }

    [Fact]
    public void AReadInsideARecordedRangeWaitsForThatSubmissionOnly()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x1000, serial: 5);
        ranges.Note(0x3_0000, 0x1000, serial: 9);
        Assert.Equal(5UL, ranges.PendingSerial(0x1_0800, 0x10, completed: 0));
        Assert.Equal(9UL, ranges.PendingSerial(0x3_0800, 0x10, completed: 0));
        // Overlapping two records waits for the later of them, which covers both.
        Assert.Equal(9UL, ranges.PendingSerial(0x1_0000, 0x3_0000, completed: 0));
    }

    [Fact]
    public void ACompletedSubmissionStopsBeingWaitedFor()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x1000, serial: 5);
        Assert.Equal(5UL, ranges.PendingSerial(0x1_0000, 0x10, completed: 4));
        Assert.Equal(0UL, ranges.PendingSerial(0x1_0000, 0x10, completed: 5));
        Assert.Equal(0, ranges.Count);
        Assert.True(ranges.IsEmpty);
    }

    [Fact]
    public void AnUnboundedWriteMakesEveryReadWaitUntilItCompletes()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.NoteUnbounded(serial: 7);
        Assert.Equal(7UL, ranges.PendingSerial(0xDEAD_0000, 0x10, completed: 6));
        Assert.Equal(0UL, ranges.PendingSerial(0xDEAD_0000, 0x10, completed: 7));
    }

    [Fact]
    public void RepeatedBindingsOfOneRangeInOneSubmissionStayOneRecord()
    {
        var ranges = new MetalGpuWriteRanges();
        for (var index = 0; index < 1000; index++)
        {
            ranges.Note(0x1_0000, 0x1000, serial: 3);
        }

        Assert.Equal(1, ranges.Count);
        Assert.Equal(0L, ranges.Folds);
        Assert.Equal(3UL, ranges.PendingSerial(0x1_0400, 0x10, completed: 2));
    }

    [Fact]
    public void FoldingManyRecordsNeverLosesAPendingWrite()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap);
        // Disjoint pages, each in its own submission, far past the record cap.
        for (var index = 0UL; index < 4096; index++)
        {
            ranges.Note(0x10_0000 + (index * 0x2000), 0x1000, serial: index + 1);
        }

        Assert.True(ranges.Folds > 0);
        // Every write is still pending, so every one of them is still waited for.
        for (var index = 0UL; index < 4096; index++)
        {
            Assert.True(ranges.PendingSerial(0x10_0000 + (index * 0x2000), 0x1000, completed: 0) >= index + 1);
        }
    }

    [Fact]
    public void TheLatestSequenceOverARangeIsItsNewestWriteAndFoldingKeepsTheMax()
    {
        var ranges = new MetalGpuWriteRanges();
        var first = ranges.Note(0x1_0000, 0x1000, serial: 5);
        var second = ranges.Note(0x1_0800, 0x1000, serial: 6);
        Assert.True(second > first);
        Assert.Equal(second, ranges.LatestSequence(0x1_0800, 4));
        Assert.Equal(first, ranges.LatestSequence(0x1_0000, 4));
        Assert.Equal(0UL, ranges.LatestSequence(0x9_0000, 4));

        // A write that merges into an earlier record of its submission carries its own,
        // newer sequence over the whole record.
        var merged = ranges.Note(0x1_0400, 0x10, serial: 5);
        Assert.Equal(merged, ranges.LatestSequence(0x1_0000, 4));

        // Folded records keep the largest sequence of their parts.
        var folding = new MetalGpuWriteRanges(FoldCap);
        var newest = 0UL;
        for (var index = 0UL; index < 4096; index++)
        {
            newest = Math.Max(newest, folding.Note(0x10_0000 + (index * 0x2000), 0x1000, serial: index + 1));
        }

        Assert.True(folding.Folds > 0);
        Assert.Equal(newest, folding.LatestSequence(0x10_0000, 0x2000UL * 4096));
        for (var index = 0UL; index < 4096; index += 97)
        {
            var address = 0x10_0000 + (index * 0x2000);
            Assert.True(folding.LatestSequence(address, 4) >= index + 1);
        }
    }

    [Fact]
    public void EveryWriteOriginHasAReportName()
    {
        Assert.Equal(MetalGpuWriteOrigins.Count, MetalGpuWriteOrigins.Names.Length);
        Assert.Equal("device_address", MetalGpuWriteOrigins.Names[(int)MetalGpuWriteOrigin.DeviceAddress]);
        Assert.Equal("unbounded", MetalGpuWriteOrigins.Names[(int)MetalGpuWriteOrigin.Unbounded]);
    }

    [Fact]
    public void AStoreThroughThePageTableAtAnEvaluatedRangeIsWaitedForLikeAnyOther()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x1000, serial: 5, MetalGpuWriteOrigin.DeviceAddress);
        Assert.Equal(5UL, ranges.PendingSerial(0x1_0800, 8, completed: 0));
        Assert.Equal(MetalGpuWriteOrigin.DeviceAddress, ranges.LastMatch.Origin);
        Assert.Equal(1, ranges.RecordsFrom(MetalGpuWriteOrigin.DeviceAddress));
        // A store the planner could not evaluate has no range, so every read waits.
        ranges.NoteUnbounded(serial: 9);
        Assert.Equal(9UL, ranges.PendingSerial(0xDEAD_0000, 8, completed: 0));
        Assert.Equal(MetalGpuWriteOrigin.Unbounded, ranges.LastMatch.Origin);
    }

    [Fact]
    public void ClearingAfterAFullWaitDropsEverything()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x1000, serial: 5);
        ranges.NoteUnbounded(serial: 5);
        ranges.Clear(completed: 5);
        Assert.True(ranges.IsEmpty);
        Assert.Equal(0UL, ranges.PendingSerial(0x1_0000, 0x1000, completed: 5));
        Assert.False(ranges.MayCover(0x1_0000, 0x1000));
    }

    /// <summary>
    /// The cheap test the command stream uses for every packet it reads. It may say
    /// yes when the full test would say no, but it must never say no when a recorded
    /// write covers the bytes.
    /// </summary>
    [Fact]
    public void TheCheapCoverTestNeverMissesARecordedWrite()
    {
        var ranges = new MetalGpuWriteRanges();
        Assert.False(ranges.MayCover(0x1_0000, 0x10));

        ranges.Note(0x2_0000, 0x1000, serial: 5);
        Assert.True(ranges.MayCover(0x2_0000, 0x10));
        Assert.True(ranges.MayCover(0x2_0FF0, 0x20));
        Assert.False(ranges.MayCover(0x1_0000, 0x10));
        Assert.False(ranges.MayCover(0x2_1000, 0x10));

        ranges.Note(0x9_0000, 0x1000, serial: 6);
        // The bounds span both records, so the gap between them answers yes; what
        // matters is that neither record is ever missed.
        Assert.True(ranges.MayCover(0x2_0000, 0x10));
        Assert.True(ranges.MayCover(0x9_0800, 0x10));
        Assert.False(ranges.MayCover(0x9_1000, 0x10));

        ranges.Retire(completed: 5);
        Assert.False(ranges.MayCover(0x2_0000, 0x10));
        Assert.True(ranges.MayCover(0x9_0800, 0x10));

        ranges.Retire(completed: 6);
        Assert.False(ranges.MayCover(0x9_0800, 0x10));

        // An unbounded write covers everything until it completes.
        ranges.NoteUnbounded(serial: 9);
        Assert.True(ranges.MayCover(0xDEAD_0000, 0x10));
    }

    // A dispatch's V# store and its raw-pointer store (a 16 MiB device-address range from the pointer, below the V#) are
    // noted in one bind, so the newer note widens the V# record downwards. The bounds kept the V# record's own span, and a
    // CPU read of the raw-pointer bytes (a last-provoking draw's indices) was answered "nothing pending" before any walk.
    [Fact]
    public void ARecordWidenedBySameSubmissionWriteStillPassesTheCheapCoverTest()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x10_0800, 0x100, serial: 5);
        ranges.Note(0x10_0000, 0x100_0000, serial: 5, MetalGpuWriteOrigin.DeviceAddress);
        Assert.Equal(1, ranges.Count);

        // Below the first record and past it, both only inside the widened one.
        Assert.Equal(5UL, ranges.PendingSerial(0x10_0400, 0x18, completed: 0));
        Assert.True(ranges.MayCover(0x10_0400, 0x18));
        Assert.True(ranges.MayCover(0x80_0000, 0x10));
        Assert.True(ranges.MayCover(0x10F_FFF0, 0x10));
        Assert.False(ranges.MayCover(0x110_0000, 0x10));
        Assert.False(ranges.MayCover(0x0F_FFF0, 0x10));

        ranges.Retire(completed: 5);
        Assert.False(ranges.MayCover(0x10_0400, 0x18));
    }

    [Fact]
    public void FoldingKeepsTheCheapCoverTestHonest()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap);
        for (var index = 0UL; index < 2048; index++)
        {
            ranges.Note(0x10_0000 + (index * 0x2000), 0x1000, serial: index + 1);
        }

        Assert.True(ranges.Folds > 0);
        for (var index = 0UL; index < 2048; index++)
        {
            Assert.True(ranges.MayCover(0x10_0000 + (index * 0x2000), 0x1000));
        }
    }

    [Fact]
    public void LabelWritesNeverWidenTheFoldOfOrdinaryRecords()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap);
        for (ulong i = 0; i < 2000; i++)
        {
            ranges.Note(0x80_0000_0000UL + i * 0x40_0000, 8, serial: 1 + i, MetalGpuWriteOrigin.EndOfPipeLabel);
            ranges.Note(0x1_0000UL + i * 0x100, 0x10, serial: 1 + i);
        }

        Assert.Equal(0UL, ranges.PendingSerial(0x80_0000_0008UL, 0x100, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x7F_0000_0000UL, 0x1000, completed: 0));
    }

    [Fact]
    public void AReadOverlappingALabelStillReportsItsSerial()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap);
        for (ulong i = 0; i < 1500; i++)
        {
            ranges.Note(0x80_0000_0000UL + i * 0x1000, 4, serial: 10 + i, MetalGpuWriteOrigin.EndOfPipeLabel);
        }

        Assert.Equal(10UL + 700, ranges.PendingSerial(0x80_0000_0000UL + 700 * 0x1000 + 2, 1, completed: 0));
        Assert.Equal(MetalGpuWriteOrigin.EndOfPipeLabel, ranges.LastMatch.Origin);
        Assert.Equal(0UL, ranges.PendingSerial(0x80_0000_0000UL + 700 * 0x1000 + 4, 4, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x80_0000_0000UL + 700 * 0x1000 + 2, 1, completed: 10 + 700));
        ranges.Retire(5000);
        Assert.True(ranges.IsEmpty);
    }

    [Fact]
    public void FoldingScatteredRecordsKeepsEveryByteCoveredWithoutSpanningUnrelatedMemory()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap);
        const int n = 3000;
        // Two far-apart clusters of scattered 8-byte records.
        ulong AddressOf(int i) => (i % 2 == 0 ? 0x1000_0000UL : 0x9000_0000UL) + (ulong)(i / 2) * 0x40;
        for (var i = 0; i < n; i++)
        {
            ranges.Note(AddressOf(i), 8, serial: 1UL + (ulong)i);
        }

        Assert.True(ranges.Folds > 0);
        for (var i = 0; i < n; i++)
        {
            Assert.True(ranges.PendingSerial(AddressOf(i), 8, completed: 0) >= 1UL + (ulong)i);
        }

        // The gap between the clusters is never reported as written.
        Assert.Equal(0UL, ranges.PendingSerial(0x4000_0000UL, 0x1000, completed: 0));
    }

    // The snapshot a thread other than the worker takes answers as PendingSerial does for records the
    // GPU has not finished, without retiring any (the worker's records are left as they were).
    [Fact]
    public void TheSnapshotAnswersLikeThePendingQueryAndRetiresNothing()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x1000, serial: 5);
        ranges.Note(0x10_0FFC, 8, serial: 3, MetalGpuWriteOrigin.EndOfPipeLabel);
        ranges.Note(0x3_0000, 0x100, serial: 9);

        Assert.True(ranges.TryPendingSerialSnapshot(0x1_0800, 0x10, completed: 0, out var buffer));
        Assert.Equal(5UL, buffer);
        Assert.True(ranges.TryPendingSerialSnapshot(0x10_1000, 4, completed: 0, out var label));
        Assert.Equal(3UL, label);
        Assert.True(ranges.TryPendingSerialSnapshot(0x2_0000, 0x10, completed: 0, out var none));
        Assert.Equal(0UL, none);

        // Finished by the GPU: not pending, and still recorded until the worker retires it.
        Assert.True(ranges.TryPendingSerialSnapshot(0x1_0800, 0x10, completed: 5, out var finished));
        Assert.Equal(0UL, finished);
        Assert.Equal(3, ranges.Count);
        Assert.True(ranges.TryPendingSerialSnapshot(0x3_0000, 0x10, completed: 5, out var later));
        Assert.Equal(9UL, later);
    }

    // Marking the slices of a run in one pass answers what a PendingSerial per slice does: storage
    // records, labels (looked up by page or scanned), retired records and an unbounded write.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void MarkingSlicesAgreesWithAQueryPerSlice(int seed)
    {
        var random = new Random(seed);
        const ulong Base = 0x100_0000;
        for (var round = 0; round < 200; round++)
        {
            var ranges = new MetalGpuWriteRanges();
            for (var record = random.Next(0, 24); record > 0; record--)
            {
                var origin = random.Next(3) == 0 ? MetalGpuWriteOrigin.EndOfPipeLabel : MetalGpuWriteOrigin.StorageBuffer;
                var size = origin == MetalGpuWriteOrigin.EndOfPipeLabel ? 4UL * (ulong)random.Next(1, 3) : (ulong)random.Next(1, 0x6000);
                ranges.Note(Base + (ulong)random.Next(0, 0x50000), size, serial: (ulong)random.Next(1, 10), origin);
            }

            if (random.Next(8) == 0)
            {
                ranges.NoteUnbounded((ulong)random.Next(1, 10));
            }

            var completed = (ulong)random.Next(0, 10);
            var sliceSize = 0x1000UL * (ulong)random.Next(1, 3);
            var count = random.Next(1, 70);
            var address = Base + 0x1000UL * (ulong)random.Next(0, 0x40);
            var pending = new bool[count];
            var any = ranges.MarkPending(address, sliceSize, completed, pending);

            var expectedAny = false;
            for (var slice = 0; slice < count; slice++)
            {
                var expected = ranges.PendingSerial(address + sliceSize * (ulong)slice, sliceSize, completed) != 0;
                Assert.Equal(expected, pending[slice]);
                expectedAny |= expected;
            }

            Assert.Equal(expectedAny, any);
        }
    }

    // Whether work of a serial not yet completed (or a later one) wrote a range answers what
    // PendingSerial >= serial does, for the newest serial from its exact ranges and for an older
    // one from the records, over labels and an unbounded write. Past 512 records a fold widens
    // the records, so PendingSerial may answer yes where the exact ranges do not, never the
    // other way round.
    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(3, false)]
    [InlineData(4, true)]
    [InlineData(5, true)]
    public void WrittenSinceAgreesWithThePendingSerial(int seed, bool folds)
    {
        var random = new Random(seed);
        const ulong Base = 0x200_0000;
        for (var round = 0; round < 60; round++)
        {
            var ranges = new MetalGpuWriteRanges();
            var serial = 1UL;
            for (var record = folds ? random.Next(600, 1200) : random.Next(0, 500); record > 0; record--)
            {
                serial += random.Next(6) == 0 ? 1UL : 0UL;
                var origin = random.Next(4) == 0 ? MetalGpuWriteOrigin.EndOfPipeLabel : MetalGpuWriteOrigin.StorageBuffer;
                var size = origin == MetalGpuWriteOrigin.EndOfPipeLabel ? 8UL : (ulong)random.Next(1, 0x3000);
                ranges.Note(Base + (ulong)random.Next(0, 0x80000), size, serial, origin);
            }

            if (random.Next(10) == 0)
            {
                ranges.NoteUnbounded(serial - (ulong)random.Next(0, 2));
            }

            var completed = (ulong)random.Next(0, (int)serial);
            for (var query = 0; query < 40; query++)
            {
                var since = completed + 1 + (ulong)random.Next(0, (int)(serial - completed) + 1);
                var address = Base + (ulong)random.Next(0, 0x80000);
                var size = (ulong)random.Next(1, 0x4000);
                var written = ranges.WrittenSince(address, size, since);
                var pending = ranges.PendingSerial(address, size, completed) >= since;
                if (folds)
                {
                    Assert.True(pending || !written);
                }
                else
                {
                    Assert.Equal(pending, written);
                }
            }
        }
    }


    // A write fence covers a read only when every write over its bytes in the serial it waits
    // for was stamped: a write noted after the stamp, a merge into a stamped record, a label, an
    // unbounded write or a newer serial over the bytes each sends the read back to the serial.
    [Fact]
    public void AWriteFenceCoversOnlyWritesStampedBeforeIt()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000, 0x100, serial: 4);
        ranges.Note(0x10_0000, 0x100, serial: 5);
        ranges.Note(0x20_0000, 0x100, serial: 5);
        Assert.Equal(0UL, ranges.WriteFence(0x10_0000, 4, serial: 5));

        ranges.StampFence(serial: 5, fence: 1);
        Assert.Equal(1UL, ranges.WriteFence(0x10_0000, 4, serial: 5));
        // The older serial's record is the caller's to wait for, not the fence's.
        Assert.Equal(1UL, ranges.WriteFence(0x1_0000, 0x10_0000, serial: 5));
        Assert.Equal(0UL, ranges.WriteFence(0x1_0000, 4, serial: 4));

        // A later write into a stamped record makes it wait for the next fence.
        ranges.Note(0x20_0000, 0x200, serial: 5);
        Assert.Equal(0UL, ranges.WriteFence(0x20_0000, 4, serial: 5));
        Assert.Equal(1UL, ranges.WriteFence(0x10_0000, 4, serial: 5));
        ranges.StampFence(serial: 5, fence: 2);
        Assert.Equal(2UL, ranges.WriteFence(0x20_0000, 4, serial: 5));
        Assert.Equal(2UL, ranges.WriteFence(0x10_0000, 0x10_0100, serial: 5));
        Assert.Equal(1UL, ranges.WriteFence(0x10_0000, 4, serial: 5));

        // A newer serial over the bytes, or a label, is not behind the fence.
        ranges.Note(0x10_0080, 4, serial: 6);
        Assert.Equal(0UL, ranges.WriteFence(0x10_0000, 0x100, serial: 5));
        ranges.Note(0x20_0100, 8, serial: 5, MetalGpuWriteOrigin.EndOfPipeLabel);
        ranges.StampFence(serial: 5, fence: 3);
        Assert.Equal(0UL, ranges.WriteFence(0x20_0100, 8, serial: 5));

        ranges.NoteUnbounded(serial: 5);
        Assert.Equal(0UL, ranges.WriteFence(0x20_0000, 4, serial: 5));
    }

    // A write recorded but not encoded yet is behind the fence in the command buffer: its record takes the first fence
    // planted after it is encoded, and until then a read of any of its bytes waits for the serial.
    [Fact]
    public void AWriteHeldBackTakesNoFence()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x10_0000, 0x100, serial: 5);
        ranges.Note(0x20_0000, 0x100, serial: 5);
        ranges.StampFence(serial: 5, fence: 1, held: (address, size) => address < 0x20_0084 && 0x20_0080 < address + size);
        Assert.Equal(1UL, ranges.WriteFence(0x10_0000, 4, serial: 5));
        Assert.Equal(0UL, ranges.WriteFence(0x20_0000, 4, serial: 5));
        Assert.Equal(0UL, ranges.WriteFence(0x10_0000, 0x10_0100, serial: 5));

        ranges.StampFence(serial: 5, fence: 2);
        Assert.Equal(2UL, ranges.WriteFence(0x20_0080, 4, serial: 5));
        Assert.Equal(1UL, ranges.WriteFence(0x10_0000, 4, serial: 5));
    }

    // The indexes over the records and labels (the bucket dictionary PendingSerial uses, the hashed
    // counts the snapshot another thread reads) only let a query skip what cannot reach it: both
    // answer what the unindexed walk of every record and label answers, over narrow and wide writes,
    // labels, retirement, folds and clears.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void IndexedQueriesAgreeWithTheUnindexedWalk(int seed)
    {
        var random = new Random(seed);
        const ulong Base = 0x10_0000_0000;
        var ranges = new MetalGpuWriteRanges();
        var serial = 1UL;
        var completed = 0UL;
        for (var step = 0; step < 6000; step++)
        {
            switch (random.Next(20))
            {
                case 0:
                    completed = Math.Min(serial - 1, completed + (ulong)random.Next(0, 3));
                    ranges.Retire(completed);
                    break;
                case 1 when random.Next(40) == 0:
                    completed = serial - 1;
                    ranges.Clear(completed);
                    break;
                case 2:
                    serial++;
                    break;
                default:
                {
                    var origin = random.Next(5) == 0 ? MetalGpuWriteOrigin.EndOfPipeLabel : MetalGpuWriteOrigin.StorageBuffer;
                    var size = origin == MetalGpuWriteOrigin.EndOfPipeLabel ? 8UL
                        : random.Next(30) == 0 ? (ulong)random.Next(64, 200) << 20
                        : (ulong)random.Next(1, 0x40000);
                    ranges.Note(Base + ((ulong)random.Next(0, 0x4000) << 16), size, serial, origin);
                    break;
                }
            }

            for (var query = 0; query < 4; query++)
            {
                var address = Base + ((ulong)random.Next(0, 0x4000) << 16) + (ulong)random.Next(0, 0x10000);
                var size = random.Next(10) == 0 ? (ulong)random.Next(1, 64) << 20 : (ulong)random.Next(1, 0x2000);
                var expected = ranges.UnindexedPendingSerial(address, size, completed);
                Assert.True(ranges.TryPendingSerialSnapshot(address, size, completed, out var snapshot));
                Assert.Equal(expected, snapshot);
                Assert.Equal(expected, ranges.PendingSerial(address, size, completed));
                // The cheap test the host asks first must never rule out a range a live record covers.
                Assert.True(expected == 0 || ranges.MayCover(address, size));
            }
        }
    }
    // A range a query found nothing live over answers the next query without a walk, until a write
    // lands in the same 256-byte granule: the neighbours stay answered, the written one does not.
    [Fact]
    public void ACleanGranuleIsForgottenWhenAWriteLandsInIt()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x10_0000, 0x40, serial: 4);
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0100, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0100, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0200, 0x10, completed: 0));

        ranges.Note(0x10_0180, 8, serial: 6, MetalGpuWriteOrigin.EndOfPipeLabel);
        Assert.Equal(6UL, ranges.PendingSerial(0x10_0100, 0x100, completed: 0));
        Assert.Equal(6UL, ranges.PendingSerial(0x10_0180, 4, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0200, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0100, 0x10, completed: 0));

        // A write wider than the lookups drops every granule, and a granule next to the record
        // is not answered by the record that ends at its edge.
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0040, 0x10, completed: 0));
        ranges.Note(0x10_0000, 0x20_0000, serial: 9);
        Assert.Equal(9UL, ranges.PendingSerial(0x10_0040, 0x10, completed: 0));
        Assert.Equal(9UL, ranges.PendingSerial(0x10_0200, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x30_0000, 0x10, completed: 0));
    }

    // A wide write forgets every granule by moving the stamp they are kept under. When the stamps start over, a granule found
    // clean under the first one must not hold again.
    [Fact]
    public void AGranuleKeptUnderTheFirstStampIsGoneWhenTheStampsStartOver()
    {
        var ranges = new MetalGpuWriteRanges { CleanStampForTest = 1 };
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));

        ranges.CleanStampForTest = MetalGpuWriteRanges.MaxCleanStamp;
        ranges.Note(0x10_0000, 0x20_0000, serial: 9);

        Assert.Equal(1UL, ranges.CleanStampForTest);
        Assert.Equal(9UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));
    }

    // Granules of addresses whose number does not fit beside the stamp are not kept: one 2^48 bytes apart from another is not it.
    [Fact]
    public void AGranulePastTheKeptAddressesIsNotTakenForAnother()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1_0000_0010_0000, 0x40, serial: 4);
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));
        Assert.Equal(4UL, ranges.PendingSerial(0x1_0000_0010_0000, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x1_0000_0020_0000, 0x10, completed: 0));
        ranges.Note(0x1_0000_0020_0000, 0x40, serial: 5);
        Assert.Equal(5UL, ranges.PendingSerial(0x1_0000_0020_0000, 0x10, completed: 0));
    }

    // The log is a ring looked at from any version on: around its end, to its last slot, and past what it still has.
    [Fact]
    public void TheWriteLogAnswersAsAListOfEveryWriteDoes()
    {
        var random = new Random(11);
        var ranges = new MetalGpuWriteRanges();
        MetalWriteReach[] reaches = [new([(0x1000, 0x2000), (0x9000, 0x9800)]), new([(0x4000, 0x4100)]), new([])];
        var log = new List<(ulong Start, ulong End, MetalWriteReach? Reach)>();
        for (var step = 0; step < 3 * MetalGpuWriteRanges.WriteLogLength; step++)
        {
            var start = (ulong)random.Next(1, 0x1000) * 0x10;
            switch (random.Next(40))
            {
                case 0:
                    // Logged on both sides of the change.
                    var reach = reaches[random.Next(reaches.Length)];
                    ranges.NoteReachUnbounded(1 + (ulong)step, reach);
                    log.Add((0, ulong.MaxValue, reach));
                    log.Add((0, ulong.MaxValue, reach));
                    break;
                default:
                    var size = (ulong)random.Next(1, 0x40);
                    ranges.LogHostWrite(start, size);
                    log.Add((start, start + size, null));
                    break;
            }

            Assert.Equal((ulong)log.Count, ranges.WriteLogVersion);
            if (step % 7 != 0)
            {
                continue;
            }

            var age = random.Next(3) switch
            {
                0 => random.Next(0, 9),
                1 => random.Next(MetalGpuWriteRanges.WriteLogLength - 3, MetalGpuWriteRanges.WriteLogLength + 3),
                _ => random.Next(0, MetalGpuWriteRanges.WriteLogLength + 1),
            };
            var version = Math.Max(0, log.Count - age);
            var address = (ulong)random.Next(1, 0x1000) * 0x10;
            var bytes = (ulong)random.Next(1, 0x20);
            var expected = log.Count - version > MetalGpuWriteRanges.WriteLogLength || log.Skip(version).Any(write =>
                write.Start < address + bytes && address < write.End && write.Reach?.Overlaps(address, address + bytes) != false);
            Assert.Equal(expected, ranges.LoggedWriteSince((ulong)version, address, bytes));
            Assert.Equal(expected, ranges.TryLoggedWriteSinceSnapshot((ulong)version, address, bytes));
        }
    }

    // The unbounded serial is read for every query, not remembered with the granules.
    [Fact]
    public void ACleanGranuleStillWaitsForAnUnboundedWrite()
    {
        var ranges = new MetalGpuWriteRanges();
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));
        ranges.NoteUnbounded(5);
        Assert.Equal(5UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 0));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 5));
        Assert.Equal(0UL, ranges.PendingSerial(0x10_0000, 0x10, completed: 5));
    }

    // Folding merges the oldest records over the gaps between them: granules answered clean
    // before a fold may lie in such a gap.
    [Fact]
    public void AFoldDropsTheGranulesItsMergedRecordsNowCover()
    {
        var ranges = new MetalGpuWriteRanges(FoldCap);
        var gaps = new List<ulong>();
        for (var index = 0; index < 511; index++)
        {
            var start = 0x100_0000UL + (ulong)index * 0x1_0000;
            ranges.Note(start, 0x100, serial: 3 + (ulong)index / 64);
            gaps.Add(start + 0x8000);
        }

        foreach (var gap in gaps)
        {
            Assert.Equal(0UL, ranges.PendingSerial(gap, 0x10, completed: 0));
        }

        var folds = ranges.Folds;
        for (var index = 0; index < 64 && ranges.Folds == folds; index++)
        {
            ranges.Note(0x900_0000UL + (ulong)index * 0x1_0000, 0x100, serial: 20);
        }

        Assert.True(ranges.Folds > folds);
        foreach (var gap in gaps)
        {
            Assert.Equal(ranges.UnindexedPendingSerial(gap, 0x10, 0), ranges.PendingSerial(gap, 0x10, completed: 0));
        }
    }

    // Narrow, repeating queries over a small address space, so granules are answered, dropped by
    // writes, retired and folded, and every answer is the walk of the records.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void RepeatedNarrowQueriesAlwaysAgreeWithTheWalkOfEveryRecord(int seed)
    {
        var random = new Random(seed);
        var ranges = new MetalGpuWriteRanges();
        ulong serial = 1;
        ulong completed = 0;
        for (var step = 0; step < 6000; step++)
        {
            switch (random.Next(12))
            {
                case 0 when random.Next(8) == 0:
                    completed = Math.Min(serial, completed + (ulong)random.Next(1, 4));
                    break;
                case 1:
                    serial++;
                    break;
                case 2 when random.Next(200) == 0:
                    ranges.NoteUnbounded(serial);
                    break;
                case 3 when random.Next(100) == 0:
                    ranges.Clear(completed);
                    break;
                case 4 or 5 or 6:
                {
                    var origin = random.Next(3) == 0 ? MetalGpuWriteOrigin.EndOfPipeLabel : MetalGpuWriteOrigin.StorageBuffer;
                    var size = origin == MetalGpuWriteOrigin.EndOfPipeLabel ? 8UL : (ulong)random.Next(1, 0x3000);
                    ranges.Note(0x40_0000 + (ulong)random.Next(0, 0x80000), size, serial, origin);
                    break;
                }
            }

            for (var query = 0; query < 8; query++)
            {
                var address = 0x40_0000 + (ulong)random.Next(0, 0x80000);
                var size = (ulong)(random.Next(6) == 0 ? random.Next(1, 0x1800) : random.Next(1, 0x20));
                var hinted = completed > 0 && random.Next(3) == 0 ? completed - 1 : completed;
                var expected = ranges.UnindexedPendingSerial(address, size, hinted);
                Assert.Equal(expected, ranges.PendingSerial(address, size, hinted));
            }
        }
    }

    // SHARPEMU_WRITE_RANGES_BENCH_OUTPUT=<path>: nanoseconds per PendingSerial for the stream's
    // sequential reads (eight 16-byte reads at the start of each page of command memory) over pages
    // that hold labels and written storage ranges elsewhere on them, so the buckets and label
    // pages cannot rule a read out; every tenth page has a record over its reads. A label is
    // noted now and then. Run once per setting of SHARPEMU_METAL_V2_WRITE_CLEAN_MEMO.
    [Fact]
    public void MeasurePendingSerialWhenRequested()
    {
        var path = Environment.GetEnvironmentVariable("SHARPEMU_WRITE_RANGES_BENCH_OUTPUT");
        if (path is null) return;
        var rounds = new List<object>();
        foreach (var dirtyEvery in new[] { 0, 10 })
        {
            foreach (var labels in new[] { 256, 2048 })
            {
                for (var round = 0; round < 14; round++)
                {
                    var random = new Random(round);
                    var ranges = new MetalGpuWriteRanges();
                    const ulong area = 0x10_0000_0000;
                    for (var index = 0; index < 300; index++)
                    {
                        ranges.Note(area + ((ulong)random.Next(0, 0x4000) << 12) + 0x400, (ulong)random.Next(0x100, 0x800), serial: 5);
                    }

                    for (var index = 0; index < labels; index++)
                    {
                        ranges.Note(area + ((ulong)random.Next(0, 0x4000) << 12) + 0x100 + (ulong)random.Next(0, 0xE00) / 8 * 8, 8, serial: 5, MetalGpuWriteOrigin.EndOfPipeLabel);
                    }

                    for (var page = 0; dirtyEvery != 0 && page < 0x4000; page += dirtyEvery)
                    {
                        ranges.Note(area + ((ulong)page << 12), 0x80, serial: 5);
                    }

                    const int queries = 400_000;
                    var found = 0UL;
                    var started = Stopwatch.GetTimestamp();
                    for (var query = 0; query < queries; query++)
                    {
                        var address = area + ((ulong)(query / 8 % 0x4000) << 12) + (ulong)(query % 8) * 16;
                        found += ranges.PendingSerial(address, 16, completed: 1);
                        if (query % 512 == 0)
                        {
                            ranges.Note(area + ((ulong)random.Next(0, 0x4000) << 12) + 0x100 + (ulong)random.Next(0, 0xE00) / 8 * 8, 8, serial: 5, MetalGpuWriteOrigin.EndOfPipeLabel);
                        }
                    }

                    var elapsed = Stopwatch.GetTimestamp() - started;
                    if (round < 8) continue;
                    rounds.Add(new { dirtyEvery, labels, round, nsPerQuery = elapsed * 1e9 / Stopwatch.Frequency / queries, nonzero = found });
                }
            }
        }

        File.WriteAllText(path, JsonSerializer.Serialize(new {
            architecture = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(),
            cleanMemo = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WRITE_CLEAN_MEMO") != "0", rounds },
            new JsonSerializerOptions { WriteIndented = true }));
    }
    // The line mask a resolution answers the words of an owned line from (MetalRenderHost.ConcurrentLineMasks): for every
    // whole-word range of a line, a set bit exactly where TryPendingSerialSnapshot finds a pending write, over records
    // and labels at byte offsets that do not fall on word boundaries, completed and pending serials, and an unbounded write.
    [Fact]
    public void ALineMaskAnswersEveryWholeWordRangeAsThePendingSnapshotDoes()
    {
        var random = new Random(7);
        for (var trial = 0; trial < 40; trial++)
        {
            var ranges = new MetalGpuWriteRanges();
            const ulong Base = 0x40_0000;
            for (var write = 0; write < 1 + trial % 6; write++)
            {
                var start = Base + (ulong)random.Next(0, 0x400);
                var size = (ulong)random.Next(1, trial % 3 == 0 ? 8 : 0x180);
                var origin = random.Next(4) == 0 ? MetalGpuWriteOrigin.EndOfPipeLabel : MetalGpuWriteOrigin.StorageBuffer;
                ranges.Note(start, size, serial: (ulong)random.Next(1, 6), origin);
            }

            if (trial == 39)
            {
                ranges.NoteUnbounded(serial: 9);
            }

            var completed = (ulong)random.Next(0, 4);
            for (var line = Base; line < Base + 0x600; line += 256)
            {
                Assert.True(ranges.TryPendingWordMask(line, completed, out var mask, out var stamp));
                Assert.Equal(ranges.MutationStamp, stamp);
                for (var first = 0; first < 64; first++)
                for (var words = 1; first + words <= 64; words += 1 + words / 4)
                {
                    var address = line + (ulong)first * 4;
                    var size = (ulong)words * 4;
                    Assert.True(ranges.TryPendingSerialSnapshot(address, size, completed, out var pending));
                    var bits = (words == 64 ? ulong.MaxValue : (1UL << words) - 1) << first;
                    Assert.True((pending != 0) == ((mask & bits) != 0), $"trial {trial} line 0x{line:X} words {first}+{words}");
                }
            }
        }
    }

    // A resolution on another thread reads Version and WriteLogVersion when it begins and trusts the records as of
    // them. Both must move only once the mutation's records are in place: a resolution that begins inside a Note
    // then sees the old values and its take sees them move. Bumped first, it read the new range as clean while holding
    // the new version, and nothing moved at its take.
    [Fact]
    public void VersionAndWriteLogMoveOnlyAfterTheRecordsChange()
    {
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x1000, 0x100, 5);
        foreach (var mutate in new Action[]
                 {
                     () => ranges.Note(0x9000, 0x100, 6),
                     () => ranges.Note(0x1000, 0x80, 5, MetalGpuWriteOrigin.EndOfPipeLabel),
                     () => ranges.NoteUnbounded(7),
                     () => ranges.Clear(4),
                 })
        {
            var version = ranges.Version;
            var log = ranges.WriteLogVersion;
            (ulong Version, ulong Log)? seen = null;
            ranges.MutationProbeForTest = () => seen = (ranges.Version, ranges.WriteLogVersion);
            mutate();
            ranges.MutationProbeForTest = null;
            Assert.NotNull(seen);
            Assert.Equal((version, log), (seen.Value.Version, seen.Value.Log));
            Assert.True(ranges.Version > version);
        }
    }

    // A reader off the worker skips the records it cannot meet beside a write too wide for the buckets as well, and still
    // finds every one it can meet: its answers are those of a walk over all records, whatever was recorded and retired.
    [Fact]
    public void ASnapshotBesideAWideWriteWalksOnlyWhereARecordCanReach()
    {
        const ulong mib = 1UL << 20;
        var ranges = new MetalGpuWriteRanges();
        ranges.Note(0x10_0000_0000, 128 * mib, 1, MetalGpuWriteOrigin.StorageBuffer);
        ranges.Note(0x20_0000_0000, 0x1000, 2, MetalGpuWriteOrigin.StorageBuffer);
        Assert.False(ranges.SnapshotMayCover(0x30_0000_0000, 0x30_0000_0100));
        Assert.True(ranges.SnapshotMayCover(0x10_0000_0000 + (64 * mib), 0x10_0000_0100 + (64 * mib)));
        Assert.True(ranges.SnapshotMayCover(0x20_0000_0000, 0x20_0000_0100));
        ranges.Retire(1);
        Assert.False(ranges.SnapshotMayCover(0x10_0000_0000 + (64 * mib), 0x10_0000_0100 + (64 * mib)));

        var random = new Random(7);
        ranges = new MetalGpuWriteRanges();
        var completed = 0UL;
        for (var serial = 1UL; serial < 600; serial++)
        {
            // At times more wide writes than have a place of their own.
            var size = random.Next(3) == 0 ? (ulong)random.Next(64, 200) * mib : (ulong)random.Next(1, 64) * 4096;
            ranges.Note(0x10_0000_0000 + ((ulong)random.Next(1 << 12) * 4 * mib), size, serial, MetalGpuWriteOrigin.StorageBuffer);
            if (random.Next(40) == 0)
            {
                completed = serial - (ulong)random.Next((int)Math.Min(serial, 90));
                ranges.Retire(completed);
            }

            for (var query = 0; query < 8; query++)
            {
                var address = 0x10_0000_0000 + ((ulong)random.Next(1 << 22) * 4096);
                Assert.True(ranges.TryPendingSerialSnapshot(address, 256, completed, out var pending));
                Assert.Equal(ranges.UnindexedPendingSerial(address, 256, completed), pending);
                Assert.True(ranges.TryPendingSerialSnapshot(address, 256, completed, out var one, any: true));
                Assert.Equal(pending != 0, one != 0);
                Assert.True(one == 0 || (one > completed && one <= pending));
            }
        }

        // Asked for any, one of two overlapping writes answers; asked for the newest, the newest serial does.
        ranges = new MetalGpuWriteRanges();
        ranges.Note(0x10_0000_0000, 0x1000, 9, MetalGpuWriteOrigin.StorageBuffer);
        ranges.Note(0x10_0000_0800, 0x1000, 8, MetalGpuWriteOrigin.StorageBuffer);
        Assert.True(ranges.TryPendingSerialSnapshot(0x10_0000_0800, 16, 0, out var newest));
        Assert.True(ranges.TryPendingSerialSnapshot(0x10_0000_0800, 16, 0, out var first, any: true));
        Assert.Equal(9UL, newest);
        Assert.NotEqual(0UL, first);
    }
}
