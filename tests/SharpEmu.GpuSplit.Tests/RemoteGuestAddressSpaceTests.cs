// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

[Collection(SplitCollection.Name)]
public sealed class SplitSharedStateTests
{
    [MacOSFact]
    public void TheSummaryAnswersForEveryPageARangeTouches()
    {
        using var channel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"), SplitSharedState.Layout);
        var state = new SplitSharedState(channel);
        const ulong Page = 1UL << SplitSharedState.PageShift;
        Assert.Equal(TrackerLayout.PageBytes, Page);
        Assert.False(state.MayInterest(0, TrackerLayout.SpaceBytes));

        state.SetPage(0x40_0000 + 3 * Page + 0x123);
        Assert.True(state.MayInterest(0x40_0000 + 3 * Page, 8));
        Assert.True(state.MayInterest(0x40_0000 + 4 * Page - 1, 1));
        Assert.False(state.MayInterest(0x40_0000 + 4 * Page, Page));
        Assert.False(state.MayInterest(0x40_0000, 3 * Page));
        // Across words: 64 pages each.
        Assert.True(state.MayInterest(0x10_0000, 0x40_0000));
        Assert.True(state.MayInterest(0, TrackerLayout.SpaceBytes));
        Assert.False(state.MayInterest(TrackerLayout.SpaceBytes, 8));
        Assert.False(state.MayInterest(0x40_0000 + 3 * Page, 0));

        state.SetPage(TrackerLayout.SpaceBytes - 1);
        Assert.True(state.MayInterest(TrackerLayout.SpaceBytes - Page, ulong.MaxValue / 2));

        state.ClearPage(0x40_0000 + 3 * Page);
        Assert.False(state.MayInterest(0x40_0000, 0x40_0000));
    }

    // The guest's copy stubs read the summary by themselves: 64 pages a word, the lowest page in the lowest bit.
    [MacOSFact]
    public unsafe void TheInterestMapHasTheLayoutTheCopyStubsRead()
    {
        using var channel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"), SplitSharedState.Layout);
        var state = new SplitSharedState(channel);
        var map = (ulong*)state.InterestMap;
        foreach (var address in new[] { 0UL, 0x12_3456_7000UL, TrackerLayout.SpaceBytes - 1 })
        {
            var page = address >> 12;
            state.SetPage(address);
            Assert.Equal(1UL << (int)(page & 63), map[page >> 6]);
            state.ClearPage(address);
            Assert.Equal(0UL, map[page >> 6]);
        }
    }

    [MacOSFact]
    public void AWriteToAnUnwatchedPageNextToAWatchedOneIsNotOfInterest()
    {
        using var channel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"), SplitSharedState.Layout);
        var state = new SplitSharedState(channel);
        const ulong Group = 0x10_0000;
        // One watched page in the middle of a 64 KiB group (the old summary's granularity).
        state.SetPage(Group + 5 * 0x1000);

        Assert.True(state.MayInterest(Group + 5 * 0x1000, 1));
        Assert.True(state.MayInterest(Group + 5 * 0x1000 + 0xFFF, 1));
        // The same 64 KiB group, every other page.
        for (ulong page = 0; page < 16; page++)
        {
            Assert.Equal(page == 5, state.MayInterest(Group + page * 0x1000, 8));
            Assert.Equal(page == 5, state.MayInterest(Group + page * 0x1000 + 0xFF8, 8));
        }

        // A write that straddles into the watched page is of interest, one that stops short is not.
        Assert.True(state.MayInterest(Group + 5 * 0x1000 - 4, 8));
        Assert.False(state.MayInterest(Group + 5 * 0x1000 - 8, 8));
        Assert.False(state.MayInterest(Group + 6 * 0x1000, 0x1000));
        Assert.False(state.MayInterest(Group, 5 * 0x1000));

        state.ClearPage(Group + 5 * 0x1000);
        Assert.False(state.MayInterest(Group, 16 * 0x1000));
    }

    [MacOSFact]
    public void EveryPageIsPendingUntilTheGpuSideKeepsTheSummary()
    {
        using var channel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"), SplitSharedState.Layout);
        var state = new SplitSharedState(channel);
        Assert.True(state.MayPendWriteback(0x10_0000, 8));

        var pending = new PendingWritebackPages(state);
        Assert.True(state.MayPendWriteback(0x10_0000, 8));
        pending.Activate();
        Assert.True(state.PendingLive);
        Assert.False(state.MayPendWriteback(0x10_0000, 8));
        Assert.False(state.MayPendWriteback(0, TrackerLayout.SpaceBytes));
    }

    [MacOSFact]
    public void APendingPageIsMarkedAtOnceAndUnmarkedOnlyWhenPublishedUnclaimed()
    {
        using var channel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"), SplitSharedState.Layout);
        var state = new SplitSharedState(channel);
        var pending = new PendingWritebackPages(state);
        pending.Activate();
        const ulong Image = 0x4_0000_0000 + 0x3F000; // straddles a summary word: pages 63 and 64 of the block
        const ulong Page = 0x1000;

        // An image of two pages and a writeback over its second page and the next.
        pending.Add(Image + 0x10, 2 * Page - 0x20);
        Assert.True(state.MayPendWriteback(Image, 1));
        Assert.True(state.MayPendWriteback(Image + Page + 0xFF8, 8));
        Assert.False(state.MayPendWriteback(Image - 8, 8));
        Assert.False(state.MayPendWriteback(Image + 2 * Page, 8));
        pending.Add(Image + Page, 2 * Page);
        Assert.Equal(2, pending.ClaimsAt(Image + Page));

        // The image's claim ends: nothing changes until published, and then only its own page goes.
        pending.Remove(Image + 0x10, 2 * Page - 0x20);
        Assert.True(state.MayPendWriteback(Image, 8));
        pending.Publish();
        Assert.False(state.MayPendWriteback(Image, Page));
        Assert.True(state.MayPendWriteback(Image + Page, 8));
        Assert.True(state.MayPendWriteback(Image + 2 * Page, 8));

        // Claimed again before the publish: the page stays marked.
        pending.Remove(Image + Page, 2 * Page);
        pending.Add(Image + 2 * Page, 8);
        pending.Publish();
        Assert.False(state.MayPendWriteback(Image, 2 * Page));
        Assert.True(state.MayPendWriteback(Image + 2 * Page, 1));
        pending.Remove(Image + 2 * Page, 8);
        pending.Publish();
        Assert.False(state.MayPendWriteback(Image - Page, 8 * Page));

        // A release of what was never claimed changes nothing.
        pending.Remove(Image, Page);
        pending.Publish();
        Assert.Equal(0, pending.ClaimsAt(Image));
    }

    [MacOSFact]
    public void AProcessWithoutTheBlockIsRefused()
    {
        using var channel = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("sesplit"));
        Assert.Throws<InvalidDataException>(() => new SplitSharedState(channel));
    }
}

/// <summary>The GPU process's guest address space over a real shareable backing, mirror and replica.</summary>
[Collection(SplitCollection.Name)]
public sealed unsafe class RemoteGuestAddressSpaceTests : IDisposable
{
    private const GuestPageProtection ReadWrite = GuestPageProtection.Read | GuestPageProtection.Write;
    private const ulong Marker = 0x5350_4C49_5447_5055;

    private readonly SharedGuestMemory _guest = new();
    private readonly HostBackingObject _mirror;
    private readonly HostSharedRegion _table;
    private readonly GuestReplica _replica;
    private readonly RecordingProtections _protections = new();
    private readonly RecordingSummary _summary = new();
    private readonly RemoteGuestAddressSpace _space;

    public RemoteGuestAddressSpaceTests()
    {
        (_mirror, _table, _replica) = _guest.MapLikeTheGpuProcess();
        _space = new RemoteGuestAddressSpace(
            _mirror, new GuestMirrorTranslator(_table, _mirror), _replica, _guest.Export.ChunkBytes, _guest.Export.ObjectBytes,
            _protections, _summary);
    }

    public void Dispose()
    {
        _replica.Dispose();
        _table.Dispose();
        _mirror.Dispose();
        _guest.Dispose();
    }

    [MacOSFact]
    public void BytesCrossBothWaysThroughTheMirror()
    {
        *_guest.Pointer(SharedGuestMemory.Chunk - 8) = Marker;
        *_guest.Pointer(SharedGuestMemory.Chunk) = ~Marker;
        Span<byte> read = stackalloc byte[16];
        Assert.True(_space.TryRead(_guest.Address + SharedGuestMemory.Chunk - 8, read));
        Assert.Equal(Marker, BitConverter.ToUInt64(read));
        Assert.Equal(~Marker, BitConverter.ToUInt64(read[8..]));
        Assert.True(_space.TryCompare(_guest.Address + SharedGuestMemory.Chunk - 8, read, out var equal));
        Assert.True(equal);

        Assert.True(_space.TryWrite(_guest.Address + 3 * SharedGuestMemory.Chunk, BitConverter.GetBytes(Marker ^ 0x55)));
        Assert.Equal(Marker ^ 0x55, *_guest.Pointer(3 * SharedGuestMemory.Chunk));
        Assert.True(_space.CanRead(_guest.Address, SharedGuestMemory.ViewBytes));
        Assert.True(_space.IsBackedRange(_guest.Address, SharedGuestMemory.ViewBytes));
        Assert.True(_space.IsBackedView(_guest.Address));
    }

    [MacOSFact]
    public void MemoryTheBackingDoesNotHoldFailsAndIsCounted()
    {
        Span<byte> read = stackalloc byte[8];
        Assert.False(_space.TryRead(_guest.Address + SharedGuestMemory.ViewBytes, read));
        Assert.False(_space.TryRead(_guest.Address + SharedGuestMemory.ViewBytes - 4, read));
        Assert.False(_space.TryWrite(0x1000, read));
        Assert.False(_space.CanRead(_guest.Address, SharedGuestMemory.ViewBytes + 1));
        Assert.Equal(3, _space.PrivateMemoryMisses);
        Assert.Contains("not in the shared backing", _space.DescribeReadRange(0x1000, 8));
    }

    // A failed read's report names who asked (GuestReadContext): the reader kind, the shader and the packet walked; the
    // first report carries a managed stack.
    [MacOSFact]
    public void AFailedReadNamesItsReaderAndTheWorkItServes()
    {
        GuestReadContext.Reset();
        var lines = new List<string>();
        _space.ReportLine = lines.Add;
        GuestReadContext.SetPacket(2, 77, 0x5_0270_6748);
        using (GuestReadContext.EnterReader("resource-word"))
        using (GuestReadContext.EnterShader(0xABCD, "Pixel"))
        {
            Span<byte> read = stackalloc byte[4];
            Assert.False(_space.TryRead(_guest.Address + SharedGuestMemory.ViewBytes, read));
        }

        GuestReadContext.Reset();
        Assert.Equal(2, lines.Count);
        Assert.Contains("[GPU-SPLIT][WARN] GPU read of guest", lines[0]);
        Assert.Contains("reader=resource-word shader=0x000000000000ABCD stage=Pixel queue=2 submit=77 packet=0x0000000502706748", lines[0]);
        Assert.StartsWith("[GPU-SPLIT][MISS-STACK] ", lines[1]);

        // A resolver thread names its prefetch job instead of a packet; a reader nobody named says so.
        lines.Clear();
        GuestReadContext.SetJob(41);
        Span<byte> again = stackalloc byte[4];
        Assert.False(_space.TryRead(_guest.Address + SharedGuestMemory.ViewBytes, again));
        GuestReadContext.Reset();
        Assert.Single(lines);
        Assert.EndsWith("reader=unnamed prefetch_job=41", lines[0]);

        // A walker registered once per walk is asked for its packet only when a read fails, and a read made while a
        // shader's resources are materialized needs no reader name of its own.
        lines.Clear();
        var walker = new WalkedPacket { Packet = 0x5_0270_0000 };
        GuestReadContext.SetPacketSource(walker);
        walker.Packet = 0x5_0270_6748;
        using (GuestReadContext.EnterShader(0xABCD, "Vertex"))
        {
            Span<byte> third = stackalloc byte[4];
            Assert.False(_space.TryRead(_guest.Address + SharedGuestMemory.ViewBytes, third));
        }

        GuestReadContext.Reset();
        Assert.Single(lines);
        Assert.EndsWith("reader=resource-read shader=0x000000000000ABCD stage=Vertex queue=3 submit=78 packet=0x0000000502706748", lines[0]);
    }

    private sealed class WalkedPacket : IGuestReadPacketSource
    {
        public ulong Packet;

        public void CurrentPacket(out int queue, out ulong submission, out ulong packet)
        {
            queue = 3;
            submission = 78;
            packet = Packet;
        }
    }

    // A word line fill that misses and the word read after it are one report, so the cap counts requests; past the cap
    // misses are counted and summarised.
    [MacOSFact]
    public void ALineFillAndItsWordReadAreOneReportAndTheCapCountsReports()
    {
        GuestReadContext.Reset();
        var lines = new List<string>();
        _space.ReportLine = lines.Add;
        var line = _guest.Address + SharedGuestMemory.ViewBytes;
        Span<byte> bytes = stackalloc byte[0x100];
        for (var pair = 0; pair < 70; pair++)
        {
            using (GuestReadContext.EnterLineFill())
            {
                Assert.False(_space.TryReadBacking(line, bytes));
            }

            Assert.False(_space.TryReadBacking(line + 0x18, bytes[..4]));
        }

        GuestReadContext.Reset();
        var warnings = lines.Where(text => text.StartsWith("[GPU-SPLIT][WARN]", StringComparison.Ordinal)).ToList();
        Assert.Equal(16, warnings.Count);
        Assert.All(warnings, text =>
        {
            Assert.Contains($"GPU read of guest 0x{line + 0x18:X16}+0x4 failed", text);
            Assert.Contains($"(its word line 0x{line:X16}+0x100 failed first)", text);
        });
        Assert.Contains("(report 16 of 16;", warnings[^1]);
        Assert.Equal(70, _space.PrivateMemoryMisses);
        Assert.Equal(70, _space.LineFillMisses);
        Assert.Equal(54, _space.SuppressedMissReports);
        var summary = Assert.Single(lines, text => text.Contains("GPU accesses outside the shared backing", StringComparison.Ordinal));
        Assert.Contains("misses=64 reported=16 suppressed=48 null_base=0 line_fills=64 released=0.", summary);

        // A line fill whose word then reads is no report at all.
        lines.Clear();
        using (GuestReadContext.EnterLineFill())
        {
            Assert.False(_space.TryReadBacking(_guest.Address + SharedGuestMemory.ViewBytes - 0x80, bytes));
        }

        Assert.True(_space.TryReadBacking(_guest.Address + SharedGuestMemory.ViewBytes - 0x80, bytes[..4]));
        GuestReadContext.Reset();
        Assert.Empty(lines);
    }

    // A read through a null resource base reads as zero by design (the materializer evaluates reads the shader skips
    // when a pointer is null): its miss is counted and named once, never warned; a miss through a real base still warns.
    // The reader looks again at pages the guest released under it: that is counted, and uses up none of the reports.
    [MacOSFact]
    public void AMissOfAReleasedPageIsCountedNotWarned()
    {
        GuestReadContext.Reset();
        var lines = new List<string>();
        _space.ReportLine = lines.Add;
        Span<byte> bytes = stackalloc byte[4];
        for (var read = 0; read < 40; read++)
        {
            using var released = GuestReadContext.EnterReleased();
            Assert.False(_space.TryReadBacking(_guest.Address + SharedGuestMemory.ViewBytes, bytes));
        }

        Assert.Empty(lines);
        Assert.Equal((40L, 40L), (_space.ReleasedMisses, _space.PrivateMemoryMisses));
        Assert.False(_space.TryReadBacking(_guest.Address + SharedGuestMemory.ViewBytes, bytes));
        Assert.StartsWith("[GPU-SPLIT][WARN]", lines[0]);
    }

    [MacOSFact]
    public void ANullBaseMissIsCountedAndNamedOnceNotWarned()
    {
        GuestReadContext.Reset();
        var lines = new List<string>();
        _space.ReportLine = lines.Add;
        Span<byte> bytes = stackalloc byte[0x100];
        using (GuestReadContext.EnterReader("read-proof-unreadable"))
        {
            foreach (var offset in new ulong[] { 0x18, 0x30, 0x34, 0x58, 0x5C, 0x18 })
            {
                using var nullBase = GuestReadContext.EnterNullBase();
                using (GuestReadContext.EnterLineFill())
                {
                    Assert.False(_space.TryReadBacking(0, bytes));
                }

                Assert.False(_space.TryReadBacking(offset, bytes[..4]));
            }
        }

        var named = Assert.Single(lines);
        Assert.StartsWith("[GPU-SPLIT][INFO] GPU read of guest 0x0000000000000018+0x4 through a null resource base found no memory " +
            "(its word line 0x0000000000000000+0x100 failed first); it reads as zero by design", named);
        Assert.Contains("reader=read-proof-unreadable", named);
        Assert.Equal(6, _space.NullBaseMisses);

        Span<byte> word = stackalloc byte[4];
        Assert.False(_space.TryRead(_guest.Address + SharedGuestMemory.ViewBytes, word));
        GuestReadContext.Reset();
        Assert.Equal(3, lines.Count);
        Assert.StartsWith("[GPU-SPLIT][WARN]", lines[1]);
    }

    // A range the guest unmapped after the GPU side read it (a deferred packet's operand) is described with the unmap
    // record and how many view changes ago it came, so a fatal tells "unmapped since" from "never mapped".
    [MacOSFact]
    public void ARangeTheGuestUnmappedIsDescribedWithItsUnmapRecord()
    {
        var second = _guest.Address + SharedGuestMemory.ViewBytes;
        var hole = _guest.Host.ReserveHole(second, SharedGuestMemory.Chunk);
        if (hole != second)
        {
            return;
        }

        try
        {
            Assert.Contains("covering=[none]", _space.DescribeReadRange(second + 0x1000, 4));
            Assert.True(_guest.Views.TryMapReservedRange(second, SharedGuestMemory.Chunk, 40 * SharedGuestMemory.Chunk,
                HostPageProtection.ReadWrite, out _));
            Span<byte> read = stackalloc byte[4];
            Assert.True(_space.TryRead(second + 0x1000, read));
            Assert.True(_guest.Views.Unmap(second, SharedGuestMemory.Chunk, out _));

            Assert.False(_space.TryRead(second + 0x1000, read));
            var described = _space.DescribeReadRange(second + 0x1000, 4);
            Assert.Contains($"not in the shared backing from 0x{second + 0x1000:X16}", described);
            Assert.Contains($"Unmap 0x{second:X16}+0x{SharedGuestMemory.Chunk:X}", described);
            Assert.Contains($"Map 0x{second:X16}+0x{SharedGuestMemory.Chunk:X} offset=0x{40 * SharedGuestMemory.Chunk:X}", described);
            Assert.True(described.IndexOf("Unmap", StringComparison.Ordinal) < described.IndexOf("; ", StringComparison.Ordinal));
        }
        finally
        {
            _ = _guest.Views.Unmap(second, SharedGuestMemory.Chunk, out _);
            _ = _guest.Host.FreeHole(second, SharedGuestMemory.Chunk);
        }
    }

    // The journal the Metal device-address table resolves its changed pages by: the guest process's view log. Without it
    // every map or unmap of the guest resolved the whole table again.
    [MacOSFact]
    public void TheGuestsMapsAndUnmapsAreTheSpacesMappingChanges()
    {
        IGuestBackedSpace space = _space;
        var changes = new List<(ulong Address, ulong Size)>();
        Assert.False(space.TryCollectMappingChanges(long.MinValue, changes, out var version));
        Assert.True(space.TryCollectMappingChanges(version, changes, out _));
        Assert.Empty(changes);

        Assert.True(_guest.Views.Unmap(_guest.Address + SharedGuestMemory.Chunk, SharedGuestMemory.Chunk, out _));
        Assert.True(space.TryCollectMappingChanges(version, changes, out var unmapped));
        Assert.True(unmapped > version);
        Assert.NotEmpty(changes);
        Assert.Contains(changes, change => change.Address <= _guest.Address + SharedGuestMemory.Chunk &&
            change.Address + change.Size >= _guest.Address + 2 * SharedGuestMemory.Chunk);
        Assert.False(_space.TryResolveBackingAlias(_guest.Address + SharedGuestMemory.Chunk, 4, out _));
        Assert.True(space.TryCollectMappingChanges(unmapped, changes, out _));
        Assert.Empty(changes);
    }

    // The guest process unmaps some ranges only after this side forgot them: an answer about the range kept from before the
    // unmap must not stand after it, although no span changed.
    [MacOSFact]
    public void AnUnmapAfterTheSpansWereForgottenMovesTheMappedVersion()
    {
        using var memory = new GuestGpuMemory(_space);
        var forgotten = _guest.Address + SharedGuestMemory.Chunk;
        memory.Register(_guest.Address, 2 * SharedGuestMemory.Chunk, GuestPageProtection.Read | GuestPageProtection.Write);
        memory.Unregister(forgotten, SharedGuestMemory.Chunk);

        var version = memory.MappedVersion;
        Assert.True(_space.CanRead(forgotten, SharedGuestMemory.Chunk));
        Assert.Equal(version, memory.MappedVersion);

        var spans = memory.SpanVersion;
        Assert.True(_guest.Views.Unmap(forgotten, SharedGuestMemory.Chunk, out _));
        Assert.False(_space.CanRead(forgotten, SharedGuestMemory.Chunk));
        Assert.Equal(spans, memory.SpanVersion);
        Assert.NotEqual(version, memory.MappedVersion);
    }

    [MacOSFact]
    public void AliasesAreMirrorAddressesAndHostViewsReplicaAddresses()
    {
        Assert.True(_space.TryResolveBackingAlias(_guest.Address + 0x40, 0x100, out var alias));
        Assert.Equal(_mirror.AliasBase + SharedGuestMemory.ViewOffset + 0x40, alias);
        Assert.Equal((_mirror.AliasBase, _space.BackingAliasRange.Size), _space.BackingAliasRange);
        Assert.False(_space.TryResolveBackingAlias(_guest.Address + SharedGuestMemory.ViewBytes - 8, 16, out _));

        *_guest.Pointer(0x80) = Marker;
        Assert.True(_space.TryResolveBackedHostView(_guest.Address, SharedGuestMemory.ViewBytes, out var host));
        Assert.Equal(_replica.HostAddress(_guest.Address), host);
        Assert.Equal(Marker, *(ulong*)(host + 0x80));
    }

    [MacOSFact]
    public void AHostViewSyncsTheReplicaToViewsMappedAfterIt()
    {
        // A second view the replica has not replayed yet: the table already has it.
        var second = _guest.Address + SharedGuestMemory.ViewBytes;
        var hole = _guest.Host.ReserveHole(second, SharedGuestMemory.Chunk);
        if (hole != second)
        {
            return;
        }

        try
        {
            Assert.True(_guest.Views.TryMapReservedRange(second, SharedGuestMemory.Chunk, 40 * SharedGuestMemory.Chunk,
                HostPageProtection.ReadWrite, out _));
            *(ulong*)second = Marker;
            var before = _replica.ReplayedSequence;
            Assert.True(_space.TryResolveBackedHostView(second, SharedGuestMemory.Chunk, out var host));
            Assert.True(_replica.ReplayedSequence > before);
            Assert.Equal(Marker, *(ulong*)host);
        }
        finally
        {
            _ = _guest.Views.Unmap(second, SharedGuestMemory.Chunk, out _);
            _ = _guest.Host.FreeHole(second, SharedGuestMemory.Chunk);
        }
    }

    [MacOSFact]
    public void ProtectionsGoToTheGuestAndOnlyTakingRightsWaits()
    {
        Assert.Equal(TrackerLayout.PageBytes, _space.ProtectionPageSize);
        Assert.True(_space.TryApplyDerivedProtection(_guest.Address, 0x2000, ReadWrite, GuestPageProtection.Read, ordinaryEnrollment: true));
        Assert.True(_space.TryApplyDerivedProtection(_guest.Address, 0x2000, ReadWrite, ReadWrite, ordinaryEnrollment: false));
        Assert.False(_space.TryApplyDerivedProtection(_guest.Address, 0x2000, GuestPageProtection.Read, ReadWrite, ordinaryEnrollment: false));
        Assert.Equal(
            new[]
            {
                (_guest.Address, 0x2000UL, ReadWrite, GuestPageProtection.Read, ProtectRequestFlags.Derived | ProtectRequestFlags.OrdinaryEnrollment),
                (_guest.Address, 0x2000UL, ReadWrite, ReadWrite, ProtectRequestFlags.Derived),
            },
            _protections.Requests);
        Assert.Equal(new ulong[] { 1 }, _protections.Waits);
    }

    [MacOSFact]
    public void WatchesOfTheGpuMemoryManagerKeepTheInterestSummary()
    {
        using var memory = new GuestGpuMemory(_space);
        memory.Register(_guest.Address, SharedGuestMemory.ViewBytes, ReadWrite);
        _protections.Requests.Clear();

        memory.Pages.AddWatch(_guest.Address, 0x1000, blockReads: false);
        memory.Pages.AddWatch(_guest.Address + 0x1000, 0x1000, blockReads: false);
        memory.Pages.AddWatch(_guest.Address + SharedGuestMemory.Chunk, 0x1000, blockReads: false);
        // One bit per watched page, not per 64 KiB group around it.
        Assert.Equal(new[] { _guest.Address, _guest.Address + 0x1000, _guest.Address + SharedGuestMemory.Chunk }, _summary.Set);
        // Each watch takes write access from the guest, and waits for the guest to apply it.
        Assert.Equal(3, _protections.Requests.Count(request => request.Access == GuestPageProtection.Read));
        Assert.Equal(3, _protections.Waits.Count);

        // A second watcher of a page keeps its bit until the last one goes.
        memory.Pages.AddWatch(_guest.Address, 0x1000, blockReads: false);
        memory.Pages.RemoveWatch(_guest.Address, 0x1000, blockReads: false);
        Assert.Empty(_summary.Cleared);
        memory.Pages.RemoveWatch(_guest.Address, 0x1000, blockReads: false);
        memory.Pages.RemoveWatch(_guest.Address + 0x1000, 0x1000, blockReads: false);
        memory.Pages.RemoveWatch(_guest.Address + SharedGuestMemory.Chunk, 0x1000, blockReads: false);
        Assert.Equal(new[] { _guest.Address, _guest.Address + 0x1000, _guest.Address + SharedGuestMemory.Chunk }, _summary.Cleared);
        Assert.Equal(3, _protections.Waits.Count);
    }

    [MacOSFact]
    public void ProtectionsOfOneWatchChangeAreConfirmedOnceAtItsEnd()
    {
        _space.BeginProtectionBatch();
        _space.BeginProtectionBatch();
        Assert.True(_space.TryApplyDerivedProtection(_guest.Address, 0x1000, ReadWrite, GuestPageProtection.Read, ordinaryEnrollment: false));
        Assert.True(_space.TryApplyDerivedProtection(_guest.Address + 0x4000, 0x1000, ReadWrite, GuestPageProtection.Read, ordinaryEnrollment: false));
        // Giving rights back never waits, batched or not.
        Assert.True(_space.TryApplyDerivedProtection(_guest.Address + 0x8000, 0x1000, ReadWrite, ReadWrite, ordinaryEnrollment: false));
        _space.EndProtectionBatch();
        Assert.Empty(_protections.Waits);
        Assert.Equal(3, _protections.Requests.Count);
        _space.EndProtectionBatch();
        // One wait for the last of them: the guest process applies them in order.
        Assert.Equal(new ulong[] { 2 }, _protections.Waits);

        // Nothing stays pending for the next change.
        _space.BeginProtectionBatch();
        _space.EndProtectionBatch();
        Assert.Single(_protections.Waits);

        // Outside a batch every protection waits at once.
        Assert.True(_space.TryApplyDerivedProtection(_guest.Address, 0x1000, ReadWrite, GuestPageProtection.Read, ordinaryEnrollment: false));
        Assert.Equal(new ulong[] { 2, 4 }, _protections.Waits);
    }

    [MacOSFact]
    public void AWatchChangeThatSentNothingStillWaitsForAnotherThreadsProtection()
    {
        using var sent = new ManualResetEventSlim(false);
        using var finish = new ManualResetEventSlim(false);
        var other = new Thread(() =>
        {
            _space.BeginProtectionBatch();
            _ = _space.TryApplyDerivedProtection(_guest.Address, 0x1000, ReadWrite, GuestPageProtection.Read, ordinaryEnrollment: false);
            sent.Set();
            finish.Wait(10_000);
            _space.EndProtectionBatch();
        });
        other.Start();
        Assert.True(sent.Wait(10_000));

        // This thread's watch found the page already watched by the other, so it sent nothing; the
        // other's protection may not be applied yet, and this thread must not return before it is.
        _space.BeginProtectionBatch();
        _space.EndProtectionBatch();
        Assert.Equal(new ulong[] { 1 }, _protections.Waits);

        finish.Set();
        other.Join();
    }

    [MacOSFact]
    public void ASparseWatchMaskWaitsOnceForAllItsRuns()
    {
        using var memory = new GuestGpuMemory(_space);
        memory.Register(_guest.Address, SharedGuestMemory.ViewBytes, ReadWrite);
        _protections.Requests.Clear();
        _protections.Waits.Clear();

        var blockBase = _guest.Address & ~(TrackerLayout.BlockBytes - 1);
        var first = (int)((_guest.Address - blockBase) / TrackerLayout.PageBytes);
        var mask = new PageMask();
        mask.Set(first);
        mask.Set(first + 2);
        mask.Set(first + 4);
        memory.Pages.AddWatchMask(blockBase, mask, blockReads: false);

        // Three runs, three requests, one wait for the last.
        Assert.Equal(3, _protections.Requests.Count(request => request.Access == GuestPageProtection.Read));
        Assert.Equal(new[] { _protections.LastRequested }, _protections.Waits);

        _protections.Waits.Clear();
        memory.Pages.RemoveWatchMask(blockBase, mask, blockReads: false);
        Assert.Empty(_protections.Waits);
    }

    [MacOSFact]
    public void TheGpuSideNeverAllocatesOrMaps()
    {
        Assert.Throws<NotSupportedException>(() => _space.AllocateAt(0x1000, 0x1000));
        Assert.False(_space.TryAllocateGuestMemory(0x1000, 0x1000, out _));
        Assert.False(_space.TryMapBacked(_guest.Address, 0x1000, 0, ReadWrite, out _));
        Assert.False(_space.TryUnmapBacked(_guest.Address, 0x1000));
        Assert.Null(((IGuestBackedSpace)_space).SingleCopy);
    }

    private sealed class RecordingProtections : IProtectionRequests
    {
        private ulong _last;

        public List<(ulong Address, ulong Size, GuestPageProtection Guest, GuestPageProtection Access, ProtectRequestFlags Flags)> Requests { get; } = new();

        public List<ulong> Waits { get; } = new();

        public ulong LastRequested => _last;

        public ulong Request(ulong address, ulong size, GuestPageProtection guestAccess, GuestPageProtection access, ProtectRequestFlags flags)
        {
            Requests.Add((address, size, guestAccess, access, flags));
            return ++_last;
        }

        public bool WaitApplied(ulong sequence)
        {
            Waits.Add(sequence);
            return true;
        }
    }

    private sealed class RecordingSummary : IInterestSummary
    {
        public List<ulong> Set { get; } = new();

        public List<ulong> Cleared { get; } = new();

        public void SetPage(ulong address) => Set.Add(address);

        public void ClearPage(ulong address) => Cleared.Add(address);
    }
}
