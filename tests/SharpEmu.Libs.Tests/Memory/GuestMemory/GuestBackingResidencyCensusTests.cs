// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Kernel;
using Xunit;
using static SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport;

namespace SharpEmu.Libs.Tests.Memory.GuestMemory;

/// <summary>
/// The guest backing residency census (SHARPEMU_GUEST_RESIDENCY_CENSUS): pages sorted by the
/// allocator region and mapping they belong to, resident pages sampled for zeros, compressed
/// and absent pages never read.
/// </summary>
[Collection(GuestMemoryStateCollection.Name)]
public sealed unsafe class GuestBackingResidencyCensusTests : IDisposable
{
    private const ulong Chunk = 0x10000;
    private readonly bool _chunked = HostBackendUnderTest.SetChunkedBacking(true);

    public void Dispose() => HostBackendUnderTest.SetChunkedBacking(null);

    [Fact]
    public void PagesAreSortedByRegionAndMappingAndOnlyResidentOnesAreRead()
    {
        const ulong Page = 0x1000;
        // 16 pages: 0-7 direct type 3, 8-11 free, 12-15 nothing named; pages 0-3 mapped.
        byte[] dispositions =
        [
            1, 1, 1, 2, 0, 1, 1, 0,
            1, 2, 0, 0,
            1, 1, 0, 2,
        ];
        var regions = new List<GuestBackingRegion>
        {
            new(0, 8 * Page, "direct-t3"),
            new(8 * Page, 4 * Page, "direct-free"),
        };
        var read = new List<ulong>();
        var buckets = GuestBackingResidencyCensus.Tally(
            16 * Page, Page, 4 * Page, regions,
            (offset, size, pages) =>
            {
                dispositions.AsSpan((int)(offset / Page), pages.Length).CopyTo(pages);
                return true;
            },
            offset => offset < 4 * Page,
            (offset, _) =>
            {
                read.Add(offset);
                return offset != 0;
            },
            zeroStride: 1,
            sliceBytes: 3 * Page);

        Assert.Equal(["direct-free/unmapped", "direct-t3/mapped", "direct-t3/unmapped", "other/unmapped"], buckets.Keys);
        var mapped = buckets["direct-t3/mapped"];
        Assert.Equal((4 * Page, 3 * Page, Page, 0UL), (mapped.Bytes, mapped.Resident, mapped.Compressed, mapped.Absent));
        // Pages 1 and 2 are zero, page 0 is not: two of three resident pages.
        Assert.Equal(2 * Page, mapped.ResidentZeroEstimate);
        var unmapped = buckets["direct-t3/unmapped"];
        Assert.Equal((4 * Page, 2 * Page, 0UL, 2 * Page), (unmapped.Bytes, unmapped.Resident, unmapped.Compressed, unmapped.Absent));
        Assert.Equal((Page, Page, 2 * Page), (buckets["direct-free/unmapped"].Resident, buckets["direct-free/unmapped"].Compressed, buckets["direct-free/unmapped"].Absent));
        Assert.Equal(4 * Page, buckets["other/unmapped"].Bytes);
        // Only resident pages were read.
        var resident = Enumerable.Range(0, dispositions.Length).Where(index => dispositions[index] == 1).Select(index => (ulong)index * Page);
        Assert.Equal(resident, read);
    }

    [Fact]
    public void AZeroStrideSamplesEveryNthResidentPageOfABucket()
    {
        const ulong Page = 0x1000;
        var reads = 0;
        var buckets = GuestBackingResidencyCensus.Tally(
            8 * Page, Page, 0, [new(0, 8 * Page, "flex-used")],
            (_, _, pages) =>
            {
                pages.Fill(GuestBackingResidencyCensus.Resident);
                return true;
            },
            _ => throw new InvalidOperationException("an unchunked backing has no mapping to ask about"),
            (_, _) =>
            {
                reads++;
                return true;
            },
            zeroStride: 4);

        Assert.Equal(2, reads);
        Assert.Equal(8 * Page, buckets["flex-used/unmapped"].ResidentZeroEstimate);
    }

    [Fact]
    public void TheAliasSaysWhichPagesWereTouchedWithoutTouchingAny()
    {
        if (!_chunked || !OperatingSystem.IsMacOS()) return;
        var host = HostViewMemory.Create();
        using var store = new SharedBackingViews(host, 8 * Chunk);
        var page = (ulong)Environment.SystemPageSize;
        *(byte*)(store.AliasBase + 2 * Chunk) = 7;
        *(byte*)(store.AliasBase + 3 * Chunk) = 0;
        var pages = new byte[8 * Chunk / page];
        Assert.True(store.TryQueryAliasResidency(0, 8 * Chunk, pages));
        Assert.Equal(GuestBackingResidencyCensus.Resident, pages[2 * Chunk / page]);
        Assert.Equal(GuestBackingResidencyCensus.Resident, pages[3 * Chunk / page]);
        Assert.Equal(GuestBackingResidencyCensus.Absent, pages[5 * Chunk / page]);
        Assert.False(store.TryIsAliasZero(2 * Chunk, page));
        Assert.True(store.TryIsAliasZero(3 * Chunk, page));
        // The query itself faulted nothing in.
        Assert.True(store.TryQueryAliasResidency(0, 8 * Chunk, pages));
        Assert.Equal(GuestBackingResidencyCensus.Absent, pages[5 * Chunk / page]);

        // A view over chunks 0-3 makes their pages "mapped".
        var holeBytes = AlignUp(4 * Chunk, host.Granularity);
        var view = ReserveFreeHole(host, holeBytes);
        Assert.True(store.TryMapReservedRange(view, 4 * Chunk, 0, HostPageProtection.ReadWrite, out _));
        try
        {
            Assert.True(store.ChunkViewCount(1) > 0);
            Assert.Equal(0, store.ChunkViewCount(5));
        }
        finally
        {
            Assert.True(store.Unmap(view, 4 * Chunk, out _));
        }
    }

    [Fact]
    public void TheKernelNamesDirectMemoryByTypeAndFlexibleMemoryByUse()
    {
        const ulong Page = 0x4000;
        var direct = new DirectMemoryAllocationMap(16 * Page);
        Assert.True(direct.TryAllocate(0, 16 * Page, 2 * Page, Page, 3, out var first));
        Assert.True(direct.TryAllocate(0, 16 * Page, 4 * Page, 4 * Page, 1, out var second));
        var flexible = new FlexibleBackingPool(32 * Page, 8 * Page);

        var regions = KernelMemoryCompatExports.BackingRegionsOf(direct, flexible);

        Assert.Equal(
        [
            new GuestBackingRegion(first, 2 * Page, "direct-t3"),
            new GuestBackingRegion(2 * Page, 2 * Page, "direct-free"),
            new GuestBackingRegion(second, 4 * Page, "direct-t1"),
            new GuestBackingRegion(8 * Page, 8 * Page, "direct-free"),
            new GuestBackingRegion(32 * Page, 8 * Page, "flex-free"),
        ], regions);
    }
}
