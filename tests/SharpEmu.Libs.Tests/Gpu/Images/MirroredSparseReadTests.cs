// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Images;

/// <summary>
/// The partially resident image read of a process without the kernel (ResidentImageBacking.TryReadMirroredPrtBacking, the
/// split's GPU process on macOS) places every mapped page and clears every gap, small reads and the large ones it copies in
/// parallel, as the kernel's own read does (KernelBackedMemoryTests.LargeSparseImageReadPlacesEveryPieceAndClearsTheGaps).
/// </summary>
[Collection("PartiallyResidentRanges")]
public sealed class MirroredSparseReadTests : IDisposable
{
    private const ulong Base = 0x3_0000_0000;
    private const int PageBytes = 0x4000;
    private const int Pages = 512;

    public MirroredSparseReadTests() =>
        _ = PartiallyResidentRanges.Mirror(new PartiallyResidentRanges.Range(1, Base, Pages * PageBytes, LazilyBacked: false));

    public void Dispose() => PartiallyResidentRanges.ResetMirror();

    [Theory]
    [InlineData(0, Pages * PageBytes)]
    [InlineData(0, 64 * PageBytes)]
    [InlineData(5, 0x4000)]
    [InlineData(PageBytes - 16, 32)]
    [InlineData((37 * PageBytes) + 0x123, (300 * PageBytes) + 0x777)]
    public void PlacesEveryMappedPageAndClearsTheGaps(int offset, int length)
    {
        var random = new System.Random(0x51A7);
        // Runs of mapped and unmapped pages of every length up to 40, so that some are longer than one piece.
        var backing = new PagedBacking();
        for (var page = 0; page < Pages;)
        {
            var mapped = random.Next(2) == 0;
            for (var left = random.Next(1, 40); left > 0 && page < Pages; left--)
            {
                backing.Mapped[page++] = mapped;
            }
        }

        var expected = new byte[length];
        for (var index = 0; index < length; index++)
        {
            expected[index] = backing.Mapped[(offset + index) / PageBytes] ? backing.Bytes[offset + index] : (byte)0;
        }

        var actual = new byte[length];
        Array.Fill(actual, (byte)0xCC);
        var before = ResidentImageBacking.MirroredPrtReads;
        Assert.True(ResidentImageBacking.TryRead(backing, Base + (ulong)offset, actual, allowHoles: false));
        Assert.Equal(-1, actual.AsSpan().CommonPrefixLength(expected) is var same && same == length ? -1 : same);
        Assert.True(ResidentImageBacking.MirroredPrtReads > before || backing.IsBackedRange(Base + (ulong)offset, (ulong)length));
    }

    // The guest streams a texture out while an image read of it is under way: some or all of its pages go between the look
    // at the page table and the copy. Small reads and the ones copied in parallel.
    [Theory]
    [InlineData(4, 2, 1)]
    [InlineData(4, 0, 4)]
    [InlineData(256, 128, 1)]
    [InlineData(256, 0, 256)]
    [InlineData(256, 200, 56)]
    public void APageReleasedBeforeItIsReadReadsAsZero(int pages, int firstReleased, int released)
    {
        var backing = new PagedBacking { ReleasedAtRead = (firstReleased, released) };
        Array.Fill(backing.Mapped, true);
        var actual = new byte[pages * PageBytes];
        Array.Fill(actual, (byte)0xCC);
        var before = ResidentImageBacking.MirroredPrtRescans;
        Assert.True(ResidentImageBacking.TryReadMirroredPrtBacking(backing, Base, actual));
        Assert.True(ResidentImageBacking.MirroredPrtRescans > before);
        var expected = backing.Bytes.AsSpan(0, actual.Length).ToArray();
        expected.AsSpan(firstReleased * PageBytes, released * PageBytes).Clear();
        Assert.Equal(expected.Length, actual.AsSpan().CommonPrefixLength(expected));
    }

    // The guest gives a large texture back page by page while it is read: every look finds one page fewer than the last, for as
    // long as it takes. Only looks that find no fewer are counted.
    [Theory]
    [InlineData(48)]
    [InlineData(256)]
    public void PagesReleasedOneAfterTheOtherDoNotEndTheRead(int pages)
    {
        const int Released = 40;
        var backing = new PagedBacking { ReleasedAtEachRead = Released };
        Array.Fill(backing.Mapped, true);
        var actual = new byte[pages * PageBytes];
        Assert.True(ResidentImageBacking.TryReadMirroredPrtBacking(backing, Base, actual));
        Assert.True(actual.AsSpan(Released * PageBytes).SequenceEqual(backing.Bytes.AsSpan(Released * PageBytes, (pages - Released) * PageBytes)));
        Assert.Equal(-1, actual.AsSpan(0, Released * PageBytes).IndexOfAnyExcept((byte)0));
    }

    // Its misses are not failed reads, on whichever thread a piece is copied, until the last look: that one is reported.
    [Theory]
    [InlineData(4)]
    [InlineData(256)]
    public void APageThatStaysMappedAndCannotBeReadFailsTheRead(int pages)
    {
        var backing = new PagedBacking { RefusedPage = pages / 2 };
        Array.Fill(backing.Mapped, true);
        backing.Mapped[0] = false;
        Assert.False(ResidentImageBacking.TryReadMirroredPrtBacking(backing, Base, new byte[pages * PageBytes]));
        Assert.Equal([.. Enumerable.Repeat(true, backing.RefusedAsReleased.Count - 1), false], backing.RefusedAsReleased);
        Assert.False(GuestReadContext.Released);
    }

    [Fact]
    public void SaysWhatIsPartlyResidentAndWhatIsMappedThere()
    {
        var backing = new PagedBacking();
        backing.Mapped[7] = true;
        Assert.True(ResidentImageBacking.IsPartlyResident(backing, Base, Pages * PageBytes));
        Assert.False(ResidentImageBacking.IsPartlyResident(backing, Base + PageBytes, Pages * PageBytes));
        Assert.True(ResidentImageBacking.HoldsMappedPage(backing, Base, 8 * PageBytes));
        Assert.False(ResidentImageBacking.HoldsMappedPage(backing, Base, 7 * PageBytes));
        Assert.True(ResidentImageBacking.IsMapped(backing, Base + (7 * PageBytes), PageBytes));
        Assert.False(ResidentImageBacking.IsMapped(backing, Base + (6 * PageBytes), 2 * PageBytes));
    }

    private sealed class PagedBacking : IGuestBackedSpace
    {
        public PagedBacking() => new System.Random(0x77).NextBytes(Bytes);

        public byte[] Bytes { get; } = new byte[Pages * PageBytes];

        public bool[] Mapped { get; } = new bool[Pages];

        // The first read releases these pages before it copies.
        public (int First, int Count) ReleasedAtRead { get; init; }

        // Each read releases the next page from the first on before it copies, this many in all.
        public int ReleasedAtEachRead { get; init; }

        // For each read of the refused page, whether it was marked as one of pages that may have been released.
        public List<bool> RefusedAsReleased { get; } = [];

        private int _reads;

        // Answers as mapped and fails every read.
        public int RefusedPage { get; init; } = -1;

        public bool IsBackedRange(ulong address, ulong size)
        {
            if (size == 0 || address < Base || address - Base + size > Pages * PageBytes)
            {
                return false;
            }

            var first = (int)((address - Base) / PageBytes);
            var last = (int)((address - Base + size - 1) / PageBytes);
            return !Mapped.AsSpan(first, last - first + 1).Contains(false);
        }

        public bool TryReadBacking(ulong address, Span<byte> destination)
        {
            // Under the lock, so that no read of a parallel copy gets past before the first one has released them.
            lock (Mapped)
            {
                if (_reads < ReleasedAtEachRead)
                {
                    Mapped[_reads] = false;
                }

                if (_reads++ == 0)
                {
                    Mapped.AsSpan(ReleasedAtRead.First, ReleasedAtRead.Count).Clear();
                }
            }

            if (!IsBackedRange(address, (ulong)destination.Length))
            {
                return false;
            }

            var offset = (int)(address - Base);
            if (RefusedPage >= offset / PageBytes && RefusedPage <= (offset + destination.Length - 1) / PageBytes)
            {
                lock (Mapped)
                {
                    RefusedAsReleased.Add(GuestReadContext.Released);
                }

                return false;
            }

            Bytes.AsSpan(offset, destination.Length).CopyTo(destination);
            return true;
        }

        public bool IsBackedView(ulong address) => IsBackedRange(address, 1);
        public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => false;
        public bool TryHoldRange(ulong address, ulong size) => false;
        public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) { address = 0; return false; }
        public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) { failure = HostViewFailure.None; return false; }
        public bool TryUnmapBacked(ulong address, ulong size) => false;
        public bool TryClearBacking(ulong offset, ulong size) => false;
        public (ulong Base, ulong Size) BackingAliasRange => default;
        public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias) { alias = 0; return false; }
        public bool TryResolveBackingAliasSpan(ulong address, ulong size, out ulong alias) { alias = 0; return false; }
    }
}
