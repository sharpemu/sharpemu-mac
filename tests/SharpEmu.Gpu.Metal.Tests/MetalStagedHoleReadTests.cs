// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A staged buffer over a range the guest maps only in part holds the guest's bytes on every mapped page and zero
/// on the others, wherever the unmapped pages lie. A read that fails as a whole is retried a guest page at a time.
/// </summary>
public sealed class MetalStagedHoleReadTests
{
    private const ulong Page = 0x1000;
    private const ulong Base = 0x2_0000_0000;

    // Guest memory of whole pages: a read touching a page that is not mapped fails, as the real one does.
    private sealed class PagedMemory(params ulong[] mappedPages) : ICpuMemory
    {
        private readonly HashSet<ulong> _mapped = [.. mappedPages];

        public int Reads { get; private set; }

        public static byte ByteAt(ulong address) => (byte)(address * 31 + (address >> 12) + 1);

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            Reads++;
            for (var page = virtualAddress & ~(Page - 1); page < virtualAddress + (ulong)destination.Length; page += Page)
            {
                if (!_mapped.Contains(page))
                {
                    return false;
                }
            }

            for (var index = 0; index < destination.Length; index++)
            {
                destination[index] = ByteAt(virtualAddress + (ulong)index);
            }

            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) => false;
    }

    private static void AssertPage(ReadOnlySpan<byte> span, ulong start, ulong page, bool mapped)
    {
        var from = Math.Max(start, page);
        var to = Math.Min(start + (ulong)span.Length, page + Page);
        for (var address = from; address < to; address++)
        {
            Assert.Equal(mapped ? PagedMemory.ByteAt(address) : (byte)0, span[(int)(address - start)]);
        }
    }

    [Fact]
    public void PagesAfterAHoleKeepTheGuestsBytes()
    {
        var memory = new PagedMemory(Base, Base + 2 * Page, Base + 3 * Page);
        var span = new byte[4 * Page];
        span.AsSpan().Fill(0xEE);

        var zeroed = MetalGuestMemory.ReadReadablePages(memory, Base, span);

        Assert.Equal(Page, zeroed);
        AssertPage(span, Base, Base, mapped: true);
        AssertPage(span, Base, Base + Page, mapped: false);
        AssertPage(span, Base, Base + 2 * Page, mapped: true);
        AssertPage(span, Base, Base + 3 * Page, mapped: true);
    }

    // The pieces follow guest page boundaries, not the range's start: a range that starts inside a page loses only
    // the unmapped page, not the mapped bytes of a piece that straddles it.
    [Fact]
    public void AnUnalignedRangeLosesOnlyTheUnmappedPage()
    {
        var memory = new PagedMemory(Base, Base + 2 * Page);
        var start = Base + 0x700;
        var span = new byte[(int)(2 * Page + 0x300)];
        span.AsSpan().Fill(0xEE);

        var zeroed = MetalGuestMemory.ReadReadablePages(memory, start, span);

        Assert.Equal(Page, zeroed);
        AssertPage(span, start, Base, mapped: true);
        AssertPage(span, start, Base + Page, mapped: false);
        AssertPage(span, start, Base + 2 * Page, mapped: true);
        Assert.Equal(3, memory.Reads);
    }

    [Fact]
    public void ARangeWithNothingMappedIsAllZero()
    {
        var span = new byte[(int)(2 * Page)];
        span.AsSpan().Fill(0xEE);

        Assert.Equal(2 * Page, MetalGuestMemory.ReadReadablePages(new PagedMemory(), Base, span));
        Assert.All(span, value => Assert.Equal(0, value));
    }
}
