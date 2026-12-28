// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>The census of the windows kept resident for programs that read through pointers ("[MEM] reach").</summary>
public sealed unsafe class MetalReachCensusTests
{
    private const ulong Page = MetalReachCensus.PageBytes;
    private const ulong Mb = 1024 * 1024;

    [Fact]
    public void UnmappedAndEmptyPagesOfTheWindowsAreCountedApart()
    {
        var memory = GC.AllocateArray<byte>((int)(8 * Mb), pinned: true);
        var census = new MetalReachCensus();
        census.Windows.Add((0, 4 * Mb));
        // Outside every window: 1 MB at 6 MB.
        census.Mapped.Add((6 * Mb, Mb));
        // Three pages of the window, one of them mapped twice; only the first page is written, in its last byte.
        census.Mapped.Add((0, 2 * Page));
        census.Mapped.Add((Page, Page));
        census.Mapped.Add((3 * Mb, Page));
        memory[Page - 1] = 1;

        fixed (byte* start = memory)
        {
            var pages = census.Measure((ulong)start, (ulong)memory.Length);

            Assert.Equal((long)(4 * Mb / Page), pages.Windows);
            Assert.Equal(3, pages.Mapped);
            Assert.Equal(2, pages.Zero);
            // Pieces of 32, 16, 8, 4 and 2 MB with a mapped page, and with one that is not empty.
            Assert.Equal([32, 16, 8, 4, 4], pages.Pieces);
            Assert.Equal([32, 16, 8, 4, 2], pages.UsedPieces);
        }
    }
}
