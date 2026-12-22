// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Host.MacOS;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory;

public sealed unsafe class PageProtectionRunsTests
{
    private const ulong Page = 0x1000;

    [Fact]
    public void TheRunsSayWhatEveryPageWasGivenLast()
    {
        var random = new System.Random(20261222);
        for (var round = 0; round < 40; round++)
        {
            const int Pages = 48;
            var runs = new PageProtectionRuns();
            var expected = new uint?[Pages];
            for (var step = 0; step < 150; step++)
            {
                var first = random.Next(Pages);
                var end = random.Next(first + 1, Math.Min(Pages, first + (step % 3 == 0 ? Pages : 4)) + 1);
                uint? protect = random.Next(4) is var choice && choice == 0 ? null : (uint)choice;
                runs.Set((ulong)first * Page, (ulong)end * Page, protect);
                expected.AsSpan(first, end - first).Fill(protect);

                var count = 0;
                for (var page = 0; page < Pages; page++)
                {
                    var stop = page + 1;
                    while (stop < Pages && expected[stop] == expected[page])
                    {
                        stop++;
                    }

                    count += expected[page] is not null && (page == 0 || expected[page - 1] != expected[page]) ? 1 : 0;
                    var address = (ulong)page * Page;
                    Assert.Equal(expected[page] is not null, runs.TryFind(address, out var runEnd, out var found));
                    if (expected[page] is { } value)
                    {
                        Assert.Equal((value, (ulong)stop * Page), (found, runEnd));
                        continue;
                    }

                    // Outside every run the next one tells how far that goes.
                    var next = Array.FindIndex(expected, page, static other => other is not null);
                    Assert.Equal(next < 0 ? ulong.MaxValue : (ulong)next * Page, runs.NextStart(address));
                }

                Assert.Equal(count, runs.Count);
            }
        }
    }

    [Fact]
    public void ATitlesCodeStaysOneRunAfterAnInstructionInItWasRewritten()
    {
        // 91 MB of code were 23,296 pages to walk for each question about one of them, ten times per rewritten site.
        const ulong Start = 0x8_0000_0000, End = Start + 0x5B0_0000;
        var runs = new PageProtectionRuns();
        runs.Set(Start, End, 0x20);
        for (var site = Start + 0x2D000; site < End; site += 0x31_0000)
        {
            runs.Set(site, site + Page, 0x40);
            Assert.Equal(3, runs.Count);
            Assert.True(runs.TryFind(site, out var end, out var protect));
            Assert.Equal((site + Page, 0x40u), (end, protect));
            runs.Set(site, site + Page, 0x20);
        }

        Assert.Equal(1, runs.Count);
    }

    [Fact]
    public void AQueryReportsHowFarAPagesProtectionGoes()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var page = (ulong)Environment.SystemPageSize;
        var size = 16 * page;
        var address = (ulong)HostMemory.Alloc(null, (nuint)size, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE);
        Assert.NotEqual(0UL, address);
        try
        {
            void Protect(ulong first, ulong count, uint protect) =>
                Assert.True(HostMemory.Protect((void*)(address + first * page), (nuint)(count * page), protect, out _));
            (ulong, uint) Query(ulong at)
            {
                Assert.NotEqual((nuint)0, HostMemory.Query((void*)(address + at * page), out var info));
                Assert.Equal((address + at * page, address, HostMemory.PAGE_READWRITE), (info.BaseAddress, info.AllocationBase, info.AllocationProtect));
                return (info.RegionSize / page, info.Protect);
            }

            Protect(2, 10, HostMemory.PAGE_READONLY);
            Protect(5, 1, HostMemory.PAGE_NOACCESS);
            Assert.Equal((2UL, HostMemory.PAGE_READWRITE), Query(0));
            Assert.Equal((3UL, HostMemory.PAGE_READONLY), Query(2));
            Assert.Equal((1UL, HostMemory.PAGE_NOACCESS), Query(5));
            Assert.Equal((6UL, HostMemory.PAGE_READONLY), Query(6));
            Assert.Equal((4UL, HostMemory.PAGE_READWRITE), Query(12));
            Protect(5, 1, HostMemory.PAGE_READONLY);
            Assert.Equal((10UL, HostMemory.PAGE_READONLY), Query(2));
            Protect(0, 16, HostMemory.PAGE_READWRITE);
            Assert.Equal((13UL, HostMemory.PAGE_READWRITE), Query(3));
        }
        finally
        {
            Assert.True(HostMemory.Free((void*)address, 0, HostMemory.MEM_RELEASE));
        }
    }
}
