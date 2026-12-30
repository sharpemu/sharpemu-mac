// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The flat table in front of the ranges (MetalFlatAddressTable): what its words say for every page against the entries, over
/// sequences of mapping changes, and that no version a submission may still read is written over.
/// </summary>
public sealed unsafe class MetalFlatAddressTableTests(ITestOutputHelper output)
{
    private const ulong Page = DeviceAddressPaging.PageSize;
    private static readonly MetalFlatFeedback Feedback = new(GranuleBit: 256, TrapBit: 4096, TrapPages: 1 << 20, Shadow: false);

    // Guest pages mapped in runs to made-up GPU addresses: runs of 256 pages of backing share a window and a granule.
    private sealed class Runs : IMetalGranuleRuns
    {
        private const ulong GranulePages = 256;
        public readonly SortedDictionary<ulong, ulong> Backing = new();
        public readonly HashSet<ulong> TrappedChunks = new();

        public long PartitionVersion => 1;
        public ulong TrapChunkBytes => 4 * Page;
        public int TrapChunkCount => 1 << 14;
        public long TrapVersion { get; set; }

        public int CopyTrapChunks(Span<byte> chunks)
        {
            chunks.Clear();
            foreach (var chunk in TrappedChunks)
            {
                chunks[(int)chunk] = 1;
            }

            return TrappedChunks.Count;
        }

        public bool TryResolveGranuleRun(ulong gpuVa, ulong size, ulong page, out ulong backingOffset, out ulong length, out int granule)
        {
            backingOffset = length = 0;
            granule = -1;
            var first = gpuVa / Page;
            if (!Backing.TryGetValue(first, out var backing))
            {
                return false;
            }

            var pages = 1UL;
            while (pages < size / Page && (backing + pages) % GranulePages != 0 &&
                Backing.TryGetValue(first + pages, out var next) && next == backing + pages)
            {
                pages++;
            }

            (backingOffset, length, granule) = (backing * Page, pages * Page, (int)(backing / GranulePages));
            return true;
        }

        public (int Id, ulong End, ulong GpuAddress) WindowAt(ulong backingOffset)
        {
            var window = backingOffset / (GranulePages * Page);
            return ((int)window, (window + 1) * GranulePages * Page, 0x100_0000_0000 + (window * 0x1000_0000) + (backingOffset % (GranulePages * Page)));
        }

        public void Visit(Action<ulong, ulong> visit)
        {
            // Pages that follow each other are one span, as in guest memory.
            ulong first = 0, end = 0;
            foreach (var page in Backing.Keys)
            {
                if (page != end && end != first)
                {
                    visit(first * Page, (end - first) * Page);
                }

                first = page == end ? first : page;
                end = page + 1;
            }

            if (end != first)
            {
                visit(first * Page, (end - first) * Page);
            }
        }
    }

    // address_flat_prelude.msl, over a table in memory.
    private static (ulong Gpu, uint? Note) Lookup(nint ranges, ulong address)
    {
        var flat = (uint*)(ranges - DeviceAddressFlatLayout.TopBytes);
        var masked = address & DeviceAddressPaging.AddressMask;
        var granule = Math.Min(masked >> DeviceAddressFlatLayout.GranuleShift, DeviceAddressFlatLayout.Granules);
        var slot = flat[granule] + ((masked >> DeviceAddressPaging.PageBits) & (DeviceAddressFlatLayout.LeafPages - 1));
        var word = flat[slot];
        var page = (ulong)(word & ~DeviceAddressFlatLayout.ReportedFlag);
        return (page == 0 ? 0 : (page * Page) + (masked % Page),
            (word & DeviceAddressFlatLayout.ReportedFlag) != 0 ? flat[slot + DeviceAddressFlatLayout.LeafPages] : null);
    }

    // The same from the entries: a page of a released chunk has no GPU page and its backing page as the note, one in a window
    // that is not named its granule.
    private static (ulong Gpu, uint? Note) Expected(MetalDeviceAddressTable table, MetalWindowSet? named, ulong address)
    {
        for (var index = 0; index < table.Count; index++)
        {
            var (first, pages, gpu) = table.Entries[index];
            var into = (address / Page) - first;
            if (into >= pages)
            {
                continue;
            }

            var target = gpu + (into * Page) + (address % Page);
            return table.EntryTrapPages[index] is >= 0 and var trap
                ? (0, (Feedback.TrapBit + (uint)trap + (uint)into) | DeviceAddressFlatLayout.NoteReleased)
                : (target, named is null || named.Contains(table.EntryWindows[index]) ? null : Feedback.GranuleBit + (uint)table.EntryGranules[index]);
        }

        return (0, null);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void EveryVersionSaysWhatItsEntriesSay_WhileItIsRead(int seed)
    {
        if (!RequireDevice())
        {
            return;
        }

        var random = new Random(seed);
        var runs = new Runs();
        // Areas on both sides of 32 MiB edges and at the end of the console's application area.
        ulong[] areas = [0x800 - 40, 0x1000 + 100, 0x20000 * 7, (0xFC_0000_0000 / Page) - 96, 0x800 * 90];
        using var fixture = new GuestMemory();
        using var flat = new MetalFlatAddressTable(fixture.Memory, Feedback);
        var table = new MetalDeviceAddressTable();
        var inFlight = new Queue<(ulong Serial, nint Contents, List<(ulong Address, (ulong, uint?) Says)> Expected)>();
        MetalWindowSet? named = null;
        for (var submission = 1UL; submission <= 60; submission++)
        {
            for (var change = random.Next(4); change > 0; change--)
            {
                var start = areas[random.Next(areas.Length)] + (ulong)random.Next(64);
                var backing = (ulong)random.Next(4096);
                var map = random.Next(3) != 0;
                for (var page = 0UL; page < (ulong)random.Next(1, 32); page++)
                {
                    if (map)
                    {
                        runs.Backing[start + page] = backing + page;
                    }
                    else
                    {
                        runs.Backing.Remove(start + page);
                    }
                }
            }

            if (random.Next(5) == 0)
            {
                runs.TrappedChunks.Clear();
                for (var chunk = random.Next(40); chunk > 0; chunk--)
                {
                    runs.TrappedChunks.Add((ulong)random.Next(1024));
                }

                runs.TrapVersion++;
            }

            table.Rebuild(runs, runs.Visit, 65536);
            if (random.Next(3) == 0)
            {
                named = random.Next(3) == 0 ? null : new MetalWindowSet();
                foreach (var window in table.Windows)
                {
                    if (random.Next(2) == 0)
                    {
                        named?.Add(window);
                    }
                }
            }

            // Four submissions are in flight.
            var completed = submission > 4 ? submission - 4 : 0;
            var address = flat.Take(table, named, submission, completed);
            Assert.Equal(address, flat.Take(table, named, submission, completed));
            var expected = new List<(ulong, (ulong, uint?))>();
            foreach (var area in areas)
            {
                for (var page = area - 3; page < area + 100; page++)
                {
                    var at = (page * Page) + ((ulong)random.Next((int)Page / 4) * 4);
                    expected.Add((at, Expected(table, named, at)));
                }
            }

            // Past the end of the table, and an address whose upper bits are ignored.
            expected.Add((0xFFFF_FFFF_C000, (0, null)));
            expected.Add((0x100_0000_0000, (0, null)));
            expected.Add(((areas[0] * Page) | 0xABCD_0000_0000_0000, Expected(table, named, areas[0] * Page)));
            inFlight.Enqueue((submission, flat.Contents, expected));
            while (inFlight.Peek().Serial <= completed)
            {
                inFlight.Dequeue();
            }

            foreach (var (serial, contents, says) in inFlight)
            {
                foreach (var (at, answer) in says)
                {
                    Assert.True(answer == Lookup(contents, at), $"submission={submission} table of {serial} address=0x{at:X} " +
                        $"entries={answer} flat={Lookup(contents, at)}");
                }
            }
        }

        Assert.True(flat.VersionCount <= 7, $"versions={flat.VersionCount}");
        var (writes, leaves, kept) = flat.Counts;
        Assert.True(writes > 20 && kept >= 60 && leaves < writes * 8, $"writes={writes} leaves={leaves} kept={kept}");
    }

    [Fact]
    public void AVersionIsHeldForTheSubmissionAPreparedDrawIsEncodedIn()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new GuestMemory();
        using var flat = new MetalFlatAddressTable(fixture.Memory, Feedback);
        var runs = new Runs();
        var table = new MetalDeviceAddressTable();
        ulong Take(ulong page, ulong submission, ulong completed)
        {
            runs.Backing[page] = page;
            table.Rebuild(runs, runs.Visit, 65536);
            return flat.Take(table, null, submission, completed);
        }

        Take(1, 1, 0);
        var first = flat.Contents;
        flat.HoldSince(1, 3);
        for (var submission = 2UL; submission <= 4; submission++)
        {
            Take(submission, submission, submission == 4 ? 2UL : submission - 1);
            Assert.Equal((0UL, null), Lookup(first, 2 * Page));
            Assert.NotEqual(0UL, Lookup(first, Page).Gpu);
        }

        // 3 completed and 5 began: only the current version is left, and what comes next uses the freed parts.
        Take(5, 5, 3);
        Assert.Equal(2, flat.VersionCount);
    }

    // More versions in flight than the first buffer has room for: the next goes whole into a larger one, the others stay.
    [Fact]
    public void ABufferWithoutRoomIsReplaced()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new GuestMemory();
        using var flat = new MetalFlatAddressTable(fixture.Memory, Feedback);
        var runs = new Runs();
        var table = new MetalDeviceAddressTable();
        var contents = new List<nint>();
        for (var page = 1UL; page <= 40; page++)
        {
            runs.Backing[page * 700] = page;
            table.Rebuild(runs, runs.Visit, 65536);
            flat.Take(table, null, page, completed: 0);
            contents.Add(flat.Contents);
        }

        for (var version = 0; version < contents.Count; version++)
        {
            for (var page = 1UL; page <= 40; page++)
            {
                Assert.Equal(page <= (ulong)version + 1, Lookup(contents[version], page * 700 * Page).Gpu != 0);
            }
        }

        table.Rebuild(runs, static _ => { }, 65536);
        flat.Take(table, null, 42, completed: 41);
        Assert.Equal(0, table.Count);
        Assert.Equal((0UL, null), Lookup(flat.Contents, 700 * Page));
        Assert.Equal(2, flat.VersionCount);
    }

    // As many runs as an open-world title maps (24,500 over 12 GB): a page mapped somewhere writes that page's leaf and no other.
    [Fact]
    public void AMappingChangeWritesOnlyTheLeavesItTouches()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var fixture = new GuestMemory();
        using var flat = new MetalFlatAddressTable(fixture.Memory, Feedback);
        var runs = new Runs();
        for (var run = 0UL; run < 24_500; run++)
        {
            for (var page = 0UL; page < 31; page++)
            {
                runs.Backing[(run * 32) + page] = ((run * 7919 % 24_500) * 32) + page;
            }
        }

        var table = new MetalDeviceAddressTable();
        table.Rebuild(runs, runs.Visit, 65536);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        flat.Take(table, table.Windows, 1, 0);
        var whole = clock.Elapsed;
        var first = flat.Counts.LeafWrites;
        Assert.Equal(383, first);
        var changes = TimeSpan.Zero;
        for (var change = 0UL; change < 20; change++)
        {
            runs.Backing[(change * 1000 * 32) + 31] = 900_000 + change;
            table.Rebuild(runs, runs.Visit, 65536);
            clock.Restart();
            flat.Take(table, table.Windows, change + 2, change + 1);
            changes += clock.Elapsed;
            // One leaf, but a window that comes with the page is named from then on.
            Assert.Equal(first + (long)change + 1, flat.Counts.LeafWrites);
        }

        output.WriteLine($"entries={table.Count} whole={whole.TotalMilliseconds:F2} ms change={changes.TotalMilliseconds / 20:F3} ms");
    }

    private sealed class GuestMemory : IDisposable
    {
        private readonly MetalGuestWindowGranuleTests.Backing _backing = new();

        public GuestMemory() => Memory = new MetalGuestMemory(
            MetalGuestWindowResidencyTests.Device.Value, _backing, new MetalGuestWindowGranuleTests.BackingMemory(_backing),
            MetalGuestWindowGranuleTests.MaxWindowBytes, MetalGuestWindowGranuleTests.MaxWindowBytes);

        public MetalGuestMemory Memory { get; }

        public void Dispose()
        {
            Memory.Dispose();
            _backing.Dispose();
        }
    }

    private static bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return false;
        }

        Assert.NotEqual(0, MetalGuestWindowResidencyTests.Device.Value);
        return true;
    }
}
