// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed class MetalDeviceAddressIndexTests
{
    private static List<(ulong FirstPage, ulong PageCount, ulong Base)> Table(Random random, int count, ulong span)
    {
        var starts = new SortedSet<ulong>();
        while (starts.Count < count)
        {
            starts.Add((ulong)random.NextInt64(1, (long)span));
        }

        return starts.Select(start => (start, (ulong)random.Next(1, 5000), 0UL)).ToList();
    }

    [Theory]
    [InlineData(1, 100_000UL)]
    [InlineData(50, 4_000_000UL)]
    [InlineData(3000, 600_000UL)]
    [InlineData(4000, 20_000_000_000UL)]
    public void TheIndexedUpperBoundEqualsTheFullBinarySearch(int count, ulong span)
    {
        var random = new Random(count);
        var entries = Table(random, count, span);
        var index = MetalDeviceAddressIndex.Build(entries);
        Assert.True(index[1] <= MetalDeviceAddressIndex.MaxGranules);
        var probes = new List<ulong> { 0, 1, span, span + 1, ulong.MaxValue >> 20 };
        foreach (var (first, pages, _) in entries)
        {
            probes.AddRange([first - 1, first, first + 1, first + pages - 1, first + pages, first + pages + 1]);
        }

        for (var i = 0; i < 20000; i++)
        {
            probes.Add((ulong)random.NextInt64(0, (long)span + 1000));
        }

        foreach (var page in probes)
        {
            Assert.Equal(
                MetalDeviceAddressIndex.UpperBound(entries, [], page),
                MetalDeviceAddressIndex.UpperBound(entries, index, page));
        }
    }

    // The table keeps the words of its last index for the next one, of the same length nearly always.
    [Fact]
    public void AnIndexWrittenOverAnEarlierOneIsTheOneBuiltAnew()
    {
        const ulong span = 60_000_000UL;
        uint[] held = [];
        for (var round = 0; round < 4; round++)
        {
            // The first and last page stay, so the length does.
            var entries = Table(new Random(round), 3000 + (round * 500), span).Prepend((0UL, 1UL, 0UL)).Append((span, 1UL, 0UL)).ToArray();
            var words = MetalDeviceAddressIndex.Build(entries, MetalDeviceAddressIndex.MaxGranules, held);
            Assert.Equal(MetalDeviceAddressIndex.Build(entries), words);
            Assert.Equal(round != 0, ReferenceEquals(held, words));
            held = words;
        }

        Assert.Empty(MetalDeviceAddressIndex.Build([], MetalDeviceAddressIndex.MaxGranules, held));
    }

    // SHARPEMU_METAL_V2_DA_INDEX_GRANULES: a finer index names the same entry for every page and leaves less to search.
    [Theory]
    [InlineData(1 << 16)]
    [InlineData(1 << 18)]
    public void AFinerIndexFindsTheSameEntriesInFewerSteps(int granules)
    {
        var entries = Table(new Random(7), 20000, 60_000_000UL);
        var coarse = MetalDeviceAddressIndex.Build(entries);
        var fine = MetalDeviceAddressIndex.Build(entries, granules);
        Assert.True(fine[1] <= granules && fine[1] > coarse[1]);
        long coarseWidth = 0, fineWidth = 0;
        foreach (var (first, pages, _) in entries)
        {
            foreach (var page in new[] { first - 1, first, first + pages - 1, first + pages })
            {
                var expected = MetalDeviceAddressIndex.UpperBound(entries, [], page);
                Assert.Equal(expected, MetalDeviceAddressIndex.UpperBound(entries, coarse, page));
                Assert.Equal(expected, MetalDeviceAddressIndex.UpperBound(entries, fine, page));
            }

            coarseWidth += Width(coarse, first);
            fineWidth += Width(fine, first);
        }

        Assert.True(fineWidth < coarseWidth, $"fine={fineWidth} coarse={coarseWidth}");
        Assert.Contains("steps_mean=", MetalDeviceAddressIndex.DescribeWalks(entries, [.. entries.Select(static entry => entry.FirstPage)], granules));
        Assert.Equal("none", MetalDeviceAddressIndex.DescribeWalks([], [1UL], granules));

        static long Width(uint[] index, ulong page)
        {
            var granule = (int)((page >> (int)index[0]) - (((ulong)index[3] << 32) | index[2]));
            return index[MetalDeviceAddressIndex.HeaderDwords + (granule * 2) + 1] - index[MetalDeviceAddressIndex.HeaderDwords + (granule * 2)];
        }
    }

    [Fact]
    public void ADuplicateFirstPageResolvesLikeTheFullSearch()
    {
        var entries = new List<(ulong FirstPage, ulong PageCount, ulong Base)>
        {
            (10, 1, 0), (4096, 1, 0), (4096, 5, 0), (9000, 1, 0),
        };
        var index = MetalDeviceAddressIndex.Build(entries);
        foreach (var page in new ulong[] { 0, 9, 10, 4095, 4096, 4097, 8191, 8192, 9000, 99999 })
        {
            Assert.Equal(
                MetalDeviceAddressIndex.UpperBound(entries, [], page),
                MetalDeviceAddressIndex.UpperBound(entries, index, page));
        }
    }

    private static byte[] Written(List<(ulong FirstPage, ulong PageCount, ulong Base)> entries, uint[] index) =>
        [.. entries.SelectMany(static entry => new[] { entry.FirstPage, entry.PageCount, entry.Base }).SelectMany(BitConverter.GetBytes), .. index.SelectMany(BitConverter.GetBytes)];

    // What a granule's window is defined as: the entries at or before its start, and those before the next one's.
    private static uint[] Reference(List<(ulong FirstPage, ulong PageCount, ulong Base)> entries, uint[] built)
    {
        var words = built[..MetalDeviceAddressIndex.HeaderDwords].ToList();
        var first = ((ulong)built[3] << 32) | built[2];
        for (var granule = first; granule < first + built[1]; granule++)
        {
            words.Add((uint)entries.Count(entry => entry.FirstPage <= granule << (int)built[0]));
            words.Add((uint)entries.Count(entry => entry.FirstPage < (granule + 1) << (int)built[0]));
        }

        return [.. words];
    }

    public static TheoryData<string, int, (ulong FirstPage, ulong PageCount)[]> Tables => new()
    {
        { "one entry", 1 << 18, [(77, 3)] },
        { "begins and ends inside one granule", 8, [(0, 1), (0x1003, 5), (0x7000, 1)] },
        { "two entries in one granule", 8, [(0, 1), (0x1003, 2), (0x1005, 7), (0x7000, 1)] },
        { "two entries of one granule with a hole between them", 8, [(0, 1), (0x1003, 2), (0x1009, 7), (0x7000, 1)] },
        { "an entry over many granules", 8, [(0x10, 0x5000), (0x5010, 1), (0x7FFF, 1)] },
        { "entries on granule edges", 8, [(0, 0x1000), (0x1000, 0x1000), (0x2000, 1), (0x3000, 0x1000), (0x7000, 1)] },
        { "more entries than granules", 3, [.. Enumerable.Range(0, 40).Select(static i => ((ulong)i * 7, (ulong)(i % 7) + 1))] },
        { "more entries than granules, one granule", 1, [.. Enumerable.Range(3, 40).Select(static i => ((ulong)i * 5000, 4999UL))] },
        { "high addresses", 1 << 18, [(0x3_FFFF_0000, 9), (0x3_FFFF_0009, 1), (0x3_FFFF_4000, 1)] },
    };

    // The finest index and one with this many granules, each looked up at both sides of every entry's edges.
    [Theory]
    [MemberData(nameof(Tables))]
    public void EveryEdgeOfATableLooksUpAsASearchOfIt(string what, int granules, (ulong FirstPage, ulong PageCount)[] spans)
    {
        var entries = spans.Select(static (span, i) => (span.FirstPage, span.PageCount, 0x1_0000_0000UL * (ulong)(i + 1))).ToList();
        foreach (var limit in new[] { granules, MetalDeviceAddressIndex.MaxGranules, MetalDeviceAddressIndex.FineGranules })
        {
            var index = MetalDeviceAddressIndex.Build(entries, limit);
            Assert.True(index[1] <= limit, what);
            Assert.Equal(Reference(entries, index), index);
            var table = Written(entries, index);
            Assert.Null(MetalDeviceAddressIndex.FirstWrongLookup(table, entries));
            foreach (var (first, pages, target) in entries)
            {
                Assert.Equal(target + 0x10, MetalDeviceAddressIndex.Lookup(table, entries.Count, (first << 14) + 0x10));
                Assert.Equal(target + (pages << 14) - 1, MetalDeviceAddressIndex.Lookup(table, entries.Count, ((first + pages) << 14) - 1));
            }

            // Below the first entry and above the last one.
            Assert.Equal(0UL, MetalDeviceAddressIndex.Lookup(table, entries.Count, entries[0].FirstPage == 0 ? ulong.MaxValue >> 16 : (entries[0].FirstPage << 14) - 1));
            Assert.Equal(0UL, MetalDeviceAddressIndex.Lookup(table, entries.Count, (entries[^1].FirstPage + entries[^1].PageCount) << 14));
            Assert.Equal(0UL, MetalDeviceAddressIndex.Lookup(table, entries.Count, ulong.MaxValue >> 16));
        }
    }

    [Fact]
    public void AnEmptyTableFindsNothing()
    {
        // The table of no entries is 24 zero bytes, which end before an index header would.
        Assert.Empty(MetalDeviceAddressIndex.Build([], MetalDeviceAddressIndex.FineGranules));
        var table = new byte[MetalDeviceAddressTable.EntryBytes];
        Assert.Null(MetalDeviceAddressIndex.FirstWrongLookup(table, []));
        Assert.Equal(0UL, MetalDeviceAddressIndex.Lookup(table, 0, 0));
        Assert.Equal(0UL, MetalDeviceAddressIndex.Lookup(table, 0, 0x8_0000_0000));
    }

    // SHARPEMU_METAL_V2_DA_FINE_INDEX=verify must see an index that leads to another entry, in either word of a window.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void AWrongWindowIsFound(int word)
    {
        var entries = Table(new Random(3), 500, 1_000_000UL);
        var index = MetalDeviceAddressIndex.Build(entries, MetalDeviceAddressIndex.FineGranules);
        Assert.Null(MetalDeviceAddressIndex.FirstWrongLookup(Written(entries, index), entries));
        var granule = (int)((entries[250].FirstPage >> (int)index[0]) - index[2]);
        var at = MetalDeviceAddressIndex.HeaderDwords + (granule * 2);
        // The window that holds entry 250 no longer does.
        index[at] = word == 0 ? 251u + 1 : 249;
        index[at + 1] = word == 0 ? 251u + 1 : 250;
        var wrong = MetalDeviceAddressIndex.FirstWrongLookup(Written(entries, index), entries);
        Assert.NotNull(wrong);
        Assert.Contains("of 500", wrong);
    }
}
