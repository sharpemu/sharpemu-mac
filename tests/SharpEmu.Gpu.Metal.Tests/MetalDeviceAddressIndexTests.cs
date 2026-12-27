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
}
