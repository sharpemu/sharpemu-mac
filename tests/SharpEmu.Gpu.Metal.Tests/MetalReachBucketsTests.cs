// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>The union of a record table's buffers (MetalRenderHost.ReachOfTable) equals the one sorting every buffer gives.</summary>
public sealed class MetalReachBucketsTests
{
    private const ulong Gap = MetalReachBuckets.GapBytes;

    // Every range sorted by its start, each joined to the one before it when it starts at most a gap behind its end.
    private static List<(ulong Start, ulong End)> Sorted(IEnumerable<(ulong Start, ulong End)> ranges)
    {
        var joined = new List<(ulong Start, ulong End)>();
        foreach (var range in ranges.OrderBy(static range => range.Start))
        {
            if (joined.Count != 0 && range.Start <= joined[^1].End + Gap)
            {
                joined[^1] = (joined[^1].Start, Math.Max(joined[^1].End, range.End));
            }
            else
            {
                joined.Add(range);
            }
        }

        return joined;
    }

    private static List<(ulong Start, ulong End)> Joined(MetalReachBuckets buckets, IEnumerable<(ulong Start, ulong End)> ranges)
    {
        foreach (var (start, end) in ranges)
        {
            buckets.Add(start, end);
        }

        return buckets.Take();
    }

    [Theory]
    [InlineData(1, 40, 1L << 26, 1 << 22)]
    [InlineData(2, 5_000, 1L << 34, 1 << 16)]
    [InlineData(3, 5_000, 1L << 38, 1 << 24)]
    [InlineData(4, 30_000, 1L << 47, 1 << 30)]
    [InlineData(5, 30_000, 1L << 31, 1 << 12)]
    public void TheJoinedRangesAreThoseOfTheSortedOnes(int seed, int count, long span, int longest)
    {
        var random = new Random(seed);
        var buckets = new MetalReachBuckets();
        for (var round = 0; round < 3; round++)
        {
            var ranges = Enumerable.Range(0, count).Select(_ =>
            {
                var start = (ulong)random.NextInt64(1, span);
                return (start, start + (ulong)random.Next(1, longest));
            }).ToArray();
            Assert.Equal(Sorted(ranges), Joined(buckets, ranges));
        }
    }

    [Fact]
    public void AGapOfOneMebibyteIsBridgedAndALongerOneIsNot()
    {
        var buckets = new MetalReachBuckets();
        Assert.Equal([(0x1000ul, 0x2000 + Gap + 16)], Joined(buckets, [(0x2000 + Gap, 0x2000 + Gap + 16), (0x1000, 0x2000)]));
        Assert.Equal([(0x1000ul, 0x2000ul), (0x2001 + Gap, 0x2001 + Gap + 16)],
            Joined(buckets, [(0x2001 + Gap, 0x2001 + Gap + 16), (0x1000, 0x2000)]));
        Assert.Empty(buckets.Take());
    }

    // The end of the address space, and a long range that covers later ones.
    [Fact]
    public void ALongRangeTakesInTheOnesItCovers()
    {
        var buckets = new MetalReachBuckets();
        const ulong end = 1UL << 48;
        Assert.Equal([(5 * Gap, end)], Joined(buckets, [(40 * Gap, 41 * Gap), (5 * Gap, 90 * Gap), (91 * Gap, end), (6 * Gap, 7 * Gap)]));
    }
}
