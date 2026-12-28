// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The cut of the backing into disjoint windows, without a device: a range across a cut
/// moves the cut, packed straddlers do not chain into one window, a move waits while a
/// window it would replace is pinned, and idle windows are cut back to granules.
/// </summary>
public sealed class MetalWindowPartitionTests
{
    private const ulong Mib = 1024UL * 1024;
    private const ulong Page = 0x4000;
    private static readonly MetalWindowSet None = new();

    private static MetalWindowPartition Partition(ulong granules = 8, ulong maxWindowBytes = 4 * Mib) =>
        new(granules * Mib, Mib, maxWindowBytes, Page);

    private static (ulong Start, ulong End)[] Layout(MetalWindowPartition partition) =>
        partition.Windows.Select(window => (window.Start, window.End)).ToArray();

    [Fact]
    public void WindowsStartOnePerGranule()
    {
        var partition = Partition(granules: 4);
        Assert.Equal([(0, Mib), (Mib, 2 * Mib), (2 * Mib, 3 * Mib), (3 * Mib, 4 * Mib)], Layout(partition));
        Assert.Equal(1 * Mib, partition.At(Mib).Start);
        Assert.Equal(0UL, partition.At(Mib - 1).Start);
    }

    // The cut inside the range moves right to its end (rounded up to a page): the window
    // before grows by what the range takes from the one after, and nothing else changes.
    [Fact]
    public void ARangeAcrossACutMovesTheCutToItsEnd()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        var version = partition.Version;

        Assert.Equal(
            MetalWindowPartition.Placement.Moved,
            partition.Place(Mib - 0x8000, Mib + 0x7001, None, retired, out var window));
        Assert.Equal((0UL, Mib + 0x8000), (window.Start, window.End));
        Assert.Equal((Mib + 0x8000, 2 * Mib), (partition.At(Mib + 0x8000).Start, partition.At(Mib + 0x8000).End));
        Assert.Equal(8, partition.Windows.Count);
        Assert.Equal(2, retired.Count);
        Assert.NotEqual(version, partition.Version);

        // The same range, or any part of it, now lies in that window.
        Assert.Equal(MetalWindowPartition.Placement.Fits, partition.Place(Mib - 0x8000, Mib + 0x7001, None, retired, out var again));
        Assert.Same(window, again);
        Assert.Same(window, partition.At(Mib + 0x1000));
    }

    // A heap packed with allocations has one straddling each granule edge, and every two of
    // them share the granule between their edges. Merging the windows they touch would make
    // one window of the whole heap; moving the cuts keeps every window about a granule.
    [Fact]
    public void StraddlersAtEveryEdgeDoNotChainIntoOneWindow()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        var ranges = Enumerable.Range(1, 7)
            .Select(edge => ((ulong)edge * Mib - 0x10000, (ulong)edge * Mib + 0x10000))
            .ToArray();
        foreach (var (start, end) in ranges)
        {
            Assert.Equal(MetalWindowPartition.Placement.Moved, partition.Place(start, end, None, retired, out _));
        }

        Assert.Equal(8, partition.Windows.Count);
        Assert.All(partition.Windows, window => Assert.True(window.Size <= Mib + 0x10000, $"{window.Start:X}+{window.Size:X}"));
        foreach (var (start, end) in ranges)
        {
            Assert.Equal(MetalWindowPartition.Placement.Fits, partition.Place(start, end, None, retired, out _));
        }
    }

    // Ranges that overlap each other across a cut have to share a window, and do.
    [Fact]
    public void OverlappingRangesEndUpInOneWindow()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        partition.Place(Mib - 0x40000, Mib + 0x40000, None, retired, out _);
        partition.Place(Mib + 0x20000, 2 * Mib + 0x20000, None, retired, out var window);
        Assert.Equal(MetalWindowPartition.Placement.Fits, partition.Place(Mib - 0x40000, Mib + 0x40000, None, retired, out var first));
        Assert.Same(window, first);
        Assert.True(window.Start <= Mib - 0x40000 && window.End >= 2 * Mib + 0x20000);
    }

    // When moving right would grow the window past the cap, the cut moves left to the range's
    // start, and around it on both sides when that is still too large.
    [Fact]
    public void AMoveThatWouldPassTheCapGoesLeftOrAroundTheRange()
    {
        var partition = Partition(maxWindowBytes: Mib + 0x80000);
        var retired = new List<MetalWindowPartition.Window>();

        Assert.Equal(MetalWindowPartition.Placement.Moved,
            partition.Place(Mib - 0x10000, Mib + 0x90000, None, retired, out var left));
        Assert.Equal((Mib - 0x10000, 2 * Mib), (left.Start, left.End));
        Assert.Equal((0UL, Mib - 0x10000), (partition.At(0).Start, partition.At(0).End));

        Assert.Equal(MetalWindowPartition.Placement.Moved,
            partition.Place(3 * Mib - 0x30000, 4 * Mib + 0x30000, None, retired, out var around));
        Assert.Equal((3 * Mib - 0x30000, 4 * Mib + 0x30000), (around.Start, around.End));

        Assert.Equal(MetalWindowPartition.Placement.TooLarge,
            partition.Place(5 * Mib, 6 * Mib + 0x80001, None, retired, out _));
    }

    // A move replaces windows with new buffers at new GPU addresses, so it may not touch a
    // window the command buffer being recorded has used: it waits, and nothing changes.
    [Fact]
    public void AMoveThatWouldReplaceAPinnedWindowWaits()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        var pinned = new MetalWindowSet();
        pinned.Add(partition.At(Mib).Id);
        var before = Layout(partition);
        var version = partition.Version;

        Assert.Equal(MetalWindowPartition.Placement.Pinned,
            partition.Place(Mib - 0x8000, Mib + 0x8000, pinned, retired, out _));
        Assert.Equal(before, Layout(partition));
        Assert.Equal(version, partition.Version);
        Assert.Empty(retired);

        Assert.Equal(MetalWindowPartition.Placement.Moved,
            partition.Place(Mib - 0x8000, Mib + 0x8000, None, retired, out _));
    }

    // Idle windows are cut back to one per granule; a window used since the idle serial,
    // and the edges it has with its idle neighbours, stay.
    [Fact]
    public void IdleWindowsAreCutBackToGranules()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        partition.Place(Mib - 0x8000, Mib + 0x8000, None, retired, out var busy);
        partition.Place(5 * Mib - 0x8000, 5 * Mib + 0x8000, None, retired, out var idle);
        busy.LastUsedSerial = 100;
        idle.LastUsedSerial = 10;
        retired.Clear();

        Assert.True(partition.Normalize(idleSerial: 50, None, retired));
        Assert.Contains(busy, partition.Windows);
        Assert.DoesNotContain(idle, partition.Windows);
        Assert.Equal(
            [(0, Mib + 0x8000), (Mib + 0x8000, 2 * Mib), (2 * Mib, 3 * Mib), (3 * Mib, 4 * Mib),
             (4 * Mib, 5 * Mib), (5 * Mib, 6 * Mib), (6 * Mib, 7 * Mib), (7 * Mib, 8 * Mib)],
            Layout(partition));
        Assert.False(partition.Normalize(idleSerial: 50, None, retired));

        var pinned = new MetalWindowSet();
        pinned.Add(busy.Id);
        Assert.False(partition.Normalize(idleSerial: 200, pinned, retired));
        Assert.True(partition.Normalize(idleSerial: 200, None, retired));
        Assert.Equal(Enumerable.Range(0, 8).Select(index => ((ulong)index * Mib, (ulong)(index + 1) * Mib)).ToArray(),
            Layout(partition));
    }

    [Fact]
    public void ADeadStretchIsCutOutAtItsEndsAndJoinedAgain()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        var whole = Layout(partition);
        var beside = partition.At(3 * Mib);
        partition.At(2 * Mib).LastUsedSerial = 7;
        (ulong Start, ulong End)[] dead = [(2 * Mib + 0x40000, 2 * Mib + 0xC0000)];

        Assert.True(partition.Relay(2 * Mib, 3 * Mib, dead, None, retired, out var replaced));
        Assert.Equal(1, replaced);
        Assert.Equal(2 * Mib, Assert.Single(retired).Start);
        Assert.Equal(
            [(2 * Mib, 2 * Mib + 0x40000, false), (2 * Mib + 0x40000, 2 * Mib + 0xC0000, true), (2 * Mib + 0xC0000, 3 * Mib, false)],
            partition.Windows.Where(window => window.Start >= 2 * Mib && window.End <= 3 * Mib)
                .Select(window => (window.Start, window.End, window.Dead)));
        Assert.Same(beside, partition.At(3 * Mib));
        // In use as the window was, so not taken for idle; the dead piece is not in use.
        Assert.Equal(7UL, partition.At(2 * Mib).LastUsedSerial);
        Assert.Equal(0UL, partition.At(2 * Mib + 0x40000).LastUsedSerial);

        var version = partition.Version;
        Assert.False(partition.Relay(2 * Mib, 3 * Mib, dead, None, retired, out _));
        Assert.Equal(version, partition.Version);

        // The first half is mapped again: only the pieces on that side change.
        var after = partition.At(3 * Mib - 1);
        Assert.True(partition.Relay(2 * Mib, 3 * Mib, [(2 * Mib + 0x80000, 2 * Mib + 0xC0000)], None, retired, out _));
        Assert.Same(after, partition.At(3 * Mib - 1));
        Assert.Equal(2 * Mib + 0x80000, partition.At(2 * Mib).End);

        Assert.True(partition.Relay(2 * Mib, 3 * Mib, [], None, retired, out _));
        Assert.Equal(whole, Layout(partition));
        Assert.DoesNotContain(partition.Windows, window => window.Dead);
    }

    [Fact]
    public void APinnedWindowIsNotCutAgain()
    {
        var partition = Partition();
        var retired = new List<MetalWindowPartition.Window>();
        var pinned = new MetalWindowSet();
        pinned.Add(partition.At(Mib).Id);
        var before = partition.Windows.ToArray();
        var ids = partition.IdLimit;

        Assert.False(partition.Relay(Mib, 2 * Mib, [(Mib + 0x40000, Mib + 0xC0000)], pinned, retired, out _));
        Assert.Equal(before, partition.Windows);
        Assert.Equal(ids, partition.IdLimit);
        Assert.Empty(retired);
    }

    // Any mix of moved cuts, dead stretches and stretches that come back: the windows cover the backing without a gap or an
    // overlap, a dead stretch shares no window with anything else, what did not change kept its window, and what is retired is
    // what went.
    [Fact]
    public void RelaysKeepTheWindowsAPartitionOfTheBacking()
    {
        const ulong chunk = 0x10000;
        const int chunks = 8 * 16;
        var random = new Random(20261228);
        for (var round = 0; round < 200; round++)
        {
            var partition = Partition();
            var dead = new bool[chunks];
            for (var step = 0; step < 30; step++)
            {
                var retired = new List<MetalWindowPartition.Window>();
                var before = partition.Windows.ToArray();
                if (random.Next(3) == 0)
                {
                    var from = (ulong)random.Next(chunks - 8) * chunk + (Page * (ulong)random.Next(4));
                    partition.Place(from, from + chunk * (ulong)random.Next(1, 8), None, retired, out _);
                }
                else
                {
                    var from = random.Next(chunks);
                    var value = random.Next(2) == 0;
                    for (var index = from; index < Math.Min(chunks, from + random.Next(1, 24)); index++) dead[index] = value;
                    var stretches = new List<(ulong Start, ulong End)>();
                    for (var index = 0; index < chunks; index++)
                    {
                        if (!dead[index]) continue;
                        var first = index;
                        while (index < chunks && dead[index]) index++;
                        stretches.Add(((ulong)first * chunk, (ulong)index * chunk));
                    }

                    for (var granule = 0UL; granule < 8; granule++)
                    {
                        partition.Relay(granule * Mib, (granule + 1) * Mib, stretches, None, retired, out _);
                    }

                    foreach (var window in partition.Windows)
                    {
                        // Nothing grows by it: a window fits in a granule or lies in one that was there.
                        Assert.True(window.Size <= Mib || before.Any(old => old.Start <= window.Start && old.End >= window.End),
                            $"0x{window.Start:X}..0x{window.End:X}");
                        var inside = Enumerable.Range((int)(window.Start / chunk), (int)((window.End - 1) / chunk - window.Start / chunk) + 1)
                            .Select(index => dead[index]).Distinct().ToArray();
                        Assert.Equal([window.Dead], inside);
                    }

                    var version = partition.Version;
                    for (var granule = 0UL; granule < 8; granule++)
                    {
                        Assert.False(partition.Relay(granule * Mib, (granule + 1) * Mib, stretches, None, retired, out _));
                    }

                    Assert.Equal(version, partition.Version);
                }

                var at = 0UL;
                foreach (var window in partition.Windows)
                {
                    Assert.Equal(at, window.Start);
                    Assert.True(window.End > window.Start && window.Start % Page == 0);
                    Assert.Same(window, partition.ById(window.Id));
                    Assert.False(window.Retired);
                    at = window.End;
                }

                Assert.Equal(8 * Mib, at);
                Assert.Equal(partition.Windows.Count, partition.Windows.Select(window => window.Id).Distinct().Count());
                Assert.All(before, window => Assert.Equal(!partition.Windows.Contains(window), retired.Contains(window)));
                Assert.All(retired, window => Assert.True(window.Retired));
            }
        }
    }
}
