// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>Which reached granules are worth keeping resident (<see cref="MetalReachTrim"/>), without a device.</summary>
public sealed class MetalReachTrimTests
{
    private const long Fresh = MetalReachTrim.FreshMilliseconds;
    private static readonly MetalWindowSet None = new();

    private readonly MetalReachTrim _trim = new(256);
    private ulong _serial;

    private static MetalWindowSet Set(params int[] ids)
    {
        var set = new MetalWindowSet();
        foreach (var id in ids)
        {
            set.Add(id);
        }

        return set;
    }

    private static int[] Ids(MetalWindowSet set)
    {
        var ids = new List<int>();
        foreach (var id in set)
        {
            ids.Add(id);
        }

        return [.. ids];
    }

    private int[] Settle(long now, MetalWindowSet reached, MetalWindowSet? remapped = null)
    {
        _trim.Settle(reached, remapped ?? None, ++_serial, now);
        return Ids(_trim.Wanted);
    }

    // The report of a lookup made by submissions that all follow the last change.
    private bool Hit(int granule)
    {
        _ = _trim.Reported(granule, _serial, out var missed);
        return missed;
    }

    [Fact]
    public void WhatNothingTouchesIsLetGoAndWhatWasTouchedStays()
    {
        var reached = Set(1, 70, 200);
        Assert.Equal([1, 70, 200], Settle(0, reached));
        Assert.False(Hit(70));
        Assert.Equal([1, 70, 200], Settle(Fresh - 1, reached));
        Assert.Equal([70], Settle(Fresh + MetalReachTrim.ExpiryMilliseconds, reached));
        Assert.Equal([70], Settle(1000 * Fresh, reached));
        Assert.Equal(0, _trim.Missed);
    }

    [Fact]
    public void ALookupInWhatWasLetGoIsAMissAndBringsItBackForGood()
    {
        var reached = Set(1, 2);
        Settle(0, reached);
        Assert.Empty(Settle(2 * Fresh, reached));
        Assert.True(Hit(2));
        Assert.Equal(1, _trim.Missed);
        Assert.Equal([2], Settle(2 * Fresh, reached));
        // Reported again by submissions that were on their way: the same one.
        Assert.False(_trim.Reported(2, _serial, out var missed) || missed);
        Assert.Equal([2], Settle(9 * Fresh, reached));
        Assert.Equal(1, _trim.Missed);
    }

    [Fact]
    public void AnEvaluatedRangeBringsItsGranulesBackBeforeTheyAreRead()
    {
        var reached = Set(1, 2, 3);
        Settle(0, reached);
        Assert.Empty(Settle(2 * Fresh, reached));
        _trim.Refresh(Set(3), MetalReachTrim.Reason.Planned);
        Assert.Equal([3], Settle(2 * Fresh, reached));
        // Its first lookup may be this submission's or one before it: not called a miss, nor a hit.
        Assert.True(_trim.Reported(3, _serial - 3, out var missed));
        Assert.False(missed);
        Assert.Equal((0L, 1L), (_trim.Missed, _trim.Unsure));
        Assert.Equal([3], Settle(9 * Fresh, reached));
    }

    [Fact]
    public void ARangeNamedAgainAndAgainStaysAndGoesOnceNothingNamesIt()
    {
        var reached = Set(5);
        Settle(0, reached);
        for (var now = Fresh / 2; now < 5 * Fresh; now += Fresh / 2)
        {
            _trim.Refresh(reached, MetalReachTrim.Reason.Planned);
            Assert.Equal([5], Settle(now, reached));
        }

        Assert.Empty(Settle(7 * Fresh, reached));
    }

    [Fact]
    public void AMappingInAGranuleMakesItWantedAgain()
    {
        var reached = Set(1, 2);
        Settle(0, reached);
        Assert.Empty(Settle(2 * Fresh, reached));
        Assert.Equal([2], Settle(2 * Fresh, reached, Set(2)));
        Assert.False(Hit(2));
        // First mapped, or first reached, long after the others.
        Assert.Equal([2, 4], Settle(4 * Fresh, Set(1, 2, 4)));
        Assert.Contains("remapped:1", _trim.Describe(1 << 25));
        Assert.Equal(0, _trim.Missed);
    }

    [Fact]
    public void WhatIsUnmappedIsForgottenAndStartsAgain()
    {
        Settle(0, Set(1, 2));
        Assert.False(Hit(1));
        Assert.Equal([2], Settle(1, Set(2)));
        // A late report of the old mapping says nothing about the next one.
        Assert.False(_trim.Reported(1, 0, out var missed) || missed);
        Assert.Equal([1, 2], Settle(2, Set(1, 2)));
        Assert.Empty(Settle(3 * Fresh, Set(1, 2)));
        Assert.True(Hit(1));
    }

    [Fact]
    public void OnlyAChangeIsReported()
    {
        var reached = Set(1, 2);
        Assert.True(_trim.Settle(reached, None, 1, 0));
        Assert.False(_trim.Settle(reached, None, 2, 1));
        Assert.False(Hit(1));
        Assert.False(_trim.Settle(reached, None, 3, 2));
        Assert.True(_trim.Settle(reached, None, 4, 2 * Fresh));
        Assert.False(_trim.Settle(reached, None, 5, 2 * Fresh + 1));
    }

    [Fact]
    public void AGranuleOutsideTheBackingIsIgnored()
    {
        Settle(0, Set(1));
        Assert.False(_trim.Reported(4000, 0, out var missed) || missed);
        _trim.Refresh(Set(4000), MetalReachTrim.Reason.Planned);
        Assert.Equal([1], Settle(1, Set(1)));
    }
}
