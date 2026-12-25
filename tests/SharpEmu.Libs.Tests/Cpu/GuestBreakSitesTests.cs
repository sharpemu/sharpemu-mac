// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Core.Cpu.Native;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed class GuestBreakSitesTests
{
    private const ulong Helper = 0x8_000B_1677;
    private const ulong Caller = 0x8_0012_3456;

    private readonly GuestBreakSites _sites = new();

    private static long At(double seconds) => (long)(seconds * Stopwatch.Frequency) + 1;

    [Fact]
    public void ABreakThatRepeatsAtOnceIsStuckAtTheLimitAndStaysStuck()
    {
        for (var trap = 1; trap < GuestBreakSites.MaxTrapsPerWindow; trap++)
        {
            Assert.False(_sites.Record(Helper, Caller, At(trap * 0.0001)).Stuck);
        }

        var last = _sites.Record(Helper, Caller, At(0.5));
        Assert.True(last.Stuck);
        Assert.Equal(GuestBreakSites.MaxTrapsPerWindow, last.Count);
        Assert.True(_sites.Record(Helper, Caller, At(3600)).Stuck);
    }

    // One failed check per frame at 60 fps for ten minutes: the game still runs.
    [Fact]
    public void ABreakOnceAFrameIsNeverStuck()
    {
        for (var frame = 0; frame < 36_000; frame++)
        {
            var trap = _sites.Record(Helper, Caller, At(frame / 60.0));
            Assert.False(trap.Stuck);
            Assert.Equal(frame + 1, trap.Count);
        }
    }

    // All asserts of a game run one helper: each check counts for itself.
    [Fact]
    public void ChecksThatShareAnAssertHelperAreCountedApart()
    {
        for (var check = 0UL; check < 8; check++)
        {
            for (var trap = 1; trap < GuestBreakSites.MaxTrapsPerWindow; trap++)
            {
                var result = _sites.Record(Helper, Caller + check * 0x10, At(1));
                Assert.False(result.Stuck);
                Assert.Equal((int)check + 1, result.SiteNumber);
            }
        }
    }

    [Fact]
    public void CallersThatNeverRepeatStillReachTheLimit()
    {
        var stuck = false;
        for (var trap = 0UL; trap < GuestBreakSites.MaxSites + GuestBreakSites.MaxTrapsPerWindow && !stuck; trap++)
        {
            stuck = _sites.Record(Helper, 0x7_0000_0000 + trap * 8, At(1)).Stuck;
        }

        Assert.True(stuck);
    }

    [Fact]
    public void FailedImports_KeepTheNewestAndCountTheSameCallOnce()
    {
        var log = new FailedImportLog();
        log.Record("first", -1, 0x100, 1, 2, 3, 4, 5, 6);
        for (var poll = 0UL; poll < 1000; poll++)
        {
            log.Record("poll", -2, 0x200, poll, 0, 0, 0, 0, 0);
        }

        var entries = log.Snapshot();
        Assert.Equal(["first", "poll"], entries.Select(entry => entry.Nid));
        Assert.Equal(1, entries[0].Count);
        Assert.Equal((1UL, 2UL, 3UL, 4UL, 5UL, 6UL), (entries[0].Rdi, entries[0].Rsi, entries[0].Rdx, entries[0].Rcx, entries[0].R8, entries[0].R9));
        Assert.Equal(1000, entries[1].Count);
        Assert.Equal(999UL, entries[1].Rdi);

        // The same function with another result or from another place is another entry.
        log.Record("poll", -3, 0x200, 0, 0, 0, 0, 0, 0);
        log.Record("poll", -2, 0x300, 0, 0, 0, 0, 0, 0);
        Assert.Equal(4, log.Snapshot().Length);
    }

    [Fact]
    public void FailedImports_DropTheOldestWhenFull()
    {
        var log = new FailedImportLog();
        for (var call = 0; call < FailedImportLog.Capacity + 5; call++)
        {
            log.Record($"import {call}", -1, (ulong)call, 0, 0, 0, 0, 0, 0);
        }

        var entries = log.Snapshot();
        Assert.Equal(Enumerable.Range(5, FailedImportLog.Capacity).Select(call => $"import {call}"), entries.Select(entry => entry.Nid));
        Assert.Equal(["import 35", "import 36"], log.Snapshot(2).Select(entry => entry.Nid));
        log.Clear();
        Assert.Empty(log.Snapshot());
    }
}
