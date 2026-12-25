// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed class UnresolvedImportLogTests
{
    private const string Access = "8vE6Z6VEYyk";
    private const string Unknown = "AAAAAAAAAAA";

    [Fact]
    public void NamesTheSymbolFromTheCatalog()
    {
        Assert.Equal("access", UnresolvedImportLog.Describe(Access));
        Assert.Equal("?", UnresolvedImportLog.Describe(Unknown));
        new UnresolvedImportLog().Record(Access, out _, out var error);
        Assert.Equal("Missing HLE export for NID: 8vE6Z6VEYyk (access)", error);
    }

    [Fact]
    public void ARepeatedCallIsLoggedThreeTimesAndThenAtPowersOfTen()
    {
        var log = new UnresolvedImportLog();
        List<long> logged = [];
        for (var index = 0; index < 25_000; index++)
        {
            if (log.Record(Access, out var call, out _))
            {
                logged.Add(call);
            }
        }

        Assert.Equal([1, 2, 3, 10, 100, 1_000, 10_000], logged);

        // Another import has its own count.
        Assert.True(log.Record(Unknown, out var first, out _));
        Assert.Equal(1, first);
    }

    [Fact]
    public void TheSummaryHasTheTotalOfEveryImportTheMostCalledFirst()
    {
        var log = new UnresolvedImportLog();
        Assert.Null(log.Summarize());
        log.Record(Unknown, out _, out _);
        for (var index = 0; index < 4_210; index++)
        {
            log.Record(Access, out _, out _);
        }

        Assert.Equal(
            "Unresolved imports called in this run: 2. access (8vE6Z6VEYyk) x4210; ? (AAAAAAAAAAA) x1",
            log.Summarize());

        log.Clear();
        Assert.Null(log.Summarize());
    }

    [Fact]
    public void TheSummaryOfVeryManyImportsIsCut()
    {
        var log = new UnresolvedImportLog();
        for (var index = 0; index < 43; index++)
        {
            log.Record($"id{index:D2}", out _, out _);
        }

        var summary = log.Summarize();
        Assert.Contains("this run: 43.", summary);
        Assert.Contains("(id39) x1;", summary);
        Assert.DoesNotContain("(id40)", summary);
        Assert.EndsWith(" and 3 more", summary);
    }

    // A stopped run says it when it is told to stop, because it may never return; the return does not repeat it.
    [Fact]
    public void TheSummaryIsTakenOnceForEachRun()
    {
        var log = new UnresolvedImportLog();
        log.Record("first", out _, out _);
        Assert.NotNull(log.TakeSummary());
        Assert.Null(log.TakeSummary());

        log.Clear();
        log.Record("second", out _, out _);
        Assert.Contains("second", log.TakeSummary());
    }
}
