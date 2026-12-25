// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.GUI;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

public sealed class LogLineFolderTests
{
    private const string Assert1034 = "[DEBUG][PRINF] card.cpp(1034):Assertion Failed!!";

    private readonly LogLineFolder _folder = new();
    private readonly List<string> _out = [];
    private long _now;

    private void Add(string line) => _folder.Add(line, _now, _out.Add);

    [Fact]
    public void AMillionEqualLinesBecomeAFew()
    {
        Add("before");
        for (var i = 0; i < 1_000_000; i++)
        {
            Add(Assert1034);
        }

        Add("after");
        _folder.EndAllRuns(_out.Add);

        Assert.Equal(
        [
            "before", Assert1034, Assert1034, Assert1034,
            $"[LOG] Repeated 10 times so far: {Assert1034}",
            $"[LOG] Repeated 100 times so far: {Assert1034}",
            $"[LOG] Repeated 1,000 times so far: {Assert1034}",
            $"[LOG] Repeated 10,000 times so far: {Assert1034}",
            $"[LOG] Repeated 100,000 times so far: {Assert1034}",
            $"[LOG] Repeated 1,000,000 times so far: {Assert1034}",
            "after",
        ], _out);
    }

    // The flood of the report: the assert, now and then a trace line with a new number, and a second line that repeats.
    [Fact]
    public void LinesInBetweenDoNotEndARun()
    {
        const string other = "[LOADER][TRACE] recovered";
        for (var i = 0; i < 50_000; i++)
        {
            Add(Assert1034);
            Add(other);
            if (i % 1024 == 0)
            {
                Add($"posix-signal#{i}");
            }
        }

        _folder.EndAllRuns(_out.Add);

        Assert.Equal(3, _out.Count(line => line == Assert1034));
        Assert.Equal(3, _out.Count(line => line == other));
        Assert.Equal(49, _out.Count(line => line.StartsWith("posix-signal#", StringComparison.Ordinal)));
        Assert.Contains($"[LOG] Repeated 50,000 times: {Assert1034}", _out);
        Assert.Contains($"[LOG] Repeated 50,000 times: {other}", _out);
        Assert.True(_out.Count < 80, $"{_out.Count} lines");
    }

    [Fact]
    public void ARunEndsWithItsCountOnceTheLineStaysAway()
    {
        for (var i = 0; i < 7; i++)
        {
            Add("again");
        }

        for (var i = 0; i <= LogLineFolder.WindowLines; i++)
        {
            Add($"line {i}");
        }

        Add("again");

        Assert.Equal(3, _out.IndexOf("line 0"));
        Assert.Equal("[LOG] Repeated 7 times: again", _out[^3]);
        Assert.Equal($"line {LogLineFolder.WindowLines}", _out[^2]);
        Assert.Equal("again", _out[^1]);
    }

    [Fact]
    public void AQuietRunIsToldWithoutAnotherLine()
    {
        for (var i = 0; i < 5; i++)
        {
            Add("again");
        }

        Assert.True(_folder.HasHeldLines);
        _folder.EndQuietRuns(LogLineFolder.WindowMilliseconds, _out.Add);
        Assert.Equal(3, _out.Count);
        _folder.EndQuietRuns(LogLineFolder.WindowMilliseconds + 1, _out.Add);
        Assert.Equal(["again", "again", "again", "[LOG] Repeated 5 times: again"], _out);
        Assert.False(_folder.HasHeldLines);
    }

    [Fact]
    public void LinesThatDifferOrComeSlowlyOrAreEmptyStayAsTheyAre()
    {
        var expected = new List<string>();
        for (var i = 0; i < 100; i++)
        {
            _now += LogLineFolder.WindowMilliseconds + 1;
            foreach (var line in new[] { $"frame {i}", "every few seconds", string.Empty, string.Empty })
            {
                Add(line);
                expected.Add(line);
            }
        }

        _folder.EndAllRuns(_out.Add);
        Assert.Equal(expected, _out);
    }

    // The queue has no limit: a drain that took only 500 lines at a time fell behind a flood for good.
    [Fact]
    public void ADrainTakesAFloodFasterThanTheDisplayLimit()
    {
        var pending = new ConcurrentQueue<(string Line, bool IsError)>();
        for (var i = 0; i < 15_000; i++)
        {
            pending.Enqueue((Assert1034, false));
        }

        pending.Enqueue(("last", false));
        var written = new List<string>();

        MainWindow.DrainPendingLogLines(pending, written.Add, _out.Add, 500, _folder);

        Assert.Empty(pending);
        Assert.Equal("last", _out[^1]);
        Assert.Equal(written, _out);
        Assert.Equal(3 + 4 + 1, _out.Count);
    }

    [Fact]
    public void ADrainOfDifferentLinesKeepsTheDisplayLimit()
    {
        var pending = new ConcurrentQueue<(string Line, bool IsError)>();
        for (var i = 0; i < 1200; i++)
        {
            pending.Enqueue(($"line {i}", false));
        }

        MainWindow.DrainPendingLogLines(pending, _ => { }, _out.Add, 500, _folder);

        Assert.Equal(500, _out.Count);
        Assert.Equal(700, pending.Count);
    }
}
