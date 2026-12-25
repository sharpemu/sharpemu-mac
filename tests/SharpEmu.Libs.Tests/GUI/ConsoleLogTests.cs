// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Avalonia.Media;
using SharpEmu.GUI;
using Xunit;

namespace SharpEmu.Libs.Tests.GUI;

public sealed class ConsoleLogTests
{
    private const int Kept = ConsoleLog.HeadLines + ConsoleLog.TailLines;

    private readonly ConsoleLog _log = new(static () => Brushes.Orange);

    private static LogLine Line(int number) => new($"line {number}{(number % 7 == 0 ? " save" : string.Empty)}", Brushes.White);

    private void Add(int first, int count) => _log.AddRange([.. Enumerable.Range(first, count).Select(Line)]);

    private string[] Texts => [.. _log.Visible.Select(line => line.Text)];

    private static string Gap(int dropped) =>
        FormattableString.Invariant($"[LOG] {dropped:N0} lines are left out here: the console keeps the first 1,000 and the last 3,000.");

    private static string[] Expected(int total, Func<int, bool>? visible = null)
    {
        visible ??= static _ => true;
        IEnumerable<string> Range(int first, int count) => Enumerable.Range(first, count).Where(visible).Select(number => Line(number).Text);
        return total <= Kept
            ? [.. Range(0, total)]
            : [.. Range(0, ConsoleLog.HeadLines), Gap(total - Kept), .. Range(total - ConsoleLog.TailLines, ConsoleLog.TailLines)];
    }

    [Theory]
    [InlineData(1)]
    [InlineData(499)]
    [InlineData(500)]
    [InlineData(20_000)] // one batch that is longer than everything the console keeps
    public void KeepsTheFirstAndTheLastLinesAndSaysHowManyAreMissing(int batch)
    {
        var total = 0;
        while (total < Kept)
        {
            var count = Math.Min(batch, Kept - total);
            Add(total, count);
            total += count;
        }

        Assert.Equal(Expected(Kept), Texts);

        for (var added = 0; added < 3; added++)
        {
            Add(total, batch);
            total += batch;
            Assert.Equal(Expected(total), Texts);
        }

        Assert.Equal(Kept + 1, _log.Visible.Count);
    }

    [Fact]
    public void OneBatchFillsHeadAndTail()
    {
        Add(0, 9000);
        Assert.Equal(Expected(9000), Texts);
    }

    [Fact]
    public void ASearchShowsTheMatchingKeptLinesAndTheGap()
    {
        static bool Save(int number) => number % 7 == 0;
        _log.SetFilter("SAVE");
        for (var total = 0; total < 12_000; total += 500)
        {
            Add(total, 500);
            Assert.Equal(Expected(total + 500, Save), Texts);
        }

        _log.SetFilter("  ");
        Assert.Equal(Expected(12_000), Texts);
        _log.SetFilter("save");
        Assert.Equal(Expected(12_000, Save), Texts);
        _log.SetFilter("no line has this");
        Assert.Equal([Gap(12_000 - Kept)], Texts);
        Add(12_000, 500);
        Assert.Equal([Gap(12_500 - Kept)], Texts);
    }

    [Fact]
    public void ClearStartsANewLog()
    {
        Add(0, 9000);
        _log.Clear();
        Assert.Empty(_log.Visible);
        Add(0, 4100);
        Assert.Equal(Expected(4100), Texts);
    }
}
