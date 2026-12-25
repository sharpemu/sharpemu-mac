// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Avalonia.Collections;
using Avalonia.Media;

namespace SharpEmu.GUI;

/// <summary>
/// The lines the launcher's console keeps: the first ones, which name the build, the game and its settings and often the
/// first thing that went wrong, and the last ones. What falls out in between is counted by one line in its place.
/// </summary>
internal sealed class ConsoleLog(Func<IBrush> gapBrush)
{
    internal const int HeadLines = 1000;
    internal const int TailLines = 3000;

    private readonly List<LogLine> _lines = [];
    private string _filter = string.Empty;
    private long _dropped;

    // How many of the first HeadLines lines are visible: where the gap begins in Visible.
    private int _visibleHead;

    /// <summary>What the console shows: every kept line, or those that contain the search text.</summary>
    public AvaloniaList<LogLine> Visible { get; } = [];

    public void AddRange(IReadOnlyList<LogLine> lines)
    {
        if (lines.Count == 0)
        {
            return;
        }

        var headRoom = Math.Max(0, HeadLines - _lines.Count);
        _visibleHead += lines.Take(headRoom).Count(IsVisible);
        _lines.AddRange(lines);
        Visible.AddRange(lines.Where(IsVisible));

        var gap = _dropped == 0 ? 0 : 1;
        var overflow = _lines.Count - gap - (HeadLines + TailLines);
        if (overflow <= 0)
        {
            return;
        }

        var visibleOverflow = _lines.Skip(HeadLines + gap).Take(overflow).Count(IsVisible);
        _lines.RemoveRange(HeadLines + gap, overflow);
        if (visibleOverflow != 0)
        {
            Visible.RemoveRange(_visibleHead + gap, visibleOverflow);
        }

        _dropped += overflow;
        var line = new LogLine(
            string.Create(CultureInfo.InvariantCulture,
                $"[LOG] {_dropped:N0} lines are left out here: the console keeps the first {HeadLines:N0} and the last {TailLines:N0}."),
            gapBrush(),
            AlwaysShown: true);
        if (gap == 0)
        {
            _lines.Insert(HeadLines, line);
            Visible.Insert(_visibleHead, line);
        }
        else
        {
            _lines[HeadLines] = line;
            Visible[_visibleHead] = line;
        }
    }

    public void SetFilter(string? text)
    {
        _filter = string.IsNullOrWhiteSpace(text) ? string.Empty : text;
        _visibleHead = _lines.Take(HeadLines).Count(IsVisible);
        Visible.Clear();
        Visible.AddRange(_lines.Where(IsVisible));
    }

    public void Clear()
    {
        _lines.Clear();
        Visible.Clear();
        _dropped = 0;
        _visibleHead = 0;
    }

    private bool IsVisible(LogLine line) => line.Matches(_filter);
}
