// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The worker's waits for pipelines, split by what was waited for: a dispatch's pipeline ("compute"), or a draw's with the
/// reason it was not left out. For each: the waits, their milliseconds, and how many found their compile already begun (asked
/// for more than a millisecond before). Then the longest wait with its programs' hashes. The GPU worker's alone.
/// </summary>
internal sealed class PipelineWaitSplit
{
    private readonly SortedDictionary<string, (long Waits, long Ticks, long Begun)> _causes = new(StringComparer.Ordinal);
    private (string Cause, long Ticks, ulong First, ulong Second) _longest = ("none", 0, 0, 0);

    /// <summary>One wait: how long it lasted, and how long before it its compile was asked for (zero when it was not).</summary>
    public void Add(string cause, long ticks, long askedBefore, ulong first, ulong second)
    {
        var seen = _causes.GetValueOrDefault(cause);
        _causes[cause] = (seen.Waits + 1, seen.Ticks + ticks, seen.Begun + (askedBefore * 1000 > Stopwatch.Frequency ? 1 : 0));
        if (ticks > _longest.Ticks)
        {
            _longest = (cause, ticks, first, second);
        }
    }

    /// <summary>The split since the last call.</summary>
    public string Take()
    {
        if (_causes.Count == 0)
        {
            return string.Empty;
        }

        var text = new StringBuilder();
        foreach (var (cause, (waits, ticks, begun)) in _causes)
        {
            text.Append(CultureInfo.InvariantCulture, $"{cause}:{waits}/{Milliseconds(ticks)}ms/{begun} ");
        }

        text.Append(CultureInfo.InvariantCulture, $"longest:{_longest.Cause}/{Milliseconds(_longest.Ticks)}ms/0x{_longest.First:X16}");
        if (_longest.Second != 0)
        {
            text.Append(CultureInfo.InvariantCulture, $"+0x{_longest.Second:X16}");
        }

        _causes.Clear();
        _longest = ("none", 0, 0, 0);
        return text.ToString();
    }

    private static string Milliseconds(long ticks) => (ticks * 1000.0 / Stopwatch.Frequency).ToString("F1", CultureInfo.InvariantCulture);
}
