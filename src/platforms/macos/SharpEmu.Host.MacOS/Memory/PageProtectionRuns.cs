// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Host.MacOS;

/// <summary>
/// The pages of a region whose protection is not the region's own, as runs. A title's code is one run of tens of
/// thousands of pages, and the question where it ends is asked on every fault that rewrites guest code: it takes one
/// search here, whatever the length. Neighbouring runs always differ. Not thread-safe.
/// </summary>
internal sealed class PageProtectionRuns(int capacity = 0)
{
    private readonly record struct Run(ulong Start, ulong End, uint Protect);

    // In address order. A run is at least a page, so a capacity of the region's pages is never exceeded.
    private readonly List<Run> _runs = new(capacity);

    public int Count => _runs.Count;

    /// <summary>The run that holds the address: where it ends and its protection.</summary>
    public bool TryFind(ulong address, out ulong end, out uint protect)
    {
        var index = FirstEndingAfter(address);
        if (index == _runs.Count || _runs[index].Start > address)
        {
            (end, protect) = (0, 0);
            return false;
        }

        (_, end, protect) = _runs[index];
        return true;
    }

    /// <summary>Where the first run at or above an address outside every run starts, or the largest address.</summary>
    public ulong NextStart(ulong address)
    {
        var index = FirstEndingAfter(address);
        return index == _runs.Count ? ulong.MaxValue : _runs[index].Start;
    }

    /// <summary>Gives [start, end) a protection of its own, or with null takes it away.</summary>
    public void Set(ulong start, ulong end, uint? protect)
    {
        var first = FirstEndingAfter(start);
        var last = first;
        Run? before = null, after = null, added = null;
        for (; last < _runs.Count && _runs[last].Start < end; last++)
        {
            var run = _runs[last];
            if (run.Start < start)
            {
                before = run with { End = start };
            }

            if (run.End > end)
            {
                after = run with { Start = end };
            }
        }

        if (protect is { } value)
        {
            // What touches it and is protected alike becomes one run with it.
            if (before is null && first > 0 && _runs[first - 1].End == start)
            {
                before = _runs[--first];
            }

            if (after is null && last < _runs.Count && _runs[last].Start == end)
            {
                after = _runs[last++];
            }

            added = new Run(
                before is { } left && left.Protect == value ? left.Start : start,
                after is { } right && right.Protect == value ? right.End : end,
                value);
            before = before?.Protect == value ? null : before;
            after = after?.Protect == value ? null : after;
        }

        _runs.RemoveRange(first, last - first);
        foreach (var run in (ReadOnlySpan<Run?>)[after, added, before])
        {
            if (run is { } kept)
            {
                _runs.Insert(first, kept);
            }
        }
    }

    private int FirstEndingAfter(ulong address)
    {
        var (low, high) = (0, _runs.Count);
        while (low < high)
        {
            var middle = (low + high) / 2;
            (low, high) = _runs[middle].End > address ? (low, middle) : (middle + 1, high);
        }

        return low;
    }
}
