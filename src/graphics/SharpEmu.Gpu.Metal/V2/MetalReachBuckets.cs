// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The union of many ranges with the gaps up to <see cref="GapBytes"/> bridged, without sorting the ranges: a table of one
/// title describes some 30,000 buffers, and sorting them took two thirds of each build of its reach
/// (MetalRenderHost.ReachOfTable).
/// Ranges that start in one stretch of <see cref="GapBytes"/> bytes always come out joined, as each starts less than that
/// behind the first one's start. So the first start and the last end of each stretch are all that has to be kept, and only
/// the stretches are sorted, a thousand or two.
/// </summary>
internal sealed class MetalReachBuckets
{
    private const int GapBits = 20;

    /// <summary>A range that starts at most this far behind the end of the ones before it is joined to them.</summary>
    internal const ulong GapBytes = 1UL << GapBits;

    // Open addressing by the stretch's number + 1 (0: free); the capacity is a power of two, at most half of it used.
    private ulong[] _stretches = new ulong[4096];
    private (ulong Start, ulong End)[] _extents = new (ulong, ulong)[4096];
    private int[] _used = new int[2048];
    private int _count;

    /// <summary>Adds [start, end), which must not be empty.</summary>
    public void Add(ulong start, ulong end)
    {
        var stretch = (start >> GapBits) + 1;
        var at = Find(_stretches, stretch);
        if (_stretches[at] == stretch)
        {
            ref var extent = ref _extents[at];
            extent = (Math.Min(extent.Start, start), Math.Max(extent.End, end));
            return;
        }

        if (_count == _used.Length)
        {
            Grow();
            at = Find(_stretches, stretch);
        }

        _stretches[at] = stretch;
        _extents[at] = (start, end);
        _used[_count++] = at;
    }

    /// <summary>The joined ranges in address order; forgets everything added.</summary>
    public List<(ulong Start, ulong End)> Take()
    {
        var extents = new (ulong Start, ulong End)[_count];
        for (var index = 0; index < _count; index++)
        {
            extents[index] = _extents[_used[index]];
            _stretches[_used[index]] = 0;
        }

        _count = 0;
        Array.Sort(extents, static (left, right) => left.Start.CompareTo(right.Start));
        var joined = new List<(ulong Start, ulong End)>();
        foreach (var extent in extents)
        {
            if (joined.Count != 0 && extent.Start - Math.Min(joined[^1].End, extent.Start) <= GapBytes)
            {
                joined[^1] = (joined[^1].Start, Math.Max(joined[^1].End, extent.End));
            }
            else
            {
                joined.Add(extent);
            }
        }

        return joined;
    }

    private static int Find(ulong[] stretches, ulong stretch)
    {
        var mask = stretches.Length - 1;
        var at = (int)(stretch * 0x9E37_79B9_7F4A_7C15ul >> (64 - BitOperations.Log2((uint)stretches.Length)));
        while (stretches[at] != 0 && stretches[at] != stretch)
        {
            at = (at + 1) & mask;
        }

        return at;
    }

    private void Grow()
    {
        var (stretches, extents) = (new ulong[_stretches.Length * 2], new (ulong, ulong)[_stretches.Length * 2]);
        var used = new int[_used.Length * 2];
        for (var index = 0; index < _count; index++)
        {
            var from = _used[index];
            var to = Find(stretches, _stretches[from]);
            (stretches[to], extents[to], used[index]) = (_stretches[from], _extents[from], to);
        }

        (_stretches, _extents, _used) = (stretches, extents, used);
    }
}
