// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Where a store with no evaluated range can still land: sorted, disjoint byte ranges of guest memory. A program whose
/// device-descriptor stores take their V#s from a record table can store only into the buffers the table's records
/// describe; their union is its reach (MetalRenderHost.RecordTableReach.cs). Immutable, so the write records share one
/// instance across the dispatches that use the same table.
/// </summary>
internal sealed class MetalWriteReach
{
    private readonly ulong[] _starts;
    private readonly ulong[] _ends;

    /// <summary>The ranges, which need not be sorted or disjoint; empty ranges are dropped.</summary>
    public MetalWriteReach(IEnumerable<(ulong Start, ulong End)> ranges)
    {
        var sorted = ranges.Where(static range => range.End > range.Start).OrderBy(static range => range.Start).ToList();
        var starts = new List<ulong>(sorted.Count);
        var ends = new List<ulong>(sorted.Count);
        foreach (var (start, end) in sorted)
        {
            if (ends.Count != 0 && start <= ends[^1])
            {
                ends[^1] = Math.Max(ends[^1], end);
                continue;
            }

            starts.Add(start);
            ends.Add(end);
        }

        _starts = [.. starts];
        _ends = [.. ends];
        Bytes = _starts.Select((start, index) => _ends[index] - start).Aggregate(0UL, static (sum, size) => sum + size);
    }

    public int Count => _starts.Length;

    /// <summary>The ranges, sorted and disjoint.</summary>
    public IEnumerable<(ulong Start, ulong End)> Ranges => _starts.Select((start, index) => (start, _ends[index]));

    public ulong Bytes { get; }

    /// <summary>Whether any byte of [start, end) lies in the reach.</summary>
    public bool Overlaps(ulong start, ulong end)
    {
        if (end <= start || _starts.Length == 0)
        {
            return false;
        }

        // The last range starting before end is the only one that can overlap: the ranges are disjoint and sorted.
        int low = 0, high = _starts.Length;
        while (low < high)
        {
            var middle = (low + high) >> 1;
            if (_starts[middle] < end)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low > 0 && _ends[low - 1] > start;
    }
}
