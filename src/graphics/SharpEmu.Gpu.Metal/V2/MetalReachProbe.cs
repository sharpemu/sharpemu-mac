// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// SHARPEMU_METAL_V2_DA_REACH_PROBE=&lt;seconds&gt; (diagnostic): how much of the memory that is kept resident for programs reading
/// through pointers they really touch. What is resident does not change. Each period starts with every run of the table
/// flagged, so the first lookup in a granule reports it, as one outside the reach would be; its windows are then no longer
/// flagged until the period ends. One line a period: the memory touched, the part no evaluated range named (what a smaller
/// resident set would have to foresee), the part not touched in the period before, how long the granules that came back
/// had been left alone, and once a minute how much of the table's memory holds only zeros (a sample of its pages).
/// </summary>
internal sealed class MetalReachProbe(double seconds)
{
    private const int SampledPages = 2048;
    private const int PeriodsPerSample = 6;

    private readonly MetalWindowSet _reported = new();
    private readonly MetalWindowSet _planned = new();
    private readonly MetalWindowSet _scratch = new();
    private readonly Dictionary<int, long> _lastTouched = new();
    private readonly long[] _away = new long[6];
    private long _periodStart = Stopwatch.GetTimestamp();
    private long _period;
    private long _submissions;
    private int _unflaggedOf = -1;

    public static MetalReachProbe? FromEnvironment() =>
        double.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_REACH_PROBE"), NumberStyles.Float,
            CultureInfo.InvariantCulture, out var seconds) && seconds > 0 ? new MetalReachProbe(seconds) : null;

    /// <summary>The windows whose runs the table leaves unflagged: those of the granules touched in this period.</summary>
    public MetalWindowSet Unflagged { get; } = new();

    /// <summary>An evaluated range named these granules.</summary>
    public void Planned(MetalWindowSet granules) => _planned.UnionWith(granules);

    /// <summary>A submission settled what it names; called before its table is written.</summary>
    public void Submission(MetalDeviceAddressReach reach, MetalGuestMemory memory, MetalDeviceAddressTable table, MetalWindowSet named)
    {
        reach.Reported ??= _reported;
        _submissions++;
        var elapsed = Stopwatch.GetElapsedTime(_periodStart).TotalSeconds;
        if (elapsed >= seconds)
        {
            Report(memory, table, named, elapsed);
        }

        // The windows of a granule may have been cut again since, so they are looked up at every change and every 64th time.
        var count = _reported.Count;
        if (count != _unflaggedOf || _submissions % 64 == 0)
        {
            _unflaggedOf = count;
            Unflagged.Clear();
            table.AddWindowsOfGranules(_reported, Unflagged);
        }
    }

    private void Report(MetalGuestMemory memory, MetalDeviceAddressTable table, MetalWindowSet named, double elapsed)
    {
        _period++;
        Array.Clear(_away);
        var fresh = 0;
        foreach (var granule in _reported)
        {
            if (!_lastTouched.TryGetValue(granule, out var last))
            {
                fresh++;
            }
            else if (_period - last > 1)
            {
                // Away for 1, 2-3, 4-7, 8-15, 16-31 or more periods.
                _away[Math.Min(System.Numerics.BitOperations.Log2((ulong)(_period - last - 1)), _away.Length - 1)]++;
            }

            _lastTouched[granule] = _period;
        }

        long Recent(int periods) => _lastTouched.Values.LongCount(last => _period - last < periods);
        _scratch.SetDifference(_reported, _planned);
        var granuleMegabytes = memory.GranuleBytes >> 20;
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[METAL-V2][REACH-PROBE] seconds={elapsed:F1} submissions={_submissions} touched_mb={(ulong)_reported.Count * granuleMegabytes} " +
            $"unplanned_only_mb={(ulong)_scratch.Count * granuleMegabytes} planned_mb={(ulong)_planned.Count * granuleMegabytes} " +
            $"touched_3_periods_mb={Recent(3) * (long)granuleMegabytes} touched_6_periods_mb={Recent(6) * (long)granuleMegabytes} " +
            $"touched_12_periods_mb={Recent(12) * (long)granuleMegabytes} touched_ever_mb={_lastTouched.Count * (long)granuleMegabytes} " +
            $"new={fresh} back_after=[{string.Join(',', _away)}] named_mb={memory.WindowSetBytes(named) >> 20} " +
            $"table_mb={table.SpanBytes >> 20}{(_period % PeriodsPerSample == 1 ? DescribeEmptyPages(memory, table) : string.Empty)}"));
        _reported.Clear();
        _planned.Clear();
        _submissions = 0;
        _unflaggedOf = -1;
        _periodStart = Stopwatch.GetTimestamp();
    }

    // Reads the backing's own alias, which no protection of the guest's pages covers.
    private static unsafe string DescribeEmptyPages(MetalGuestMemory memory, MetalDeviceAddressTable table)
    {
        long pages = 0;
        foreach (var entry in table.Entries)
        {
            pages += (long)entry.PageCount;
        }

        if (pages == 0)
        {
            return string.Empty;
        }

        var stride = Math.Max(1, pages / SampledPages);
        long next = Random.Shared.NextInt64(stride), at = 0, sampled = 0, empty = 0;
        foreach (var entry in table.Entries)
        {
            for (; next < at + (long)entry.PageCount; next += stride)
            {
                var address = (entry.FirstPage + (ulong)(next - at)) << DeviceAddressPaging.PageBits;
                if (memory.TryResolveGranuleRun(address, DeviceAddressPaging.PageSize, DeviceAddressPaging.PageSize, out var offset, out _, out _))
                {
                    sampled++;
                    empty += new ReadOnlySpan<byte>((void*)memory.AliasPointer(offset), (int)DeviceAddressPaging.PageSize).IndexOfAnyExcept((byte)0) < 0 ? 1 : 0;
                }
            }

            at += (long)entry.PageCount;
        }

        return string.Create(CultureInfo.InvariantCulture, $" empty_pages={(sampled == 0 ? 0 : 100.0 * empty / sampled):F1}% sampled={sampled}");
    }
}
