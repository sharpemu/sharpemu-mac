// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The granule index the device-address resolver reads after the range table. For each
/// granule of guest pages it holds the half-open window [low, high) of table entries that
/// can decide the binary search for a page inside it, so the shader searches a handful of
/// entries instead of the whole table. Layout, in dwords, right after the entries:
/// <c>shift, granuleCount, baseGranuleLow, baseGranuleHigh</c>, then per granule
/// <c>low, high</c>. The table's entry-count word carries <see cref="IndexedFlag"/> when this
/// index is present; keep this layout in step with resource_prelude.msl.
/// </summary>
internal static class MetalDeviceAddressIndex
{
    internal const uint IndexedFlag = 0x8000_0000u;
    internal const int HeaderDwords = 4;
    internal const int MinGranuleShift = 12; // 4096 pages of 16 KiB = 64 MiB
    internal const int MaxGranules = 8192;

    // SHARPEMU_METAL_V2_DA_INDEX_GRANULES=<n> (up to MaxConfiguredGranules): how many granules the index may have. The
    // shader reads the granule size from the index, so no shader changes. More granules leave fewer entries to search in
    // each, and make every submission's copy of the table that much larger (8 bytes a granule).
    internal const int MaxConfiguredGranules = 1 << 18;

    internal static int ConfiguredGranules { get; } =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_INDEX_GRANULES"), out var granules)
            ? Math.Clamp(granules, 1, MaxConfiguredGranules) : MaxGranules;

    /// <summary>Builds the index for entries sorted by first page, or an empty array when
    /// there are none.</summary>
    internal static uint[] Build(IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules = MaxGranules) =>
        Build(entries is List<(ulong FirstPage, ulong PageCount, ulong Base)> list
            ? System.Runtime.InteropServices.CollectionsMarshal.AsSpan(list) : [.. entries], maxGranules, []);

    /// <summary>The index of these entries, written into <paramref name="held"/>, the
    /// words of an earlier index nobody reads any more, when it has the length the new one needs.</summary>
    internal static uint[] Build(ReadOnlySpan<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules, uint[] held)
    {
        if (entries.Length == 0)
        {
            return [];
        }

        var firstPage = entries[0].FirstPage;
        var lastPage = entries[^1].FirstPage;
        // A finer index than the default one may also have smaller granules.
        var shift = maxGranules > MaxGranules ? 0 : MinGranuleShift;
        while (((lastPage >> shift) - (firstPage >> shift) + 1) > (ulong)maxGranules)
        {
            shift++;
        }

        var baseGranule = firstPage >> shift;
        var count = (int)((lastPage >> shift) - baseGranule + 1);
        var words = held.Length == HeaderDwords + count * 2 ? held : new uint[HeaderDwords + count * 2];
        words[0] = (uint)shift;
        words[1] = (uint)count;
        words[2] = (uint)baseGranule;
        words[3] = (uint)(baseGranule >> 32);

        // low(g): entries with FirstPage <= start of g. high(g): entries with FirstPage < start of g + 1.
        var lowCursor = 0;
        var highCursor = 0;
        for (var granule = 0; granule < count; granule++)
        {
            var start = (baseGranule + (ulong)granule) << shift;
            var next = start + (1UL << shift);
            while (lowCursor < entries.Length && entries[lowCursor].FirstPage <= start)
            {
                lowCursor++;
            }

            while (highCursor < entries.Length && entries[highCursor].FirstPage < next)
            {
                highCursor++;
            }

            words[HeaderDwords + granule * 2] = (uint)lowCursor;
            words[HeaderDwords + granule * 2 + 1] = (uint)highCursor;
        }

        return words;
    }

    /// <summary>
    /// What a lookup of each page costs through an index of at most <paramref name="maxGranules"/> granules: the entries it
    /// has to choose from, and the entries the shader's search reads for that, each a load that waits for the one before.
    /// </summary>
    internal static string DescribeWalks(
        IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> entries, IReadOnlyCollection<ulong> pages, int maxGranules)
    {
        var index = Build(entries, maxGranules);
        if (index.Length == 0 || pages.Count == 0)
        {
            return "none";
        }

        var steps = new List<int>(pages.Count);
        var widths = new List<uint>(pages.Count);
        foreach (var page in pages)
        {
            var granule = (page >> (int)index[0]) - (((ulong)index[3] << 32) | index[2]);
            var width = granule < index[1]
                ? index[HeaderDwords + ((int)granule * 2) + 1] - index[HeaderDwords + ((int)granule * 2)] : (uint)entries.Count;
            widths.Add(width);
            steps.Add(width == 0 ? 0 : BitOperations.Log2(width) + 1);
        }

        steps.Sort();
        widths.Sort();
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"(granules={index[1]} granule_pages={1UL << (int)index[0]} index_kb={index.Length * sizeof(uint) / 1024} " +
            $"steps_mean={steps.Average():F1} steps_p90={steps[steps.Count * 9 / 10]} steps_max={steps[^1]} " +
            $"entries_p50={widths[widths.Count / 2]} entries_p90={widths[widths.Count * 9 / 10]} entries_max={widths[^1]})");
    }

    /// <summary>Reference of what the shader does: the upper bound of <paramref name="page"/>
    /// over the entries' first pages, found through the index. Used by tests.</summary>
    internal static int UpperBound(
        IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> entries, uint[] index, ulong page)
    {
        var low = 0;
        var high = entries.Count;
        if (index.Length != 0)
        {
            var granule = (page >> (int)index[0]) - (((ulong)index[3] << 32) | index[2]);
            if (granule < index[1])
            {
                low = (int)index[HeaderDwords + (int)granule * 2];
                high = (int)index[HeaderDwords + (int)granule * 2 + 1];
            }
        }

        while (low < high)
        {
            var middle = low + ((high - low) >> 1);
            if (entries[middle].FirstPage <= page)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low;
    }
}
