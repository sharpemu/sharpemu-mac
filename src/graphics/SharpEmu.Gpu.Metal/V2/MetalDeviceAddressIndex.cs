// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;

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

    /// <summary>One table entry: first page, page count (and flags above <see cref="PageCountMask"/>), base.</summary>
    internal const int EntryBytes = 24;
    internal const ulong PageCountMask = 0xFFFF_FFFFUL;
    internal const int MinGranuleShift = 12; // 4096 pages of 16 KiB = 64 MiB
    internal const int MaxGranules = 8192;

    // SHARPEMU_METAL_V2_DA_INDEX_GRANULES=<n> (up to MaxConfiguredGranules): how many granules the index may have. The
    // shader reads the granule size from the index, so no shader changes. More granules leave fewer entries to search in
    // each, at 8 bytes a granule.
    internal const int MaxConfiguredGranules = 1 << 18;

    private static readonly int? SetGranules =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DA_INDEX_GRANULES"), out var granules)
            ? Math.Clamp(granules, 1, MaxConfiguredGranules) : null;

    /// <summary>The granules of an index every submission copies.</summary>
    internal static int ConfiguredGranules { get; } = SetGranules ?? MaxGranules;

    /// <summary>The granules of an index that is kept (<see cref="MetalDeviceAddressTableVersions"/>).</summary>
    internal static int FineGranules { get; } = SetGranules ?? MaxConfiguredGranules;

    /// <summary>Builds the index for entries sorted by first page, or an empty array when
    /// there are none.</summary>
    internal static uint[] Build(IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules = MaxGranules) =>
        Build(entries is List<(ulong FirstPage, ulong PageCount, ulong Base)> list
            ? CollectionsMarshal.AsSpan(list) : [.. entries], maxGranules, []);

    /// <summary>The index of these entries, written into <paramref name="held"/>, the
    /// words of an earlier index nobody reads any more, when it has the length the new one needs.</summary>
    internal static uint[] Build(ReadOnlySpan<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules, uint[] held)
    {
        var length = Words(entries, maxGranules);
        if (length == 0)
        {
            return [];
        }

        var words = held.Length == length ? held : new uint[length];
        Fill(entries, maxGranules, words);
        return words;
    }

    /// <summary>The dwords of the index of these entries.</summary>
    internal static int Words(ReadOnlySpan<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules) =>
        entries.Length == 0 ? 0 : HeaderDwords + (Granules(entries, maxGranules).Count * 2);

    private static (int Shift, ulong Base, int Count) Granules(
        ReadOnlySpan<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules)
    {
        var firstPage = entries[0].FirstPage;
        var lastPage = entries[^1].FirstPage;
        // A finer index than the default one may also have smaller granules.
        var shift = maxGranules > MaxGranules ? 0 : MinGranuleShift;
        while (((lastPage >> shift) - (firstPage >> shift) + 1) > (ulong)maxGranules)
        {
            shift++;
        }

        return (shift, firstPage >> shift, (int)((lastPage >> shift) - (firstPage >> shift) + 1));
    }

    /// <summary>Writes the index of these entries, at least one, into <paramref name="words"/>, <see cref="Words"/> long.</summary>
    internal static void Fill(
        ReadOnlySpan<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int maxGranules, Span<uint> words)
    {
        var (shift, baseGranule, count) = Granules(entries, maxGranules);
        words = words[..(HeaderDwords + (count * 2))];
        words[0] = (uint)shift;
        words[1] = (uint)count;
        words[2] = (uint)baseGranule;
        words[3] = (uint)(baseGranule >> 32);

        // low(g): entries with FirstPage <= start of g. high(g): entries with FirstPage < start of g + 1. Both are the entries
        // before g where no entry begins in it, which is nearly every granule of a fine index: those are filled in runs.
        var windows = MemoryMarshal.Cast<uint, ulong>(words[HeaderDwords..]);
        var cursor = 0;
        var next = 0;
        while (cursor < entries.Length)
        {
            var granule = entries[cursor].FirstPage >> shift;
            var at = (int)(granule - baseGranule);
            windows[next..at].Fill(Window(cursor, cursor));
            var low = cursor;
            while (low < entries.Length && entries[low].FirstPage == granule << shift)
            {
                low++;
            }

            cursor = low;
            while (cursor < entries.Length && entries[cursor].FirstPage >> shift == granule)
            {
                cursor++;
            }

            windows[at] = Window(low, cursor);
            next = at + 1;
        }
    }

    // The two dwords of a granule as they lie in memory.
    private static ulong Window(int low, int high) => (uint)low | ((ulong)(uint)high << 32);

    /// <summary>
    /// Looks up the first and last byte of every entry and the bytes just outside them in a written table, the way the
    /// shader does, and in the entries without an index. The first lookup that differs, or null.
    /// </summary>
    internal static string? FirstWrongLookup(
        ReadOnlySpan<byte> table, IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> entries)
    {
        for (var index = 0; index < entries.Count; index++)
        {
            var (firstPage, pageCount, _) = entries[index];
            var start = firstPage << DeviceAddressPaging.PageBits;
            var end = (firstPage + pageCount) << DeviceAddressPaging.PageBits;
            foreach (var address in (ReadOnlySpan<ulong>)[start - 1, start, end - 1, end])
            {
                var expected = Translate(entries, UpperBound(entries, [], address >> DeviceAddressPaging.PageBits), address);
                var found = Lookup(table, entries.Count, address);
                if (found != expected)
                {
                    return $"entry={index} of {entries.Count} first_page=0x{firstPage:X} pages={pageCount} address=0x{address:X} " +
                        $"index=0x{found:X} search=0x{expected:X}";
                }
            }
        }

        return null;
    }

    private static ulong Translate(IReadOnlyList<(ulong FirstPage, ulong PageCount, ulong Base)> entries, int bound, ulong address)
    {
        if (bound == 0)
        {
            return 0;
        }

        var (firstPage, pageCount, target) = entries[bound - 1];
        return (address >> DeviceAddressPaging.PageBits) - firstPage < pageCount
            ? target + (address - (firstPage << DeviceAddressPaging.PageBits)) : 0;
    }

    /// <summary>
    /// sharpemu_resolve_device_address (resource_prelude.msl) over the bytes of a written table of <paramref name="count"/>
    /// entries: the GPU address, or 0 where no entry covers the guest address.
    /// </summary>
    internal static ulong Lookup(ReadOnlySpan<byte> table, int count, ulong address)
    {
        var page = address >> DeviceAddressPaging.PageBits;
        var words = MemoryMarshal.Cast<byte, uint>(table[(count * EntryBytes)..]);
        var low = 0;
        var high = count;
        if (words.Length >= HeaderDwords)
        {
            var granule = (page >> (int)words[0]) - (((ulong)words[3] << 32) | words[2]);
            if (granule < words[1])
            {
                low = (int)words[HeaderDwords + ((int)granule * 2)];
                high = (int)words[HeaderDwords + ((int)granule * 2) + 1];
            }
        }

        while (low < high)
        {
            var middle = low + ((high - low) >> 1);
            if (Word(table, middle, 0) <= page)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        if (low == 0)
        {
            return 0;
        }

        var into = page - Word(table, low - 1, 0);
        return into < (Word(table, low - 1, 1) & PageCountMask)
            ? Word(table, low - 1, 2) + (into << DeviceAddressPaging.PageBits) + (address & (DeviceAddressPaging.PageSize - 1)) : 0;

        static ulong Word(ReadOnlySpan<byte> table, int entry, int word) =>
            BinaryPrimitives.ReadUInt64LittleEndian(table[((entry * EntryBytes) + (word * sizeof(ulong)))..]);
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
