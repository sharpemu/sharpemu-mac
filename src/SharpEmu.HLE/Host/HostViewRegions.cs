// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

/// <summary>
/// The query-visible bookkeeping for view mappings, which bypass the
/// anonymous-allocation tables.
/// </summary>
/// <remarks>
/// Host-package contract. Pure managed bookkeeping: no syscalls, no native
/// layouts, no per-OS constants beyond <see cref="Environment.SystemPageSize"/>,
/// so it stays in the neutral host layer and is shared by the POSIX view
/// backends in <c>SharpEmu.Host.MacOS</c>/<c>SharpEmu.Host.Linux</c> and by
/// <c>HostMemory.Query</c>.
/// </remarks>
public static class HostViewRegions
{
    /// <summary>
    /// The lock a backend must hold while it changes a mapping and then records
    /// it here, so a query never observes the two out of step.
    /// </summary>
    public static readonly object Gate = new();
    private readonly record struct Region(ulong Start, ulong End, uint State, uint Protection,
        uint[]? PageProtections, ulong PageBase);
    private static readonly List<Region> Regions = new();
    // The pieces Replace splices in, kept under Gate like Regions.
    private static readonly List<Region> Pieces = new();

    // Regions is sorted by Start and its regions do not overlap, so their Ends ascend too: the first region that
    // reaches past an address is found by bisection. A title that maps a pool 64 KiB at a time (one title
    // maps ~1.5 GB of them in its first minute) leaves tens of thousands of committed regions, which never coalesce
    // since each keeps its own page protections; rebuilding and re-sorting the whole table on every map cost ~0.8 ms
    // a map there, and a scan from the start on every protection change and query grew with the table.
    private static int FirstReaching(ulong address)
    {
        int low = 0, high = Regions.Count;
        while (low < high)
        {
            var middle = (low + high) >>> 1;
            if (Regions[middle].End <= address) low = middle + 1;
            else high = middle;
        }

        return low;
    }

    /// <summary>Records a new view mapping over <paramref name="address"/>, replacing any it overlaps.</summary>
    public static void Replace(ulong address, ulong size, uint state, uint protection)
    {
        HostMemory.OnMappingChanged();
        var end = RoundPageEnd(address, size);
        // The regions the range overlaps: [first, last).
        var first = FirstReaching(address);
        var last = first;
        while (last < Regions.Count && Regions[last].Start < end) last++;

        var pieces = Pieces;
        pieces.Clear();
        if (first < last && Regions[first].Start < address) pieces.Add(Regions[first] with { End = address });
        if (state != HostMemory.MEM_FREE_STATE)
        {
            uint[]? pages = null;
            if (state == HostMemory.MEM_COMMIT)
            {
                pages = new uint[checked((int)((end - address) / (ulong)Environment.SystemPageSize))];
                Array.Fill(pages, protection);
            }
            pieces.Add(new Region(address, end, state, protection, pages, address));
        }
        if (first < last && Regions[last - 1].End > end) pieces.Add(Regions[last - 1] with { Start = end });

        var inserted = pieces.Count;
        Regions.RemoveRange(first, last - first);
        Regions.InsertRange(first, pieces);
        pieces.Clear();

        // The table was coalesced before, so only the seams of the splice can join: from the region before it to
        // the region after it. A region without page protections joins the one before it when it continues it with
        // the same state and protection.
        var seamEnd = first + inserted;
        for (var index = Math.Max(first, 1); index <= seamEnd && index < Regions.Count; index++)
        {
            var previous = Regions[index - 1];
            var region = Regions[index];
            if (region.PageProtections is null && previous.End == region.Start &&
                previous.State == region.State && previous.Protection == region.Protection)
            {
                Regions[index - 1] = previous with { End = region.End };
                Regions.RemoveAt(index);
                index--;
                seamEnd--;
            }
        }
    }

    /// <summary>Tests: the regions between two addresses, as (start, end, state, protection, has page protections).</summary>
    internal static List<(ulong Start, ulong End, uint State, uint Protection, bool Pages)> SnapshotForTests(ulong low, ulong high)
    {
        lock (Gate)
        {
            return Regions.Where(region => region.End > low && region.Start < high)
                .Select(region => (region.Start, region.End, region.State, region.Protection, region.PageProtections is not null))
                .ToList();
        }
    }

    /// <summary>Records a protection change over an already mapped range.</summary>
    /// <remarks>
    /// Mapping creates the storage, so this allocation-free path is safe to call
    /// from a fault handler.
    /// </remarks>
    public static void ChangeProtection(ulong address, ulong size, uint protection)
    {
        HostMemory.OnMappingChanged();
        var end = RoundPageEnd(address, size);
        var pageSize = (ulong)Environment.SystemPageSize;
        for (var index = FirstReaching(address); index < Regions.Count; index++)
        {
            var region = Regions[index];
            if (region.Start >= end) break;
            if (region.End <= address || region.PageProtections is null) continue;
            var startIndex = (int)((Math.Max(address, region.Start) - region.PageBase) / pageSize);
            var endIndex = (int)((Math.Min(end, region.End) - region.PageBase) / pageSize);
            Array.Fill(region.PageProtections, protection, startIndex, endIndex - startIndex);
        }
    }

    /// <summary>Describes the view mapping containing <paramref name="address"/>, if there is one.</summary>
    public static bool TryQuery(ulong address, out HostMemory.BasicInfo info)
    {
        lock (Gate)
        {
            for (var regionIndex = FirstReaching(address); regionIndex < Regions.Count; regionIndex++)
            {
                var region = Regions[regionIndex];
                if (region.Start > address) break;
                if (address >= region.End) continue;
                var start = address - address % (ulong)Environment.SystemPageSize;
                var end = region.End;
                var protection = region.Protection;
                if (region.PageProtections is { } pages)
                {
                    var pageSize = (ulong)Environment.SystemPageSize;
                    var index = (int)((start - region.PageBase) / pageSize);
                    protection = pages[index];
                    end = start + pageSize;
                    while (end < region.End && pages[++index] == protection) end += pageSize;
                }
                info = new HostMemory.BasicInfo
                {
                    BaseAddress = start,
                    AllocationBase = region.Start,
                    RegionSize = end - start,
                    State = region.State,
                    Protect = protection,
                    AllocationProtect = region.Protection,
                };
                return true;
            }
        }
        info = default;
        return false;
    }

    private static ulong RoundPageEnd(ulong address, ulong size)
    {
        var pageSize = (ulong)Environment.SystemPageSize;
        var end = checked(address + size);
        var remainder = end % pageSize;
        return remainder == 0 ? end : checked(end + pageSize - remainder);
    }

    /// <summary>Translates a <see cref="HostPageProtection"/> into the Win32 PAGE_* value recorded here.</summary>
    public static uint RawProtection(HostPageProtection protection) => protection switch
    {
        HostPageProtection.NoAccess => HostMemory.PAGE_NOACCESS,
        HostPageProtection.ReadOnly => HostMemory.PAGE_READONLY,
        HostPageProtection.ReadWrite => HostMemory.PAGE_READWRITE,
        HostPageProtection.Execute => HostMemory.PAGE_EXECUTE,
        HostPageProtection.ReadExecute => HostMemory.PAGE_EXECUTE_READ,
        HostPageProtection.ReadWriteExecute or HostPageProtection.ExecuteWriteCopy => HostMemory.PAGE_EXECUTE_READWRITE,
        _ => throw new ArgumentOutOfRangeException(nameof(protection)),
    };
}
