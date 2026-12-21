// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Libs.Kernel;

// SHARPEMU_GUEST_RESIDENCY_CENSUS=1: the guest allocators' map of the backing for the residency
// census (GuestBackingResidencyCensus): direct memory by type ("direct-t<type>") and free
// ("direct-free"), flexible memory handed out ("flex-used") and free ("flex-free").
public static partial class KernelMemoryCompatExports
{
    private static void NoteBackingOwnerForCensus()
    {
        if (GuestBackingResidencyCensus.Enabled)
        {
            GuestBackingResidencyCensus.SetRegionProvider(SnapshotBackingRegions);
        }
    }

    internal static List<GuestBackingRegion> SnapshotBackingRegions()
    {
        lock (_memoryGate)
        {
            return BackingRegionsOf(_directAllocations, _flexibleBacking);
        }
    }

    internal static List<GuestBackingRegion> BackingRegionsOf(DirectMemoryAllocationMap direct, FlexibleBackingPool flexible)
    {
        var regions = new List<GuestBackingRegion>();
        ulong cursor = 0;
        foreach (var allocation in direct.SnapshotAllocations())
        {
            if (allocation.Start > cursor)
                regions.Add(new GuestBackingRegion(cursor, allocation.Start - cursor, "direct-free"));
            regions.Add(new GuestBackingRegion(allocation.Start, allocation.Length, $"direct-t{allocation.MemoryType}"));
            cursor = allocation.Start + allocation.Length;
        }
        if (direct.Capacity > cursor)
            regions.Add(new GuestBackingRegion(cursor, direct.Capacity - cursor, "direct-free"));

        cursor = flexible.Offset;
        foreach (var (offset, size) in flexible.SnapshotFree())
        {
            if (offset > cursor)
                regions.Add(new GuestBackingRegion(cursor, offset - cursor, "flex-used"));
            regions.Add(new GuestBackingRegion(offset, size, "flex-free"));
            cursor = offset + size;
        }
        var flexibleEnd = flexible.Offset + flexible.Capacity;
        if (flexibleEnd > cursor)
            regions.Add(new GuestBackingRegion(cursor, flexibleEnd - cursor, "flex-used"));
        return regions;
    }
}
