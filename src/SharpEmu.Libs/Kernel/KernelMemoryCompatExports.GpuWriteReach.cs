// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    /// <summary>
    /// Whether a GPU store could reach any byte of the range under the guest's own protections: a byte is out of every
    /// shader's reach when its mapping lacks GPU write (ORBIS_PROT_GPU_WRITE; on hardware such a store faults) and no other
    /// mapping of the same direct memory grants it. Answers true wherever it cannot tell: a byte no mapping covers, and
    /// pooled memory (whose aliases this table does not index).
    /// </summary>
    public static bool MayGpuWrite(ulong address, ulong size)
    {
        if (size == 0)
        {
            return false;
        }

        lock (_memoryGate)
        {
            return MayGpuWriteLocked(address, size);
        }
    }

    /// <summary>
    /// For a fault report: the mapping an address lies in, its protection, its direct memory and whether a GPU store may reach
    /// it under the guest's own protections. The faulting thread may hold up the lock's owner, so it is only tried for.
    /// </summary>
    public static string DescribeMappingForFault(ulong address)
    {
        if (!Monitor.TryEnter(_memoryGate, 200))
        {
            return "mapping table busy";
        }

        try
        {
            foreach (var region in _mappedRegions.FromAddress(address))
            {
                if (region.Address > address)
                {
                    break;
                }

                if (address - region.Address >= region.Length)
                {
                    continue;
                }

                var kind = region.IsReserved ? "reserved" : region.IsPooled ? "pooled" : region.IsDirect ? "direct"
                    : region.IsFlexible ? "flexible" : "other";
                return $"mapping=[0x{region.Address:X}, 0x{region.Address + region.Length:X}) kind={kind} prot=0x{region.Protection:X} " +
                    $"direct=0x{(region.IsDirect ? region.DirectStart + (address - region.Address) : 0):X} type={region.MemoryType} " +
                    $"name={region.Name ?? "-"} gpu_may_write={MayGpuWriteLocked(address, 1)}";
            }

            return "no mapping";
        }
        finally
        {
            Monitor.Exit(_memoryGate);
        }
    }

    /// <summary>For a fault report: whether the guest may execute the address, i.e. it is code rather than data.</summary>
    public static bool IsExecutableForFault(ulong address)
    {
        if (!Monitor.TryEnter(_memoryGate, 200))
        {
            return false;
        }

        try
        {
            foreach (var region in _mappedRegions.FromAddress(address))
            {
                if (region.Address > address)
                {
                    break;
                }

                if (address - region.Address < region.Length)
                {
                    return (region.Protection & OrbisProtCpuExec) != 0;
                }
            }

            return false;
        }
        finally
        {
            Monitor.Exit(_memoryGate);
        }
    }

    /// <summary>
    /// <see cref="RegionVersion"/> now: pass it to <see cref="MayGpuWriteSince"/> later to ask about every moment from
    /// here on.
    /// </summary>
    public static long RegionVersion => Interlocked.Read(ref _regionVersion);

    // Long enough for a map or unmap in passing, short against the GPU wait a "may have" answer costs.
    private const int MappingTableWaitMilliseconds = 1;

    /// <summary>
    /// Whether a GPU store could have reached any byte of the range at any time since <paramref name="version"/> (a
    /// <see cref="RegionVersion"/>): false only when <see cref="MayGpuWrite"/> answers false now and no mapping over the
    /// range, or over the direct memory behind it, has changed since then, so the protections that keep every shader
    /// store out held all along. A GPU store recorded after <paramref name="version"/> with no known destination
    /// therefore cannot have changed these bytes; on hardware it would have faulted.
    /// Also true while another thread holds the mapping table: the caller is the GPU worker, which a guest thread that
    /// unmaps waits for with the table held (RemoteImageStore.SpanUnregister, MetalRenderHost.BeforeGuestUnmap).
    /// </summary>
    public static bool MayGpuWriteSince(ulong address, ulong size, long version) =>
        GpuWriteReachSince(address, size, version) != GpuWriteReach.None;

    /// <summary><see cref="MayGpuWriteSince"/>, telling a table nobody could look at from a store that may have landed.</summary>
    public static GpuWriteReach GpuWriteReachSince(ulong address, ulong size, long version)
    {
        if (size == 0)
        {
            return GpuWriteReach.None;
        }

        if (!Monitor.TryEnter(_memoryGate, MappingTableWaitMilliseconds))
        {
            return GpuWriteReach.Unknown;
        }

        try
        {
            if (MayGpuWriteLocked(address, size))
            {
                return GpuWriteReach.MayHave;
            }

            var end = size > ulong.MaxValue - address ? ulong.MaxValue : address + size;
            if (RegionChangedSinceLocked(version, address, end, direct: false))
            {
                return GpuWriteReach.MayHave;
            }

            // A direct alias elsewhere that granted GPU write and is gone now was journalled by its direct range.
            foreach (var region in _mappedRegions.FromAddress(address))
            {
                if (region.Address >= end)
                {
                    break;
                }

                var regionEnd = region.Length > ulong.MaxValue - region.Address ? ulong.MaxValue : region.Address + region.Length;
                if (regionEnd <= address || !region.IsDirect || region.IsReserved)
                {
                    continue;
                }

                var first = Math.Max(address, region.Address);
                var last = Math.Min(end, regionEnd);
                var directStart = region.DirectStart + (first - region.Address);
                if (RegionChangedSinceLocked(version, directStart, directStart + (last - first), direct: true))
                {
                    return GpuWriteReach.MayHave;
                }
            }

            return GpuWriteReach.None;
        }
        finally
        {
            Monitor.Exit(_memoryGate);
        }
    }

    // Every change to the mapping table, by guest range and (for direct memory) by direct range, numbered by
    // _regionVersion; a ring of the newest RegionJournalSlots. Written under _memoryGate.
    private const int RegionJournalSlots = 1 << 14;
    private static readonly (long Version, ulong Start, ulong End, bool Direct)[] _regionJournal =
        new (long, ulong, ulong, bool)[RegionJournalSlots];
    private static long _regionVersion;

    private static void NoteRegionChangeLocked(in MappedRegion region)
    {
        var end = region.Length > ulong.MaxValue - region.Address ? ulong.MaxValue : region.Address + region.Length;
        AppendRegionChangeLocked(region.Address, end, direct: false);
        if (region.IsDirect)
        {
            var directEnd = region.Length > ulong.MaxValue - region.DirectStart ? ulong.MaxValue : region.DirectStart + region.Length;
            AppendRegionChangeLocked(region.DirectStart, directEnd, direct: true);
        }
    }

    private static void NoteEveryRegionChangedLocked()
    {
        AppendRegionChangeLocked(0, ulong.MaxValue, direct: false);
        AppendRegionChangeLocked(0, ulong.MaxValue, direct: true);
    }

    private static void AppendRegionChangeLocked(ulong start, ulong end, bool direct)
    {
        var version = Interlocked.Increment(ref _regionVersion);
        _regionJournal[(int)(version & (RegionJournalSlots - 1))] = (version, start, end, direct);
    }

    // Whether a change journalled after version overlaps [start, end); true when the ring no longer holds them all.
    private static bool RegionChangedSinceLocked(long version, ulong start, ulong end, bool direct)
    {
        var newest = _regionVersion;
        if (newest - version >= RegionJournalSlots)
        {
            return true;
        }

        for (var at = version + 1; at <= newest; at++)
        {
            var entry = _regionJournal[(int)(at & (RegionJournalSlots - 1))];
            if (entry.Direct == direct && entry.Start < end && start < entry.End)
            {
                return true;
            }
        }

        return false;
    }

    private static bool MayGpuWriteLocked(ulong address, ulong size)
    {
        var end = size > ulong.MaxValue - address ? ulong.MaxValue : address + size;
        {
            var covered = address;
            foreach (var region in _mappedRegions.FromAddress(address))
            {
                if (region.Address >= end)
                {
                    break;
                }

                var regionEnd = region.Length > ulong.MaxValue - region.Address ? ulong.MaxValue : region.Address + region.Length;
                if (regionEnd <= covered)
                {
                    continue;
                }

                if (region.Address > covered)
                {
                    // A byte no mapping covers.
                    return true;
                }

                if (!region.IsReserved)
                {
                    if ((region.Protection & OrbisProtGpuWrite) != 0 || region.IsPooled)
                    {
                        return true;
                    }

                    if (region.IsDirect)
                    {
                        var first = Math.Max(address, region.Address);
                        var last = Math.Min(end, regionEnd);
                        foreach (var alias in _mappedRegions.FindDirectOverlaps(region.DirectStart + (first - region.Address), last - first))
                        {
                            if (!alias.IsReserved && (alias.Protection & OrbisProtGpuWrite) != 0)
                            {
                                return true;
                            }
                        }
                    }
                }

                covered = regionEnd;
                if (covered >= end)
                {
                    return false;
                }
            }

            return covered < end;
        }
    }
}
