// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Core.Memory;

// The two-process split's layout (SplitBackingLayout, docs/macos/split-shared-memory.md): the GPU
// process sees guest memory only through the shared backing, so guest memory the GPU reads that
// is private here otherwise is mapped from a part of the backing past direct and flexible memory.
// The guest allocator arena is one view of it. A module image is mapped page by page: every guest
// page no executable segment touches is a view of a slice handed out in load order, and the rest
// (code, and the partial pages at either end) is private as before, because a shared view of the
// backing is never executable on macOS. Map then fills and protects a segment whatever mix of
// regions it lies over. Nothing here runs without a split layout.
public sealed unsafe partial class PhysicalVirtualMemory
{
    // Null unless asked for and the backing is shareable.
    private readonly SplitBackingLayout? _splitLayout;
    // Arena bytes handed out since the backing was made: a later arena over the same slice
    // (after Clear) zeroes them, as fresh private memory would be.
    private ulong _splitArenaUsedBytes;
    // The image slice: the next free byte, and the bytes ever handed out (zeroed when reused).
    private ulong _splitImageNext;
    private ulong _splitImageUsedBytes;
    private int _splitImageWarnings;
    private long _splitArenaMapFailures;
    private int _splitProtectionWarnings;

    /// <summary>The two-process split's layout in use; null when this space keeps that memory private.</summary>
    public SplitBackingLayout? SplitLayout => _splitLayout;

    /// <summary>
    /// True when module images are mapped with their non-executable pages as views of the backing
    /// (<see cref="TryAllocateModuleImage"/>).
    /// </summary>
    public bool SplitsModuleImages => _splitLayout is { ImageBytes: > 0 } && HasBackingOwner();

    /// <summary>Bytes of the image slice the loaded modules hold.</summary>
    public ulong SplitImageBytesInUse
    {
        get
        {
            lock (_guestAllocationGate)
            {
                return _splitImageNext;
            }
        }
    }

    /// <summary>
    /// Times the split layout's arena could not be mapped from the backing and was made private
    /// instead: the GPU process cannot see it then (VideoOut labels, HLE data). Logged as an error each time.
    /// </summary>
    public long SplitArenaMapFailures => Interlocked.Read(ref _splitArenaMapFailures);

    /// <summary>True while the guest allocator arena is a view of the backing (split layout).</summary>
    public bool AllocatesFromBacking
    {
        get
        {
            lock (_guestAllocationGate)
            {
                // Before the arena exists, the layout says what it will be.
                return _guestAllocationArenaBase == 0 ? _splitLayout is not null && HasBackingOwner() : _guestAllocationArenaBacked;
            }
        }
    }

    private SplitBackingLayout? SelectSplitLayout(SplitBackingLayout? requested)
    {
        if (requested is null)
        {
            return null;
        }

        if (_backedSpace?.ViewTable is null || _backedSpace.BackingSize < requested.End)
        {
            Log.Warn($"Split layout off: the guest backing is not shareable or smaller than 0x{requested.End:X} bytes; " +
                "module images, the guest allocator arena and HLE data stay private to this process.");
            return null;
        }

        var layout = PlaceSplitArena(requested);
        Log.Info($"Split layout: the guest allocator arena (0x{layout.ArenaAddress:X16}, backing 0x{layout.ArenaOffset:X}+0x{layout.ArenaBytes:X}) " +
            $"and module data pages (backing 0x{layout.ImageOffset:X}+0x{layout.ImageBytes:X}) are views of the backing.");
        return layout;
    }

    // The arena's address is fixed here, before the GPU process starts and is told it
    // (IGuestMemorySharing.SharedArenaAddress): the layout's address when nothing is mapped there,
    // another free range otherwise. Under Rosetta the malloc nano zone takes exactly
    // GuestMemoryLayout.AllocatorArenaAddress in every process started without MallocNanoZone=0
    // (apps from Finder or the Dock, and a shell's children unless it sets that), and a private
    // arena would hide VideoOut labels and HLE data from the GPU process. Nothing guest-visible
    // depends on the address: the arena is handed out only as pointers. The chosen range is held
    // (a no-access reservation the arena's view later replaces) from here on, so nothing mapped
    // before the first guest allocation (the nano zone growing, dyld, a host library) can land there.
    private SplitBackingLayout PlaceSplitArena(SplitBackingLayout requested)
    {
        var preferred = requested.ArenaAddress;
        var bytes = requested.ArenaBytes;
        var limit = SplitBackingLayout.ArenaAddressLimit;
        for (var attempt = 0; attempt < ArenaPlacementAttempts; attempt++)
        {
            // The lowest free range at or above the preferred address: the address itself when it is free.
            var found = _backedSpace!.FindUnmappedHostRange(preferred, bytes, Math.Max(limit, preferred + bytes));
            var hostCannotSay = found == 0;
            var candidate = found == preferred || hostCannotSay ? preferred : FindRelocatedArena(preferred, bytes, limit);
            if (candidate == 0)
            {
                Log.Error($"Split layout: 0x{preferred:X16}+0x{bytes:X} is taken and no other free range was found below " +
                    $"0x{limit:X}; the guest allocator arena will be private, and the GPU process cannot see the VideoOut labels " +
                    "or HLE data in it.");
                return requested;
            }

            if (TryHoldRange(candidate, bytes))
            {
                if (candidate != preferred)
                {
                    Log.Warn($"Split layout: 0x{preferred:X16} is taken (under Rosetta the malloc nano zone sits there unless " +
                        $"MallocNanoZone=0); the guest allocator arena is at 0x{candidate:X16} instead, and the GPU process replicates it there.");
                }

                return requested.WithArenaAddress(candidate);
            }

            // Taken since the probe; the next probe sees it. A host that cannot say where mappings are has nothing else to try.
            if (hostCannotSay)
            {
                break;
            }
        }

        Log.Error($"Split layout: no range for the guest allocator arena (0x{bytes:X} bytes, preferred 0x{preferred:X16}) " +
            "could be held; mapping it at first use will be tried and is likely to fail, leaving it private, and the GPU process " +
            "cannot see the VideoOut labels or HLE data in it then.");
        return requested;
    }

    // Probe-then-hold races with other mappings; each attempt probes again.
    private const int ArenaPlacementAttempts = 4;

    // Another free range for an arena whose preferred address is taken: well above it (clear of the
    // nano zone's upward growth), else below it; 0 when none is.
    private ulong FindRelocatedArena(ulong preferred, ulong bytes, ulong limit)
    {
        var relocated = 0UL;
        if (preferred <= ulong.MaxValue - SplitBackingLayout.ArenaRelocationGap)
        {
            // Never below the floor: the GPU process's replica of the guest range ends there.
            relocated = FindFreeArenaRange(
                Math.Max(preferred + SplitBackingLayout.ArenaRelocationGap, SplitBackingLayout.ArenaAddressFloor), bytes, limit);
        }

        return relocated != 0
            ? relocated
            : FindFreeArenaRange(SplitBackingLayout.ArenaAddressFloor, bytes, Math.Min(limit, preferred));
    }

    // Caller holds _gate for writing. Clear released every owned range, the arena's hold with them;
    // the GPU process still expects the arena at the layout's address, so it is held again.
    private void HoldSplitArenaAfterClear()
    {
        if (_splitLayout is not { } layout || !HasBackingOwner())
        {
            return;
        }

        if (!TryReserveBackingRange(layout.ArenaAddress, layout.ArenaBytes))
        {
            Log.Error($"Split layout: the guest allocator arena's range 0x{layout.ArenaAddress:X16}+0x{layout.ArenaBytes:X} " +
                "could not be held again after the address space was cleared; mapping it at first use may fail, leaving it private.");
        }
    }

    // A guest-page-aligned range of bytes with nothing mapped, in [start, limit); 0 when none is.
    private ulong FindFreeArenaRange(ulong start, ulong bytes, ulong limit)
    {
        const ulong page = GuestMemoryLayout.GuestPage;
        var cursor = AlignUp(start, page);
        while (cursor < limit && bytes <= limit - cursor)
        {
            var found = _backedSpace!.FindUnmappedHostRange(cursor, bytes, limit);
            if (found == 0)
            {
                return 0;
            }

            var aligned = AlignUp(found, page);
            if (aligned == found || _backedSpace.FindUnmappedHostRange(aligned, bytes, limit) == aligned)
            {
                return aligned <= limit - bytes ? aligned : 0;
            }

            cursor = aligned;
        }

        return 0;
    }

    // The split layout's arena: one view of the backing at the layout's address, over the range
    // PlaceSplitArena (or Clear) held. Caller holds _guestAllocationGate. False (nothing mapped)
    // leaves the arena to the private path, loudly: the GPU process was told this address.
    private bool TryMapSplitArena(out ulong arenaBase, ref ulong arenaSize)
    {
        arenaBase = 0;
        if (_splitLayout is not { } layout || !HasBackingOwner())
        {
            return false;
        }

        if (_splitArenaUsedBytes != 0)
        {
            if (!TryClearBacking(layout.ArenaOffset, AlignUp(_splitArenaUsedBytes, GuestMemoryLayout.GuestPage)))
            {
                Log.Warn("Split layout: the guest allocator arena's slice could not be zeroed for reuse; the arena stays private.");
                return false;
            }

            _splitArenaUsedBytes = 0;
        }

        if (!TryMapBacked(layout.ArenaAddress, layout.ArenaBytes, layout.ArenaOffset,
                GuestPageProtection.Read | GuestPageProtection.Write, out var failure))
        {
            var failures = Interlocked.Increment(ref _splitArenaMapFailures);
            Log.Error($"Split layout: the guest allocator arena could not be mapped from the backing at 0x{layout.ArenaAddress:X16} " +
                $"({failure}); it is private, and the GPU process cannot see the VideoOut labels or HLE data in it " +
                $"(arena map failures: {failures}).");
            return false;
        }

        arenaBase = layout.ArenaAddress;
        arenaSize = layout.ArenaBytes;
        TraceVmem($"Mapped the guest allocator arena from the backing: 0x{arenaBase:X16}+0x{arenaSize:X} " +
            $"(backing 0x{layout.ArenaOffset:X})");
        return true;
    }

    // Caller holds _guestAllocationGate.
    private void NoteSplitArenaUse(ulong allocationEnd) =>
        _splitArenaUsedBytes = Math.Max(_splitArenaUsedBytes, allocationEnd);

    /// <summary>
    /// Allocates a module image at exactly <paramref name="imageBase"/>, as
    /// <see cref="TryAllocateAtExact"/> does for an executable image, except that in the split layout
    /// every guest page no executable span (image-relative) touches is a view of a new slice of the
    /// backing; code and the partial pages at either end stay private. Without a split layout, with
    /// nothing to back, or with the image slice full, it is one private allocation. False when the
    /// range is not free; nothing stays allocated then.
    /// </summary>
    public bool TryAllocateModuleImage(ulong imageBase, ulong size, IReadOnlyList<(ulong Offset, ulong Size)> executableSpans,
        out ulong actualAddress)
    {
        ArgumentNullException.ThrowIfNull(executableSpans);
        actualAddress = 0;
        if (!SplitsModuleImages || size == 0 || imageBase % PageSize != 0 || imageBase > ulong.MaxValue - PageSize ||
            size > ulong.MaxValue - PageSize - imageBase)
        {
            return TryAllocateAtExact(imageBase, size, executable: true, out actualAddress);
        }

        var end = imageBase + AlignUp(size, PageSize);
        var pieces = PlanModuleImage(imageBase, end, executableSpans);
        ulong backedBytes = 0;
        foreach (var piece in pieces)
        {
            backedBytes += piece.Backed ? piece.Size : 0;
        }

        if (backedBytes == 0)
        {
            return TryAllocateAtExact(imageBase, size, executable: true, out actualAddress);
        }

        // Probe first: a view placed and given back again leaves its range reserved (the backing's
        // owner keeps its placeholders), where a private piece of a later attempt could not go.
        // Zero means the host cannot say.
        var unmapped = _backedSpace!.FindUnmappedHostRange(imageBase, end - imageBase, ProbeSearchEnd);
        if (unmapped != 0 && unmapped != imageBase)
        {
            return false;
        }

        if (!TryTakeSplitImageSlice(backedBytes, out var sliceOffset))
        {
            if (Interlocked.Increment(ref _splitImageWarnings) <= 8)
            {
                Log.Warn($"Split layout: no room for 0x{backedBytes:X} more bytes in the image slice " +
                    $"(0x{_splitLayout!.ImageBytes:X}); the module at 0x{imageBase:X16} stays private and the GPU process cannot see it.");
            }

            return TryAllocateAtExact(imageBase, size, executable: true, out actualAddress);
        }

        var placed = new List<ModuleImagePiece>(pieces.Count);
        var offset = sliceOffset;
        foreach (var piece in pieces)
        {
            var mapped = piece.Backed
                ? TryMapBacked(piece.Address, piece.Size, offset, GuestPageProtection.Read | GuestPageProtection.Write, out _)
                : TryAllocateAtExact(piece.Address, piece.Size, executable: true, out _);
            if (!mapped)
            {
                ReleaseModuleImagePieces(placed);
                ReturnSplitImageSlice(sliceOffset, backedBytes);
                TraceVmem($"Module image at 0x{imageBase:X16} refused: {(piece.Backed ? "view" : "private piece")} " +
                    $"0x{piece.Address:X16}+0x{piece.Size:X} could not be placed");
                return false;
            }

            placed.Add(piece);
            offset += piece.Backed ? piece.Size : 0;
        }

        actualAddress = imageBase;
        TraceVmem($"Allocated module image: 0x{imageBase:X16} - 0x{end:X16} backed=0x{backedBytes:X} " +
            $"private=0x{end - imageBase - backedBytes:X} slice=0x{sliceOffset:X} pieces={pieces.Count}");
        return true;
    }

    // Probed host ranges end below the 47-bit limit; an occupied range reports a later address.
    private const ulong ProbeSearchEnd = 0x8000_0000_0000;

    internal readonly record struct ModuleImagePiece(ulong Address, ulong Size, bool Backed)
    {
        public ulong End => Address + Size;
    }

    /// <summary>
    /// The pieces a module image over [imageBase, end) is mapped as, in address order: runs of whole
    /// guest pages no executable span touches are backed; the rest is private (and executable).
    /// </summary>
    internal static List<ModuleImagePiece> PlanModuleImage(ulong imageBase, ulong end,
        IReadOnlyList<(ulong Offset, ulong Size)> executableSpans)
    {
        const ulong page = GuestMemoryLayout.GuestPage;
        var pieces = new List<ModuleImagePiece>();
        void Add(ulong address, ulong stop, bool backed)
        {
            if (stop <= address)
            {
                return;
            }

            if (pieces.Count != 0 && pieces[^1].Backed == backed && pieces[^1].End == address)
            {
                pieces[^1] = pieces[^1] with { Size = stop - pieces[^1].Address };
                return;
            }

            pieces.Add(new ModuleImagePiece(address, stop - address, backed));
        }

        var first = AlignUp(imageBase, page);
        var last = AlignDown(end, page);
        if (first >= last)
        {
            Add(imageBase, end, backed: false);
            return pieces;
        }

        var code = new List<(ulong Start, ulong End)>(executableSpans.Count);
        foreach (var (spanOffset, spanSize) in executableSpans)
        {
            if (spanSize == 0 || spanOffset >= end - imageBase)
            {
                continue;
            }

            var spanEnd = imageBase + spanOffset + Math.Min(spanSize, end - imageBase - spanOffset);
            code.Add((AlignDown(imageBase + spanOffset, page), Math.Min(AlignUp(spanEnd, page), last)));
        }

        code.Sort(static (left, right) => left.Start.CompareTo(right.Start));
        Add(imageBase, first, backed: false);
        var cursor = first;
        foreach (var (start, stop) in code)
        {
            var clippedStart = Math.Max(start, first);
            if (stop <= clippedStart || stop <= cursor)
            {
                continue;
            }

            Add(cursor, clippedStart, backed: true);
            Add(Math.Max(cursor, clippedStart), stop, backed: false);
            cursor = stop;
        }

        Add(cursor, last, backed: true);
        Add(last, end, backed: false);
        return pieces;
    }

    private bool TryTakeSplitImageSlice(ulong size, out ulong offset)
    {
        var layout = _splitLayout!;
        ulong reused;
        lock (_guestAllocationGate)
        {
            offset = 0;
            if (size > layout.ImageBytes - _splitImageNext)
            {
                return false;
            }

            offset = layout.ImageOffset + _splitImageNext;
            reused = _splitImageUsedBytes > _splitImageNext ? Math.Min(size, _splitImageUsedBytes - _splitImageNext) : 0;
            _splitImageNext += size;
            _splitImageUsedBytes = Math.Max(_splitImageUsedBytes, _splitImageNext);
        }

        // Bytes a module held before the last Clear read zero again, as fresh private memory does.
        return reused == 0 || TryClearBacking(offset, reused);
    }

    // Only the last slice handed out goes back; an earlier one waits for Clear.
    private void ReturnSplitImageSlice(ulong offset, ulong size)
    {
        lock (_guestAllocationGate)
        {
            if (_splitLayout!.ImageOffset + _splitImageNext == offset + size)
            {
                _splitImageNext -= size;
            }
        }
    }

    private void ReleaseModuleImagePieces(List<ModuleImagePiece> placed)
    {
        foreach (var piece in placed)
        {
            if (piece.Backed)
            {
                TryUnmapBacked(piece.Address, piece.Size);
            }
            else
            {
                ReleaseUntrackedAllocation(piece.Address);
            }
        }
    }

    // Caller holds _gate. Whether [address, address + size) lies over regions side by side, at
    // least one a view of the backing: a module image in the split layout, which Map fills and
    // protects as it is instead of allocating.
    private bool IsCoveredBySplitImage(ulong address, ulong size)
    {
        if (_splitLayout is null || size == 0 || size > ulong.MaxValue - address)
        {
            return false;
        }

        var end = address + size;
        var cursor = address;
        var backed = false;
        for (var index = Math.Max(0, FindRegionIndexAtOrBelow(address)); index < _regions.Count && cursor < end; index++)
        {
            var region = _regions[index];
            var regionEnd = region.VirtualAddress + region.Size;
            if (regionEnd <= cursor)
            {
                continue;
            }

            if (region.VirtualAddress > cursor)
            {
                return false;
            }

            backed |= region.IsBackedView;
            cursor = regionEnd;
        }

        return cursor >= end && backed;
    }

    // Caller holds _gate. Map's protection over a range that crosses views of the backing: each
    // view takes it from the backing's owner (without execute, which a view cannot have; a split
    // image keeps every executable page private), each private region from the host. False when
    // the range holds no view, so the caller protects it as one private range.
    private bool TrySetSplitImageProtection(ulong address, ulong size, HostPageProtection protection, ProgramHeaderFlags flags)
    {
        if (_splitLayout is null || _backedSpace is null || size == 0 || size > ulong.MaxValue - address)
        {
            return false;
        }

        var end = address + size;
        var pieces = new List<(ulong Start, ulong End, bool Backed)>();
        var anyBacked = false;
        for (var index = Math.Max(0, FindRegionIndexAtOrBelow(address)); index < _regions.Count; index++)
        {
            var region = _regions[index];
            if (region.VirtualAddress >= end)
            {
                break;
            }

            var start = Math.Max(address, region.VirtualAddress);
            var stop = Math.Min(end, region.VirtualAddress + region.Size);
            if (stop <= start)
            {
                continue;
            }

            pieces.Add((start, stop, region.IsBackedView));
            anyBacked |= region.IsBackedView;
        }

        if (!anyBacked)
        {
            return false;
        }

        var viewProtection = protection switch
        {
            HostPageProtection.ReadWriteExecute => HostPageProtection.ReadWrite,
            HostPageProtection.ReadExecute or HostPageProtection.Execute => HostPageProtection.ReadOnly,
            _ => protection,
        };
        foreach (var (start, stop, backed) in pieces)
        {
            if (backed)
            {
                // A protection the owner cannot apply (a run smaller than a host page) leaves the
                // view as it was: protection only decides which guest accesses fault, never the bytes.
                if (!_backedSpace.SetTransientAccess(start, stop - start, viewProtection) &&
                    Interlocked.Increment(ref _splitProtectionWarnings) <= 8)
                {
                    Log.Warn($"Split layout: module data at 0x{start:X16}+0x{stop - start:X} keeps its protection " +
                        $"(wanted {viewProtection}).");
                }

                continue;
            }

            if (!_hostMemory.Protect(start, stop - start, protection, out _))
            {
                throw new InvalidOperationException($"Failed to set memory protection at 0x{start:X16}");
            }

            if ((flags & ProgramHeaderFlags.Execute) != 0)
            {
                _hostMemory.FlushInstructionCache(start, stop - start);
            }
        }

        return true;
    }

    // Caller holds _gate. The last region starting at or below the address, or -1.
    private int FindRegionIndexAtOrBelow(ulong address)
    {
        var low = 0;
        var high = _regions.Count - 1;
        var found = -1;
        while (low <= high)
        {
            var middle = low + ((high - low) >> 1);
            if (_regions[middle].VirtualAddress <= address)
            {
                found = middle;
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        return found;
    }
}
