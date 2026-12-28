// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Libs.Gpu.Images;

// A texture streamed into its address range maps only its resident mips. A tiled chain puts
// the mip tail and small levels at the start and level 0 at the end, so the resident part is
// a backed prefix. The GPU samples only resident levels; the unmapped rest reads as zero.
// Public for the Metal image cache, which reads guest image bytes with the same policy (no InternalsVisibleTo
// for extracted backends).
public static class ResidentImageBacking
{
    private const ulong Page = 1UL << 12;

    // SHARPEMU_IMAGE_BACKING_HOLES=1 (default off): unmapped pages anywhere after the first are zero-filled instead of
    // failing. Games sample images whose backing has a backed page after a hole, and that failure is
    // fatal.
    private static readonly bool AllowHoles =
        Environment.GetEnvironmentVariable("SHARPEMU_IMAGE_BACKING_HOLES") == "1";

    // Reads image bytes from CPU-visible backing or PRT backing. A streamed texture's image holds only its
    // resident levels and its upload reads only their bytes, so an unmapped byte inside them is an error,
    // not a level to zero; SHARPEMU_IMAGE_BACKING_HOLES=1 still zero-fills the unmapped pages instead.
    public static bool TryRead(IGuestBackedSpace backing, ulong address, Span<byte> destination) =>
        TryRead(backing, address, destination, AllowHoles);

    // SHARPEMU_IMAGE_BACKING_HOLES as this process read it; a caller with its own test switch passes that instead.
    public static bool HolesAllowed => AllowHoles;

    // TryRead with the hole policy given rather than read from the environment.
    public static bool TryRead(IGuestBackedSpace backing, ulong address, Span<byte> destination, bool allowHoles) =>
        backing.TryReadBacking(address, destination) ||
        KernelMemoryCompatExports.TryReadPrtBacking(backing, address, destination) ||
        TryReadMirroredPrtBacking(backing, address, destination) ||
        allowHoles && TryReadResidentPrefix(backing, address, destination, allowHoles: true);

    // PRT backing in a process without the kernel (the GPU process of the two-process split): the guest process mirrors
    // its PRT apertures and AMM area (PartiallyResidentRanges), and which pages are mapped is the shared view table's,
    // which this process's backing reads. Same result as KernelMemoryCompatExports.TryReadPrtBacking: the address is
    // translated as the kernel translates it, mapped 16 KiB chunks are read, and every other byte reads as zero. (The kernel
    // reads a mapping that is backed whole in one piece; mappings are 16 KiB aligned, so that is the same bytes.)
    // Empty, and so false at once, in a process that has the kernel.
    internal static bool TryReadMirroredPrtBacking(IGuestBackedSpace backing, ulong address, Span<byte> destination)
    {
        if (PartiallyResidentRanges.Mirrored.Length == 0)
        {
            return false;
        }

        var size = (ulong)destination.Length;
        address = GuestVaHole.TranslateRange(address, size);
        if (!PartiallyResidentRanges.MirrorContains(address, size))
        {
            return false;
        }

        // The kernel holds its lock over the look and the copy; here the guest process can release a page between the two
        // (a texture it streams out while a table still names it). A copy that fails is looked at again: the page is a gap
        // by then and reads as zero. A page that stays mapped and cannot be read is an error, so the looks that find no fewer
        // mapped bytes than the one before end. The failure of the last one is reported as any other read's.
        var before = long.MaxValue;
        for (var fruitless = 0; fruitless < MirroredLooks;)
        {
            if (TryCopyMappedPages(backing, address, destination, mayMiss: fruitless < MirroredLooks - 1, out var mapped))
            {
                Interlocked.Increment(ref _mirroredPrtReads);
                return true;
            }

            Interlocked.Increment(ref _mirroredPrtRescans);
            fruitless += mapped < before ? 0 : 1;
            before = mapped;
        }

        return false;
    }

    private const int MirroredLooks = 16;

    private static bool TryCopyMappedPages(
        IGuestBackedSpace backing, ulong address, Span<byte> destination, bool mayMiss, out long mapped)
    {
        mapped = 0;
        // The kernel's own split of the work (#1264): only the gaps are cleared, and a large read is copied in parallel.
        var pieces = new List<KernelMemoryCompatExports.SparseReadPiece>();
        var filled = 0;
        var end = address + (ulong)destination.Length;
        for (var chunk = address; chunk < end;)
        {
            var begin = chunk;
            while (chunk < end && NextProbe(chunk, end) is var next && backing.IsBackedRange(chunk, next - chunk))
            {
                chunk = next;
            }

            if (chunk > begin)
            {
                mapped += (long)(chunk - begin);
                KernelMemoryCompatExports.AddSparsePieces(pieces, (int)(begin - address), (int)(chunk - begin), ref filled);
            }

            if (chunk < end)
            {
                chunk = NextProbe(chunk, end);
            }
        }

        KernelMemoryCompatExports.AddSparsePieces(pieces, destination.Length, 0, ref filled);
        return KernelMemoryCompatExports.TryRunSparsePieces(backing, address, destination, pieces, mayMiss);
    }

    private static ulong NextProbe(ulong address, ulong end) =>
        Math.Min(end, (address & ~(PrtProbeBytes - 1)) + PrtProbeBytes);

    /// <summary>
    /// Whether the range lies in a PRT aperture or the AMM area, in the process that has the kernel or in the split's GPU
    /// process: what is not mapped there reads as zero (<see cref="TryRead(IGuestBackedSpace, ulong, Span{byte})"/>).
    /// </summary>
    public static bool IsPartlyResident(IGuestBackedSpace backing, ulong address, ulong size)
    {
        address = GuestVaHole.TranslateRange(address, size);
        return KernelMemoryCompatExports.IsPrtBacking(backing, address, size) || PartiallyResidentRanges.MirrorContains(address, size);
    }

    /// <summary>Whether every byte of the range is mapped, at the address the kernel mapped it.</summary>
    public static bool IsMapped(IGuestBackedSpace backing, ulong address, ulong size) =>
        backing.IsBackedRange(GuestVaHole.TranslateRange(address, size), size);

    /// <summary>Whether any page of a partly resident range is mapped.</summary>
    public static bool HoldsMappedPage(IGuestBackedSpace backing, ulong address, ulong size)
    {
        address = GuestVaHole.TranslateRange(address, size);
        var end = address + size;
        for (var chunk = address; chunk < end; chunk = NextProbe(chunk, end))
        {
            if (backing.IsBackedRange(chunk, NextProbe(chunk, end) - chunk))
            {
                return true;
            }
        }

        return false;
    }

    // The kernel's probe size for a partly backed mapping (KernelMemoryCompatExports.PrtResidencyProbeBytes).
    private const ulong PrtProbeBytes = 0x4000;

    private static long _mirroredPrtReads;

    /// <summary>Image reads answered from the mirrored PRT/AMM ranges (the split's GPU process).</summary>
    public static long MirroredPrtReads => Interlocked.Read(ref _mirroredPrtReads);

    private static long _mirroredPrtRescans;

    /// <summary>Copies of such a read that failed, because a page it had seen mapped was released before them.</summary>
    public static long MirroredPrtRescans => Interlocked.Read(ref _mirroredPrtRescans);

    // Copies the backed prefix page by page and zero-fills the unmapped tail. A backed page
    // after a hole is not a mip chain, so it is rejected unless allowHoles.
    internal static bool TryReadResidentPrefix(IGuestBackedSpace backing, ulong address, Span<byte> destination) =>
        TryReadResidentPrefix(backing, address, destination, AllowHoles);

    internal static bool TryReadResidentPrefix(IGuestBackedSpace backing, ulong address, Span<byte> destination, bool allowHoles)
    {
        var size = (ulong)destination.Length;
        if (size == 0 || !backing.IsBackedRange(address, 1))
        {
            return false;
        }

        var resident = true;
        for (ulong offset = 0; offset < size;)
        {
            var chunk = Math.Min(Page - ((address + offset) & (Page - 1)), size - offset);
            var target = destination.Slice((int)offset, (int)chunk);
            var backed = backing.IsBackedRange(address + offset, chunk);
            if (backed && !resident && !allowHoles)
            {
                return false;
            }

            resident = backed && backing.TryReadBacking(address + offset, target);
            if (!resident)
            {
                target.Clear();
            }

            offset += chunk;
        }

        return true;
    }
}
