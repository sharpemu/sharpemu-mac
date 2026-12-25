// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Logging;

namespace SharpEmu.HLE;

public static class GuestMemoryLayout
{
    public const ulong DirectBytes = 16384UL * 1024 * 1024;
    public const ulong FlexibleBytes = 448UL * 1024 * 1024;
    public const ulong FlexibleOffset = DirectBytes;
    public const ulong BackingBytes = DirectBytes + FlexibleBytes;
    public const ulong GuestPage = 0x4000;

    // The host's guest allocator arena (IGuestMemoryAllocator): HLE objects the guest is handed
    // pointers to, the VideoOut buffer labels among them. Outside the guest's own address range.
    public const ulong AllocatorArenaAddress = 0x00006000_0000_0000;
    public const ulong AllocatorArenaBytes = 0x2000_0000;

    // The PS5 application area, where a title's mappings and reservations live.
    public const ulong UserAreaStart = 0x10_0000_0000;
    public const ulong UserAreaEnd = 0xFC_0000_0000;

    // Where the stacks of guest threads are. On the console they are below the application area, like every
    // address a title is given, and titles rely on it: a script engine commits the entry of its stack in a table
    // it has reserved with one entry for each page of the console's address space, and stops the title when that
    // fails. No title maps this range: the console keeps [0x8_0000_0000, 0x10_0000_0000) for images and the system,
    // modules and the code generated next to them end far below, and GuestAddressWindow starts at the end.
    // macOS only: Windows holds the range for images, and Linux still has its stacks at 47-bit addresses.
    public const ulong StackAreaStart = 0xB_6000_0000;
    public const ulong StackAreaEnd = 0xF_8000_0000;

    // The main thread's stack goes down from the first slot, the others start 256 MiB below it.
    public const ulong MainThreadStackSlot = 0xF_7000_0000;
    public const ulong GuestThreadStackSlot = 0xF_6000_0000;

    public static bool HostKeepsStacksInTheArea => OperatingSystem.IsMacOS();

    public static bool IsInStackArea(ulong address, ulong size) =>
        HostKeepsStacksInTheArea && address >= StackAreaStart && address < StackAreaEnd && size <= StackAreaEnd - address;

    // A kernel-chosen address is never between the stacks. The search goes on behind the area, and behind the blocked
    // window where the host has one: the part of the window's granule below it would need translation.
    public static bool OverlapsStackArea(ulong address, ulong size) =>
        HostKeepsStacksInTheArea && address < StackAreaEnd && size > StackAreaStart - Math.Min(address, StackAreaStart);

    public static ulong SearchStartPastStacks => HostBlocksUserAreaStart ? HostBlockedWindowEnd : StackAreaEnd;

    // macOS 27 keeps [0xF_C000_0000, 0x70_0000_0000) to itself (Libs GuestVaHole): the first
    // 0x60_0000_0000 bytes of the application area cannot be mapped there. A title that asks the
    // kernel for more address space than what is left below UserAreaEnd (Unreal reserves
    // 0xC0_0000_0000 in one piece) can only be served above the window, so for such a title the
    // area keeps the console's size and ends that much higher (Libs KernelMemoryCompatExports).
    // Everything that covers "all guest addresses" (the address ranges held at startup, the GPU
    // memory trackers, the GPU process's replica) reaches at least this far.
    public const ulong HostBlockedWindowEnd = 0x70_0000_0000;
    public const ulong ShiftedUserAreaEnd = HostBlockedWindowEnd + (UserAreaEnd - UserAreaStart);

    // The one place that says which hosts those are (GuestVaHole.BlocksFixed reads it).
    public static bool HostBlocksUserAreaStart => OperatingSystem.IsMacOSVersionAtLeast(27);

    // How far the application area can reach on this host.
    public static ulong HostUserAreaEnd => HostBlocksUserAreaStart ? ShiftedUserAreaEnd : UserAreaEnd;
}

public readonly record struct TitleMemoryBudget(ulong DirectBytes, ulong FlexibleBytes)
{
    // Base PS5 application pool after its 64 MiB system cache reservation.
    private const ulong MiB = 1UL << 20;
    private const ulong TitleBytes = (12800 - 64) * MiB;
    private const ulong IncludedTable = 64 * MiB;
    // A PS5 Pro gives Pro-enhanced titles 1216 MiB more application memory.
    private const ulong ProExtraBytes = 1216 * MiB;

    // pro: a Pro-enhanced title running on a PS5 Pro, whose page tables are then checked against the larger budget.
    public static TitleMemoryBudget ForPs5(
        ulong? flexible = null, ulong cpuTable = 0, ulong gpuTable = 0, ulong ammTableMiB = 0, bool pro = false)
    {
        ulong size = flexible ?? GuestMemoryLayout.FlexibleBytes;
        if (size < 2 * MiB || size > 1024 * MiB)
        {
            SharpEmuLog.For("LOADER").Warn($"Ignoring kernel.flexibleMemorySize {size}: expected 2 MiB to 1 GiB.");
            size = GuestMemoryLayout.FlexibleBytes;
        }

        ulong title = TitleBytes + (pro ? ProExtraBytes : 0);
        ulong remaining = title - size;
        DeductTable(cpuTable, "kernel.cpuPageTableSize");
        DeductTable(gpuTable, "kernel.gpuPageTableSize");
        if (ammTableMiB > title / MiB)
            SharpEmuLog.For("LOADER").Warn($"Ignoring amm.pagetableMemorySizeInMib {ammTableMiB}: exceeds the title budget.");
        else
            DeductTable(ammTableMiB * MiB, "amm.pagetableMemorySizeInMib");
        return new(remaining, size);

        void DeductTable(ulong requested, string field)
        {
            if (requested <= IncludedTable) return;
            ulong extra = requested - IncludedTable;
            if (extra >= remaining)
            {
                SharpEmuLog.For("LOADER").Warn($"Ignoring {field} ({requested} bytes): exceeds the remaining title budget.");
                return;
            }
            remaining -= extra;
        }
    }
}
