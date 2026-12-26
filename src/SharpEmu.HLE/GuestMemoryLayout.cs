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

    // Where the console loads a PS5 program; its modules follow, all within one 4 GiB area.
    public const ulong ConsoleImageBase = 0x8_0000_0000;
    public const ulong ImageAreaBytes = 0x1_0000_0000;

    /// <summary>
    /// Where this process loads a PS5 program. PS5 programs are position independent, so a host that needs the
    /// console's addresses for itself gives them others (<see cref="MoveLowAddresses"/>).
    /// </summary>
    public static ulong ImageBase { get; private set; } = ConsoleImageBase;

    /// <summary>
    /// Whether the addresses below the application area are the guest's. They are not on a host that has its own memory
    /// among them; the kernel then places a title's mappings above the host's instead of between them.
    /// </summary>
    public static bool LowAddressesAreGuests => ImageBase == ConsoleImageBase;

    /// <summary>
    /// Called by the host at start-up, before a program is loaded, when it keeps the low addresses: where programs and the
    /// stacks of guest threads go instead. Both stay below <see cref="HostPlacementStart"/>.
    /// </summary>
    public static void MoveLowAddresses(ulong imageBase, ulong stackAreaStart) =>
        (ImageBase, StackAreaStart) = (imageBase, stackAreaStart);

    // The PS5 application area, where a title's mappings and reservations live.
    public const ulong UserAreaStart = 0x10_0000_0000;
    public const ulong UserAreaEnd = 0xFC_0000_0000;

    // Where the stacks of guest threads are. On the console they are below the application area, like every
    // address a title is given, and titles rely on it: a script engine commits the entry of its stack in a table
    // it has reserved with one entry for each page of the console's address space, and stops the title when that
    // fails. No title maps this range: the console keeps [0x8_0000_0000, 0x10_0000_0000) for images and the system,
    // modules and the code generated next to them end far below, and GuestAddressWindow starts at the end.
    // macOS only: Windows holds the range for images, and Linux still has its stacks at 47-bit addresses.
    // A host that keeps the low addresses has them elsewhere in the console's address space (MoveLowAddresses).
    public const ulong UsualStackAreaStart = 0xB_6000_0000;
    public const ulong StackAreaBytes = 0x4_2000_0000;

    public static ulong StackAreaStart { get; private set; } = UsualStackAreaStart;
    public static ulong StackAreaEnd => StackAreaStart + StackAreaBytes;

    // The main thread's stack goes down from the first slot, the others start 256 MiB below it.
    public static ulong MainThreadStackSlot => StackAreaEnd - 0x1000_0000;
    public static ulong GuestThreadStackSlot => StackAreaEnd - 0x2000_0000;

    public static bool HostKeepsStacksInTheArea => OperatingSystem.IsMacOS();

    public static bool IsInStackArea(ulong address, ulong size) =>
        HostKeepsStacksInTheArea && address >= StackAreaStart && address < StackAreaEnd && size <= StackAreaEnd - address;

    // A kernel-chosen address is never between the stacks. The search goes on behind the area, and behind the blocked
    // window where the host has one: the part of the window's granule below it would need translation. Moved stacks have
    // the moved programs right behind them, so there it goes on where the kernel's own placements begin.
    public static bool OverlapsStackArea(ulong address, ulong size) =>
        HostKeepsStacksInTheArea && address < StackAreaEnd && size > StackAreaStart - Math.Min(address, StackAreaStart);

    public static ulong SearchStartPastStacks =>
        !LowAddressesAreGuests ? HostPlacementStart : HostBlocksUserAreaStart ? HostBlockedWindowEnd : StackAreaEnd;

    // macOS 27 keeps [0xF_C000_0000, 0x70_0000_0000) to itself (Libs GuestVaHole): the first
    // 0x60_0000_0000 bytes of the application area cannot be mapped there. A title that asks the
    // kernel for more address space than what is left below UserAreaEnd (Unreal reserves
    // 0xC0_0000_0000 in one piece) can only be served above the window, so for such a title the
    // area keeps the console's size and ends that much higher (Libs KernelMemoryCompatExports).
    // Everything that covers "all guest addresses" (the address ranges held at startup, the GPU
    // memory trackers, the GPU process's replica) reaches at least this far.
    public const ulong HostBlockedWindowEnd = 0x70_0000_0000;

    // Where the addresses begin that the kernel gives a title above the window. A native arm64 process
    // has its own heaps (malloc, the GC's ranges) right behind the window, from a random address on. The
    // kernel leaves them the first 64 GiB, so what it answers does not depend on where they are. A title
    // that insists on an address in there gets it if the host has nothing at it, and is refused otherwise.
#if SHARPEMU_NATIVE_ARM64
    public const ulong HostPlacementStart = 0x80_0000_0000;
#else
    public const ulong HostPlacementStart = HostBlockedWindowEnd;
#endif
    public const ulong ShiftedUserAreaEnd = HostPlacementStart + (UserAreaEnd - UserAreaStart);

    // The one place that says which hosts those are (GuestVaHole.BlocksFixed reads it).
    // A native arm64 process has the blocked range on every macOS, one under Rosetta since macOS 27.
#if SHARPEMU_NATIVE_ARM64
    public static bool HostBlocksUserAreaStart => OperatingSystem.IsMacOS();
#else
    public static bool HostBlocksUserAreaStart => OperatingSystem.IsMacOSVersionAtLeast(27);
#endif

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
