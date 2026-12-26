// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.Logging;

namespace SharpEmu.Host.MacOS;

/// <summary>
/// Settles where a native arm64 process puts the guest's low addresses, [0x2_0000_0000, 0xF_C000_0000), where the
/// console loads programs (0x8_0000_0000) and places what a title maps. An x64 process has them to itself.
/// </summary>
/// <remarks>
/// <para>
/// macOS 27 reserves all of [0x1_8000_0000, 0xF_C000_0000) for the system's shared libraries and uses the first few
/// GiB. No mapping call that respects existing mappings can place anything in the rest, but it can be given back to the
/// process, after which guest memory is placed there exactly as in an x64 process.
/// </para>
/// <para>
/// macOS 26 ends that reservation at 0x3_0000_0000, and what follows belongs to the process. Its memory allocator takes
/// 24 GiB of it at an address that is random between 16 and 39 GiB, before any code of ours runs, and ends the process
/// if it cannot (libmalloc, xzm_main_malloc_zone_init_range_groups). The console's program address is inside that
/// block in most runs, so in every run programs go to 0x7E_0000_0000, the stacks of guest threads right below them, and
/// the kernel places memory above them (<see cref="GuestMemoryLayout.MoveLowAddresses"/>). A title that insists on a low
/// address gets it if it is free.
/// </para>
/// </remarks>
internal static unsafe partial class MacSharedRegion
{
    /// <summary>Where the range macOS blocks for good begins.</summary>
    internal const ulong End = 0xF_C000_0000;

    // Moved programs are below the first address the kernel gives a title (GuestMemoryLayout.HostPlacementStart), which
    // the console's own user addresses reach too: a title that packs a pointer into 40 bits still can. On macOS 26
    // nothing is there and the first slot is always free. On macOS 27 the allocator's block is there, at random.
    private const ulong FirstSlot = 0x7E_0000_0000;
    private const ulong LastSlot = GuestMemoryLayout.HostBlockedWindowEnd;

    // How far apart the places are that are tried for the stacks, and the least room that will do: over 200 of them.
    private const ulong StackAreaStep = 256UL << 20;
    private const ulong LeastStackRoom = 4UL << 30;

    // The kernel splits the reservation at the size of a second-level translation table.
    private const ulong TableSpan = 32UL << 20;

    private const int KERN_SUCCESS = 0;
    private const int KERN_INVALID_ADDRESS = 1;
    private const int VM_REGION_SUBMAP_SHORT_INFO_COUNT_64 = 12;
    private const int PROT_NONE = 0;
    private const int MAP_PRIVATE = 0x02;
    private const int MAP_FIXED = 0x10;
    private const int MAP_ANON = 0x1000;

    private static readonly SharpEmuLogger Log = SharpEmuLog.For("HOST");
    private static readonly Lazy<ulong> Prepared = new(Prepare);

    /// <summary>
    /// Turns the unused part of the reservation into free address space, or moves the guest's programs out of a range
    /// that is not the guest's, once per process.
    /// </summary>
    /// <returns>Where the guest's part of the range starts, or 0 when it has none.</returns>
    public static ulong PrepareLowAddresses() => Prepared.Value;

    private static ulong Prepare()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            return 0;
        }

        nuint length = 0;
        var libraries = _dyld_get_shared_cache_range(ref length);
        if (libraries == 0 || libraries + length >= End)
        {
            throw new PlatformNotSupportedException(
                $"The system libraries are at 0x{libraries:X}+0x{length:X}, not below 0x{End:X} where this build expects them.");
        }

        var start = (libraries + length + TableSpan - 1) & ~(TableSpan - 1);
        if (ReservationEnd(libraries + length) < End)
        {
            MovePrograms("this macOS uses them itself");
            return 0;
        }

        // Unmapping the reservation is refused. Mapping over it is not, and what was mapped over it can be unmapped.
        var size = (nuint)(End - start);
        if (mmap((nint)start, size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) != (nint)start ||
            munmap((nint)start, size) != 0)
        {
            throw new PlatformNotSupportedException(
                $"macOS did not give back the unused library range 0x{start:X} to 0x{End:X} (errno {Marshal.GetLastPInvokeError()}).");
        }

        // 0 gives a process on macOS 27 the layout it has on macOS 26: the range is free, and not the guest's.
        if (Environment.GetEnvironmentVariable("SHARPEMU_GUEST_LOW_ADDRESSES") == "0")
        {
            MovePrograms("SHARPEMU_GUEST_LOW_ADDRESSES=0");
            return 0;
        }

        Log.Info($"Guest address range 0x{start:X} to 0x{End:X} is free; the system libraries end at 0x{libraries + length:X}.");
        return start;
    }

    private static void MovePrograms(string reason)
    {
        var images = FindImageArea(reason);
        var stacks = FindStackArea(images, reason, out var room);
        GuestMemoryLayout.MoveLowAddresses(images, stacks);
        Log.Info($"The guest does not get the addresses below 0x{End:X} ({reason}): programs are loaded at 0x{images:X}, " +
            $"thread stacks at 0x{stacks:X} (0x{room:X} bytes free), and the kernel places memory from " +
            $"0x{GuestMemoryLayout.HostPlacementStart:X}.");
    }

    private static ulong FindImageArea(string reason)
    {
        for (var slot = FirstSlot; slot >= LastSlot; slot -= GuestMemoryLayout.ImageAreaBytes)
        {
            if (!TryGetRegion(slot, out var region, out _, out _) || region >= slot + GuestMemoryLayout.ImageAreaBytes)
            {
                return slot;
            }
        }

        throw new PlatformNotSupportedException(
            $"macOS uses the addresses programs are loaded to ({reason}), and between 0x{LastSlot:X} and " +
            $"0x{FirstSlot + GuestMemoryLayout.ImageAreaBytes:X} no 0x{GuestMemoryLayout.ImageAreaBytes:X} bytes are free.");
    }

    /// <summary>
    /// Where the stacks of guest threads go. They are placed from the top of their area down, and what is taken there is
    /// passed over, so the place with the most room at its top is the best one. On macOS 26 that is all of the area right
    /// below the programs.
    /// </summary>
    private static ulong FindStackArea(ulong images, string reason, out ulong room)
    {
        const ulong size = GuestMemoryLayout.StackAreaBytes;
        var best = 0UL;
        room = 0;
        for (var start = FirstSlot + 2 * GuestMemoryLayout.ImageAreaBytes - size; start >= LastSlot && room < size; start -= StackAreaStep)
        {
            var end = start + size;
            if (start < images + GuestMemoryLayout.ImageAreaBytes && images < end)
            {
                continue;
            }

            var taken = start;
            while (taken < end && TryGetRegion(taken, out var region, out var bytes, out _) && region < end)
            {
                taken = region + bytes;
            }

            if (taken < end && end - taken > room)
            {
                (best, room) = (start, end - taken);
            }
        }

        return room >= LeastStackRoom ? best : throw new PlatformNotSupportedException(
            $"macOS uses the addresses of guest threads' stacks ({reason}), and between 0x{LastSlot:X} and " +
            $"0x{FirstSlot + 2 * GuestMemoryLayout.ImageAreaBytes:X} only 0x{room:X} bytes are free for them.");
    }

    /// <summary>
    /// How far the reservation reaches unused from <paramref name="address"/>. The kernel fills what is unused with
    /// entries that can never be made accessible, in a submap of its own.
    /// </summary>
    private static ulong ReservationEnd(ulong address)
    {
        while (address < End && TryGetRegion(address, out var region, out var size, out var reserved) && region <= address && reserved)
        {
            address = region + size;
        }

        return address;
    }

    /// <summary>The first mapping that ends above <paramref name="address"/>.</summary>
    private static bool TryGetRegion(ulong address, out ulong region, out ulong size, out bool reserved)
    {
        const int maximumProtection = 1;
        var info = stackalloc uint[VM_REGION_SUBMAP_SHORT_INFO_COUNT_64];
        region = address;
        size = 0;
        // The whole reservation is one submap. At this depth its entries answer, not the submap itself.
        var depth = uint.MaxValue;
        var count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
        var result = mach_vm_region_recurse(mach_task_self(), ref region, ref size, ref depth, info, ref count);
        if (result is not (KERN_SUCCESS or KERN_INVALID_ADDRESS))
        {
            // The caller maps over what this says is free, so it must not be a guess.
            throw new PlatformNotSupportedException($"macOS did not say what is mapped at 0x{address:X} (kernel error {result}).");
        }

        reserved = result == KERN_SUCCESS && depth > 0 && info[maximumProtection] == PROT_NONE;
        return result == KERN_SUCCESS;
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial ulong _dyld_get_shared_cache_range(ref nuint length);

    [LibraryImport("libSystem.B.dylib")]
    private static partial uint mach_task_self();

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_vm_region_recurse(
        uint task, ref ulong address, ref ulong size, ref uint nestingDepth, uint* info, ref int infoCount);

    [LibraryImport("libc", SetLastError = true)]
    private static partial nint mmap(nint address, nuint length, int protection, int flags, int descriptor, long offset);

    [LibraryImport("libc", SetLastError = true)]
    private static partial int munmap(nint address, nuint length);
}
