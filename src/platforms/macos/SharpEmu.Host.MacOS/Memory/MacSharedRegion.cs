// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Logging;

namespace SharpEmu.Host.MacOS;

/// <summary>
/// The address range a native arm64 process keeps for the system's shared libraries. macOS reserves
/// [0x1_8000_0000, 0xF_C000_0000) for them and uses the first few GiB; no mapping call that respects existing
/// mappings can place anything in the rest, and a PS5 program image belongs at 0x8_0000_0000. An x64 process has no
/// such reservation. <see cref="ReleaseUnused"/> gives the unused part back to the process, after which guest memory
/// is placed there exactly as in an x64 process.
/// </summary>
internal static unsafe partial class MacSharedRegion
{
    /// <summary>Where the reservation ends, and where the range macOS blocks for good begins.</summary>
    internal const ulong End = 0xF_C000_0000;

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
    private static readonly Lazy<ulong> Released = new(Release);

    /// <summary>
    /// Turns the unused part of the reservation into free address space, once per process.
    /// </summary>
    /// <returns>Where the free part starts, or 0 when this process has no reservation to give back.</returns>
    public static ulong ReleaseUnused() => Released.Value;

    private static ulong Release()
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
        if (FindUsed(start) is var used && used < End)
        {
            throw new PlatformNotSupportedException(
                $"macOS has something mapped at 0x{used:X}, inside the range guest programs are loaded to (0x{start:X} to 0x{End:X}).");
        }

        // Unmapping the reservation is refused. Mapping over it is not, and what was mapped over it can be unmapped.
        var size = (nuint)(End - start);
        if (mmap((nint)start, size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) != (nint)start ||
            munmap((nint)start, size) != 0)
        {
            throw new PlatformNotSupportedException(
                $"macOS did not give back the unused library range 0x{start:X} to 0x{End:X} (errno {Marshal.GetLastPInvokeError()}).");
        }

        Log.Info($"Guest address range 0x{start:X} to 0x{End:X} is free; the system libraries end at 0x{libraries + length:X}.");
        return start;
    }

    /// <summary>
    /// The first address from <paramref name="address"/> to the end of the reservation where something is mapped. The
    /// kernel fills what is unused with an entry that can never be made accessible.
    /// </summary>
    private static ulong FindUsed(ulong address)
    {
        const int maximumProtection = 1;
        var info = stackalloc uint[VM_REGION_SUBMAP_SHORT_INFO_COUNT_64];
        while (address < End)
        {
            var region = address;
            ulong size = 0;
            // The whole reservation is one submap. At this depth its entries answer, not the submap itself.
            var depth = uint.MaxValue;
            var count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
            var result = mach_vm_region_recurse(mach_task_self(), ref region, ref size, ref depth, info, ref count);
            if (result == KERN_INVALID_ADDRESS)
            {
                // Nothing from here on.
                return End;
            }

            if (result != KERN_SUCCESS)
            {
                // The caller maps over what this says is free, so it must not be a guess.
                throw new PlatformNotSupportedException($"macOS did not say what is mapped at 0x{address:X} (kernel error {result}).");
            }

            if (info[maximumProtection] != PROT_NONE)
            {
                return Math.Max(region, address);
            }

            address = region + size;
        }

        return End;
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
