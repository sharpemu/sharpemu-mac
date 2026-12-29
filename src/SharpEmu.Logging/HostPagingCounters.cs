// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Logging;

/// <summary>
/// What the memory compressor has to do with this process: how much of it is compressed (or swapped) now, and how many pages
/// had to be decompressed because one of its threads, or a wire of its memory, needed them. macOS tells a process this only
/// about itself (task_info TASK_VM_INFO); vm_stat has the sum of the machine, which does not say who pays. macOS only.
/// </summary>
internal static class HostPagingCounters
{
    // task_vm_info_data_t of mach/task_info.h, as 32-bit words; the kernel fills in no more than it knows.
    private const int TaskVmInfo = 22;
    private const int Words = 93;
    private const int CompressedWord = 120 / 4;
    private const int FootprintWord = 144 / 4;
    private const int DecompressionsWord = 344 / 4;

    /// <summary>False where the system has no such counters. The count of decompressions wraps at 2^32.</summary>
    public static bool TryRead(out ulong compressedBytes, out ulong footprintBytes, out uint decompressions)
    {
        compressedBytes = footprintBytes = 0;
        decompressions = 0;
        if (!OperatingSystem.IsMacOS())
        {
            return false;
        }

        var words = new uint[Words];
        var count = (uint)Words;
        if (task_info(mach_task_self(), TaskVmInfo, words, ref count) != 0 || count <= DecompressionsWord)
        {
            return false;
        }

        compressedBytes = words[CompressedWord] | ((ulong)words[CompressedWord + 1] << 32);
        footprintBytes = words[FootprintWord] | ((ulong)words[FootprintWord + 1] << 32);
        decompressions = words[DecompressionsWord];
        return true;
    }

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern uint mach_task_self();

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int task_info(uint task, int flavor, [In, Out] uint[] info, ref uint count);
}
