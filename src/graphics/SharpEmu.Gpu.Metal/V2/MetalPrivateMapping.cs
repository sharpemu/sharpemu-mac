// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A second, read-write mapping of pages this process already maps, side by side in the order asked for. A no-copy buffer
/// takes the protection its pages have as it is made: over a range with one read-only page the GPU gets all of it
/// read-only, for as long as the buffer lives, and drops every store without an error. Guest pages are read-only whenever a
/// CPU store to them is watched, so a buffer the GPU stores through cannot be made over the guest's own mapping. Nothing
/// protects this one: only the buffer uses it.
/// </summary>
internal static partial class MetalPrivateMapping
{
    private const int Success = 0;
    private const int FlagsAnywhere = 0x0001;
    private const int FlagsFixedOverwrite = 0x4000;
    private const ulong AlignmentMask = 0xFFFF;
    private const int ProtectNone = 0;
    private const int ProtectReadWrite = 3;
    private const uint InheritNone = 2;

    // mach_task_self() is a macro over this variable of the C library.
    private static readonly uint Task = unchecked((uint)Marshal.ReadInt32(
        NativeLibrary.GetExport(NativeLibrary.Load("libSystem.B.dylib"), "mach_task_self_")));

    /// <summary>
    /// Maps the runs one behind the other. Each source is mapped read-write, and starts and ends on a host page; the lengths
    /// add up to <paramref name="length"/>. False, with nothing mapped, when the kernel refuses any of it or a source turns
    /// out not to be writable.
    /// </summary>
    public static bool TryCreate(IReadOnlyList<(ulong Source, ulong Length)> runs, ulong length, out ulong address)
    {
        address = 0;
        // The whole range is taken first, so no other thread's mapping can land between two runs.
        ulong start = 0;
        if (mach_vm_map(Task, ref start, length, AlignmentMask, FlagsAnywhere, 0, 0, 0, ProtectNone, ProtectReadWrite,
                InheritNone) != Success)
        {
            return false;
        }

        ulong mapped = 0;
        foreach (var (source, size) in runs)
        {
            var target = start + mapped;
            if (size > length - mapped ||
                mach_vm_remap(Task, ref target, size, 0, FlagsFixedOverwrite, Task, source, 0, out var current, out _,
                    InheritNone) != Success ||
                target != start + mapped || (current & ProtectReadWrite) != ProtectReadWrite)
            {
                Release(start, length);
                return false;
            }

            mapped += size;
        }

        if (mapped != length)
        {
            Release(start, length);
            return false;
        }

        address = start;
        return true;
    }

    /// <summary>Unmaps what <see cref="TryCreate"/> mapped; the buffer over it is released first.</summary>
    public static void Release(ulong address, ulong length)
    {
        if (address != 0)
        {
            _ = mach_vm_deallocate(Task, address, length);
        }
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_vm_map(uint task, ref ulong address, ulong size, ulong mask, int flags,
        uint memoryObject, ulong offset, int copy, int currentProtection, int maximumProtection, uint inheritance);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_vm_remap(uint targetTask, ref ulong targetAddress, ulong size, ulong mask, int flags,
        uint sourceTask, ulong sourceAddress, int copy, out int currentProtection, out int maximumProtection,
        uint inheritance);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_vm_deallocate(uint task, ulong address, ulong size);
}
