// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Lets the emulator open guest memory that its own native code has just failed to access, for example a copy into a
/// page that is watched for writes.
/// </summary>
/// <remarks>
/// Not for managed code: the runtime ends the process when a signal handler calls back into C# from there. Managed code
/// has to open guest memory before it touches it.
/// </remarks>
public static unsafe partial class HostFaults
{
    /// <summary>struct guest_fault.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Fault
    {
        public ulong Pc;
        public ulong Address;
        public uint IsWrite;
        public uint IsMisaligned;
        public ulong* Registers;
    }

    /// <summary>
    /// Has every access fault outside of translated code brought to <paramref name="resolve"/>, except for those at the
    /// lowest addresses, which .NET turns into NullReferenceException. It runs in a signal handler on the faulting
    /// thread and returns nonzero when the access may be tried again. A later call replaces it.
    /// </summary>
    public static void Install(delegate* unmanaged<Fault*, int> resolve)
    {
        if (sharpemu_host_faults_install(resolve) == 0)
        {
            throw new InvalidOperationException("The handler for memory faults could not be installed.");
        }
    }

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial int sharpemu_host_faults_install(delegate* unmanaged<Fault*, int> resolve);
}
