// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// Where the GPU backend asks whether a shader store could have reached guest bytes since a mapping-table version
/// (<see cref="KernelMemoryCompatExports.MayGpuWriteSince"/>). In one process that is the kernel's own table; the
/// two-process split's GPU process has no guest mapping table and points this at a call to the guest process.
/// </summary>
public static class GpuWriteProtection
{
    private static Func<ulong, ulong, long, bool> _mayGpuWriteSince = KernelMemoryCompatExports.MayGpuWriteSince;

    /// <summary>True when a GPU store may have reached any byte of [address, address + size) since version.</summary>
    public static bool MayGpuWriteSince(ulong address, ulong size, long version) =>
        Volatile.Read(ref _mayGpuWriteSince)(address, size, version);

    /// <summary>Replaces the answer (the split's GPU process asks the guest process).</summary>
    public static void Use(Func<ulong, ulong, long, bool> mayGpuWriteSince) =>
        Volatile.Write(ref _mayGpuWriteSince, mayGpuWriteSince);
}
