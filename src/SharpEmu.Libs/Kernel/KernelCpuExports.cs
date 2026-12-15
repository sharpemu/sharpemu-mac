// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static class KernelCpuExports
{
    // sceKernelGetCurrentCpu lives in KernelSystemInfoExports (a stable per-thread index folded
    // onto the thread's affinity mask through GuestCpuOf).

    // The n-th allowed CPU of the mask, n being the host processor id modulo the number of allowed CPUs.
    internal static int GuestCpuOf(ulong affinityMask, int hostProcessor)
    {
        if (affinityMask == 0)
            return 0;
        var skip = (int)((uint)hostProcessor % (uint)System.Numerics.BitOperations.PopCount(affinityMask));
        for (; skip > 0; skip--)
            affinityMask &= affinityMask - 1;
        return System.Numerics.BitOperations.TrailingZeroCount(affinityMask);
    }

    [SysAbiExport(
        Nid = "fFkhOgztiCA",
        ExportName = "sceCoredumpUnregisterCoredumpHandler",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceCoredump")]
    public static int CoredumpUnregisterHandler(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }
}
