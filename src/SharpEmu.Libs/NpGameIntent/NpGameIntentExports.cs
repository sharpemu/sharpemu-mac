// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Threading;
using SharpEmu.HLE;

namespace SharpEmu.Libs.NpGameIntent;

public static class NpGameIntentExports
{
    private const int ErrorInvalidArgument = unchecked((int)0x80553804);
    private const int ErrorIntentNotFound = unchecked((int)0x80553806);
    private const int ErrorValueNotFound = unchecked((int)0x80553807);

    private static int _initialized;

    [SysAbiExport(
        Nid = "m87BHxt-H60",
        ExportName = "sceNpGameIntentInitialize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpGameIntent")]
    public static int NpGameIntentInitialize(CpuContext ctx)
    {
        Interlocked.Exchange(ref _initialized, 1);
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // (IntentInfo* {u64 size, int userId, char type[], data}). An intent is how the system hands a started title an
    // activity or a session to join. The launcher has none, so there is never one to receive.
    [SysAbiExport(
        Nid = "jEIXUAr9XE8",
        ExportName = "sceNpGameIntentReceiveIntent",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpGameIntent")]
    public static int NpGameIntentReceiveIntent(CpuContext ctx) =>
        ctx.SetReturn(ctx[CpuRegister.Rdi] == 0 ? ErrorInvalidArgument : ErrorIntentNotFound);

    // (IntentData*, char* key, char* value, size_t size): reads the data of a received intent.
    [SysAbiExport(
        Nid = "rPl0INNc-M8",
        ExportName = "sceNpGameIntentGetPropertyValueString",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpGameIntent")]
    public static int NpGameIntentGetPropertyValueString(CpuContext ctx) =>
        ctx.SetReturn(
            ctx[CpuRegister.Rdi] == 0 || ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0 ||
            ctx[CpuRegister.Rcx] == 0
                ? ErrorInvalidArgument
                : ErrorValueNotFound);
}
