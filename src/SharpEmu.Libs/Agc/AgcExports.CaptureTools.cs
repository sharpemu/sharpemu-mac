// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    // Whether a GPU capture tool is at work: never, on a retail console and here. The SDK's inline wrappers turn the
    // result into a bool with "!= 0", so the error code of a missing export read as "yes" to all three questions.

    [SysAbiExport(
        Nid = "Ddwk4gLT5j0",
        ExportName = "sceAgcDriverIsCaptureInProgress",
        Target = Generation.Gen5,
        LibraryName = "libSceAgcDriver")]
    public static int DriverIsCaptureInProgress(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(
        Nid = "+TN0oRTBxJQ",
        ExportName = "sceAgcDriverIsTraceInProgress",
        Target = Generation.Gen5,
        LibraryName = "libSceAgcDriver")]
    public static int DriverIsTraceInProgress(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(
        Nid = "qspAL8bgcBY",
        ExportName = "sceAgcDriverIsSubmitValidationEnabled",
        Target = Generation.Gen5,
        LibraryName = "libSceAgcDriver")]
    public static int DriverIsSubmitValidationEnabled(CpuContext ctx) => ctx.SetReturn(0);
}
