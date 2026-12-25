// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Diagnostics;

/// <summary>
/// libSceRazorCpu with no profiler attached, as on a retail console: a title may mark up its work, nothing records it,
/// and every call returns 0 without reading its arguments. For the two queries 0 means "no capture runs".
/// </summary>
/// <remarks>
/// The data-tag, callback and capture-start functions are left out: some of them return sizes or take callbacks, and
/// their behaviour without a profiler is not known.
/// </remarks>
public static class RazorCpuExports
{
    [SysAbiExport(Nid = "zw+celG7zSI", ExportName = "sceRazorCpuPushMarker",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int PushMarker(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "uZrOwuNJX-M", ExportName = "sceRazorCpuPushMarkerStatic",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int PushMarkerStatic(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "YpkGsMXP3ew", ExportName = "sceRazorCpuPopMarker",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int PopMarker(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "Ax7NjOzctIM", ExportName = "sceRazorCpuSync",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int Sync(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "XCuZoBSVFG8", ExportName = "sceRazorCpuNamedSync",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int NamedSync(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "EboejOQvLL4", ExportName = "sceRazorCpuIsCapturing",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int IsCapturing(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "sPhrQD31ClM", ExportName = "sceRazorCpuFlushOccurred",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int FlushOccurred(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "njGikRrxkC0", ExportName = "sceRazorCpuPlotValue",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int PlotValue(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "G3brhegfyNg", ExportName = "sceRazorCpuWriteBookmark",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int WriteBookmark(CpuContext ctx) => ctx.SetReturn(0);

    // The job manager module that titles ship reports each sequence, job and dispatch.
    [SysAbiExport(Nid = "9FowWFMEIM8", ExportName = "sceRazorCpuJobManagerSequence",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int JobManagerSequence(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "KP+TBWGHlgs", ExportName = "sceRazorCpuJobManagerJob",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int JobManagerJob(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "dnEdyY4+klQ", ExportName = "sceRazorCpuJobManagerDispatch",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int JobManagerDispatch(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "6rUvx-6QmYc", ExportName = "sceRazorCpuWorkloadSubmit",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int WorkloadSubmit(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "eRn6vlfK6ac", ExportName = "sceRazorCpuWorkloadRunBegin",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int WorkloadRunBegin(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(Nid = "q1GxBfGHO0s", ExportName = "sceRazorCpuWorkloadRunEnd",
        Target = Generation.Gen5, LibraryName = "libSceRazorCpu")]
    public static int WorkloadRunEnd(CpuContext ctx) => ctx.SetReturn(0);
}
