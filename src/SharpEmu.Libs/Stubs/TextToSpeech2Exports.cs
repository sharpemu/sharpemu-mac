// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Stubs;

/// <summary>
/// libSceTextToSpeech2 without a speech engine. The library has one session and no handles: initialize, open, speak,
/// close, terminate. It initializes, reports the system's text-to-speech setting as off, and refuses to open the
/// session, so a title leaves speech out instead of waiting for speech that never plays.
/// </summary>
/// <remarks>
/// The calls that need an open session therefore always fail with NOT_OPENED. The library's error codes come from one
/// public description (NOT_INITIALIZED from two); the console's code for an engine that cannot start is not known, so
/// opening keeps the generic NOT_IMPLEMENTED.
/// </remarks>
public static class TextToSpeech2Exports
{
    private const int ErrorInvalidArgument = unchecked((int)0x81A10001);
    private const int ErrorAlreadyInitialized = unchecked((int)0x81A10002);
    private const int ErrorNotInitialized = unchecked((int)0x81A10004);
    private const int ErrorNotOpened = unchecked((int)0x81A10006);

    private const uint SystemStatusDisabled = 0;

    private static int _initialized;

    internal static void ResetRuntimeState() => Volatile.Write(ref _initialized, 0);

    // (InitializeParameter*)
    [SysAbiExport(Nid = "UOjiprYwVNw", ExportName = "sceTextToSpeech2Initialize",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2Initialize(CpuContext ctx)
    {
        if (ctx[CpuRegister.Rdi] == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        return ctx.SetReturn(Interlocked.Exchange(ref _initialized, 1) == 0 ? 0 : ErrorAlreadyInitialized);
    }

    [SysAbiExport(Nid = "SoWHuVW0gpU", ExportName = "sceTextToSpeech2Terminate",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2Terminate(CpuContext ctx) =>
        ctx.SetReturn(Interlocked.Exchange(ref _initialized, 0) == 0 ? ErrorNotInitialized : 0);

    // (int* status)
    [SysAbiExport(Nid = "+352WTlGCQI", ExportName = "sceTextToSpeech2GetSystemStatus",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2GetSystemStatus(CpuContext ctx)
    {
        var statusAddress = ctx[CpuRegister.Rdi];
        if (statusAddress == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        if (!IsInitialized)
        {
            return ctx.SetReturn(ErrorNotInitialized);
        }

        return ctx.TryWriteUInt32(statusAddress, SystemStatusDisabled)
            ? ctx.SetReturn(0)
            : ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
    }

    // (OpenParameter*)
    [SysAbiExport(Nid = "X0HZNbSiqyg", ExportName = "sceTextToSpeech2Open",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2Open(CpuContext ctx) =>
        ctx[CpuRegister.Rdi] == 0 ? ctx.SetReturn(ErrorInvalidArgument)
        : !IsInitialized ? ctx.SetReturn(ErrorNotInitialized)
        : ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_IMPLEMENTED);

    [SysAbiExport(Nid = "t4e879M-cSw", ExportName = "sceTextToSpeech2Close",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2Close(CpuContext ctx) => SessionRequired(ctx);

    // (SpeakParameter*)
    [SysAbiExport(Nid = "8ntsRd07EQA", ExportName = "sceTextToSpeech2Speak",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2Speak(CpuContext ctx) =>
        ctx[CpuRegister.Rdi] == 0 ? ctx.SetReturn(ErrorInvalidArgument) : SessionRequired(ctx);

    [SysAbiExport(Nid = "2jiIxUmcsGo", ExportName = "sceTextToSpeech2Cancel",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2Cancel(CpuContext ctx) => SessionRequired(ctx);

    // (int* status)
    [SysAbiExport(Nid = "08JSg9p6bgQ", ExportName = "sceTextToSpeech2GetSpeechStatus",
        Target = Generation.Gen5, LibraryName = "libSceTextToSpeech2")]
    public static int TextToSpeech2GetSpeechStatus(CpuContext ctx) =>
        ctx[CpuRegister.Rdi] == 0 ? ctx.SetReturn(ErrorInvalidArgument) : SessionRequired(ctx);

    private static bool IsInitialized => Volatile.Read(ref _initialized) != 0;

    private static int SessionRequired(CpuContext ctx) =>
        ctx.SetReturn(IsInitialized ? ErrorNotOpened : ErrorNotInitialized);
}
