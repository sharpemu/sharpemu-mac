// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Np;

/// <summary>
/// libSceNpSessionSignaling on a console that is not signed in to PSN: contexts can be created and destroyed, a
/// connection to another player cannot be started, so there is never a group or a connection to ask about.
/// </summary>
public static class NpSessionSignalingExports
{
    private const int NpErrorSignedOut = unchecked((int)0x80550006);
    private const int ErrorNotInitialized = unchecked((int)0x80553301);
    private const int ErrorAlreadyInitialized = unchecked((int)0x80553302);
    private const int ErrorInvalidArgument = unchecked((int)0x80553303);
    private const int ErrorContextNotFound = unchecked((int)0x80553308);
    private const int ErrorGroupNotFound = unchecked((int)0x8055330A);
    private const int ErrorConnectionNotFound = unchecked((int)0x8055330C);

    private static readonly object _gate = new();
    private static readonly HashSet<int> _contexts = [];
    private static bool _initialized;
    private static int _nextContextId;

    internal static void ResetRuntimeState()
    {
        lock (_gate)
        {
            _contexts.Clear();
            _initialized = false;
            _nextContextId = 0;
        }
    }

    // (InitializeParameter*)
    [SysAbiExport(
        Nid = "ysmw6J-P8Ak",
        ExportName = "sceNpSessionSignalingInitialize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingInitialize(CpuContext ctx)
    {
        lock (_gate)
        {
            if (_initialized)
            {
                return ctx.SetReturn(ErrorAlreadyInitialized);
            }

            _initialized = true;
            return ctx.SetReturn(0);
        }
    }

    [SysAbiExport(
        Nid = "CqJuNXo5yiM",
        ExportName = "sceNpSessionSignalingTerminate",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingTerminate(CpuContext ctx)
    {
        lock (_gate)
        {
            if (!_initialized)
            {
                return ctx.SetReturn(ErrorNotInitialized);
            }

            _initialized = false;
            _contexts.Clear();
            return ctx.SetReturn(0);
        }
    }

    // (CreateContextParameter*, int* contextId)
    [SysAbiExport(
        Nid = "aBuX0PX-T7I",
        ExportName = "sceNpSessionSignalingCreateContext2",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingCreateContext2(CpuContext ctx)
    {
        var outAddress = ctx[CpuRegister.Rsi];
        if (ctx[CpuRegister.Rdi] == 0 || outAddress == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        lock (_gate)
        {
            if (!_initialized)
            {
                return ctx.SetReturn(ErrorNotInitialized);
            }

            var id = _nextContextId + 1;
            if (!ctx.TryWriteUInt32(outAddress, unchecked((uint)id)))
            {
                return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            _nextContextId = id;
            _contexts.Add(id);
            return ctx.SetReturn(0);
        }
    }

    // (int context)
    [SysAbiExport(
        Nid = "Z9Q9LzQDXf0",
        ExportName = "sceNpSessionSignalingDestroyContext",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingDestroyContext(CpuContext ctx)
    {
        lock (_gate)
        {
            return ctx.SetReturn(
                !_initialized ? ErrorNotInitialized
                : _contexts.Remove(unchecked((int)ctx[CpuRegister.Rdi])) ? 0
                : ErrorContextNotFound);
        }
    }

    // (int context, ...): starts the preparation for connections.
    [SysAbiExport(
        Nid = "r8mVMwlafF8",
        ExportName = "sceNpSessionSignalingRequestPrepare",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingRequestPrepare(CpuContext ctx) => Answer(ctx, NpErrorSignedOut);

    // (int context, char* sessionId, int sessionType, options*, int* group)
    [SysAbiExport(
        Nid = "r4XacqHvkn4",
        ExportName = "sceNpSessionSignalingActivateSession",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingActivateSession(CpuContext ctx) => Answer(ctx, NpErrorSignedOut);

    // (int context, peer*, ...)
    [SysAbiExport(
        Nid = "9r7dM3puxMk",
        ExportName = "sceNpSessionSignalingActivateUser",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingActivateUser(CpuContext ctx) => Answer(ctx, NpErrorSignedOut);

    // (int context, int group)
    [SysAbiExport(
        Nid = "cQkBH-pXhF0",
        ExportName = "sceNpSessionSignalingDeactivate",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingDeactivate(CpuContext ctx) => Answer(ctx, ErrorGroupNotFound);

    // (int context, int connection, int kind, info*)
    [SysAbiExport(
        Nid = "yJw2m6UWDYU",
        ExportName = "sceNpSessionSignalingGetConnectionInfo",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingGetConnectionInfo(CpuContext ctx) => Answer(ctx, ErrorConnectionNotFound);

    // (int context, int connection, status*, ...)
    [SysAbiExport(
        Nid = "n1fn2KFeLDA",
        ExportName = "sceNpSessionSignalingGetConnectionStatus",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingGetConnectionStatus(CpuContext ctx) => Answer(ctx, ErrorConnectionNotFound);

    // (int context, info*): the address other players would reach this console at.
    [SysAbiExport(
        Nid = "OTilStjd9L8",
        ExportName = "sceNpSessionSignalingGetLocalNetInfo",
        Target = Generation.Gen5,
        LibraryName = "libSceNpSessionSignaling")]
    public static int NpSessionSignalingGetLocalNetInfo(CpuContext ctx) => Answer(ctx, NpErrorSignedOut);

    // The answer of a call on a live context, or why the context in rdi is not one.
    private static int Answer(CpuContext ctx, int offlineResult)
    {
        lock (_gate)
        {
            return ctx.SetReturn(
                !_initialized ? ErrorNotInitialized
                : !_contexts.Contains(unchecked((int)ctx[CpuRegister.Rdi])) ? ErrorContextNotFound
                : offlineResult);
        }
    }
}
