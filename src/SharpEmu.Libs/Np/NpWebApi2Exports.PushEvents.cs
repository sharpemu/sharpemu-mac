// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Np;

// Push events come from the PSN servers, so a registered callback is never called. The handles, filters, callbacks
// and push contexts still live and die as on the console, because a title checks every step of the set-up.
public static partial class NpWebApi2Exports
{
    private const uint InvalidServiceLabel = uint.MaxValue;

    // A push context id is the text form of a UUID with its terminator.
    private const int PushContextIdLength = 36;

    // (int libraryContext)
    [SysAbiExport(
        Nid = "WV1GwM32NgY",
        ExportName = "sceNpWebApi2PushEventCreateHandle",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventCreateHandle(CpuContext ctx) =>
        WithLibraryContext(ctx, static library =>
        {
            var id = ++library.LastPushEventHandleId;
            library.PushEventHandles.Add(id);
            return id;
        });

    // (int libraryContext, int handle)
    [SysAbiExport(
        Nid = "fIATVMo4Y1w",
        ExportName = "sceNpWebApi2PushEventDeleteHandle",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventDeleteHandle(CpuContext ctx) =>
        WithLibraryContext(ctx, library =>
            library.PushEventHandles.Remove(unchecked((int)ctx[CpuRegister.Rsi])) ? 0 : ErrorHandleNotFound);

    // (int libraryContext, int handle). A handle carries one blocking call at a time, and none blocks here.
    [SysAbiExport(
        Nid = "1OLgvahaSco",
        ExportName = "sceNpWebApi2PushEventAbortHandle",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventAbortHandle(CpuContext ctx) => CheckPushEventHandle(ctx);

    // (int libraryContext, int handle, u32 microseconds)
    [SysAbiExport(
        Nid = "KWkc6Q3tjXc",
        ExportName = "sceNpWebApi2PushEventSetHandleTimeout",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventSetHandleTimeout(CpuContext ctx) => CheckPushEventHandle(ctx);

    private static int CheckPushEventHandle(CpuContext ctx) =>
        WithLibraryContext(ctx, library =>
            library.PushEventHandles.Contains(unchecked((int)ctx[CpuRegister.Rsi])) ? 0 : ErrorHandleNotFound);

    // (int libraryContext, int handle, char* serviceName or null, u32 serviceLabel, FilterParameter*, size_t count)
    [SysAbiExport(
        Nid = "MsaFhR+lPE4",
        ExportName = "sceNpWebApi2PushEventCreateFilter",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventCreateFilter(CpuContext ctx)
    {
        var serviceNameWithoutLabel =
            ctx[CpuRegister.Rdx] != 0 && unchecked((uint)ctx[CpuRegister.Rcx]) == InvalidServiceLabel;
        if (serviceNameWithoutLabel || ctx[CpuRegister.R8] == 0 || ctx[CpuRegister.R9] == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        return WithLibraryContext(ctx, library =>
        {
            if (!library.PushEventHandles.Contains(unchecked((int)ctx[CpuRegister.Rsi])))
            {
                return ErrorHandleNotFound;
            }

            var id = ++library.LastPushEventFilterId;
            library.PushEventFilters.Add(id);
            return id;
        });
    }

    // (int libraryContext, int filter)
    [SysAbiExport(
        Nid = "KJdPcOGmK58",
        ExportName = "sceNpWebApi2PushEventDeleteFilter",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventDeleteFilter(CpuContext ctx) =>
        WithLibraryContext(ctx, library =>
            library.PushEventFilters.Remove(unchecked((int)ctx[CpuRegister.Rsi]))
                ? 0
                : ErrorPushEventFilterNotFound);

    // (int userContext, int filter, callback, void* argument)
    [SysAbiExport(
        Nid = "fY3QqeNkF8k",
        ExportName = "sceNpWebApi2PushEventRegisterCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventRegisterCallback(CpuContext ctx) =>
        RegisterCallback(ctx, static user => user.PushEventCallbacks);

    // (int userContext, int filter, callback, void* argument)
    [SysAbiExport(
        Nid = "lxtHJMwBsaU",
        ExportName = "sceNpWebApi2PushEventRegisterPushContextCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventRegisterPushContextCallback(CpuContext ctx) =>
        RegisterCallback(ctx, static user => user.PushContextCallbacks);

    private static int RegisterCallback(CpuContext ctx, Func<UserContext, HashSet<int>> callbacks)
    {
        if (ctx[CpuRegister.Rdx] == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        return WithUserContext(ctx, (library, user) =>
        {
            if (!library.PushEventFilters.Contains(unchecked((int)ctx[CpuRegister.Rsi])))
            {
                return ErrorPushEventFilterNotFound;
            }

            // One counter for both kinds: an id of one kind is then never valid for the other.
            var id = ++user.LastCallbackId;
            callbacks(user).Add(id);
            return id;
        });
    }

    // (int userContext, int callback)
    [SysAbiExport(
        Nid = "hOnIlcGrO6g",
        ExportName = "sceNpWebApi2PushEventUnregisterCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventUnregisterCallback(CpuContext ctx) =>
        WithUserContext(ctx, (_, user) =>
            user.PushEventCallbacks.Remove(unchecked((int)ctx[CpuRegister.Rsi]))
                ? 0
                : ErrorPushEventCallbackNotFound);

    // (int userContext, int callback)
    [SysAbiExport(
        Nid = "PmyrbbJSFz0",
        ExportName = "sceNpWebApi2PushEventUnregisterPushContextCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventUnregisterPushContextCallback(CpuContext ctx) =>
        WithUserContext(ctx, (_, user) =>
            user.PushContextCallbacks.Remove(unchecked((int)ctx[CpuRegister.Rsi]))
                ? 0
                : ErrorPushEventCallbackNotFound);

    // (int userContext, PushContextId* id): the library makes the id, so this needs no server.
    [SysAbiExport(
        Nid = "NNVf18SlbT8",
        ExportName = "sceNpWebApi2PushEventCreatePushContext",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventCreatePushContext(CpuContext ctx)
    {
        var idAddress = ctx[CpuRegister.Rsi];
        if (idAddress == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        return WithUserContext(ctx, (_, user) =>
        {
            var id = Guid.NewGuid().ToString("D");
            Span<byte> text = stackalloc byte[PushContextIdLength + 1];
            text.Clear();
            Encoding.ASCII.GetBytes(id, text);
            if (!ctx.Memory.TryWrite(idAddress, text))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            user.PushContexts.Add(id);
            return 0;
        });
    }

    // (int userContext, PushContextId* id)
    [SysAbiExport(
        Nid = "AAj9X+4aGYA",
        ExportName = "sceNpWebApi2PushEventStartPushContextCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventStartPushContextCallback(CpuContext ctx) =>
        WithPushContext(ctx, static (contexts, id) => contexts.Contains(id));

    // (int userContext, PushContextId* id)
    [SysAbiExport(
        Nid = "QafxeZM3WK4",
        ExportName = "sceNpWebApi2PushEventDeletePushContext",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2PushEventDeletePushContext(CpuContext ctx) =>
        WithPushContext(ctx, static (contexts, id) => contexts.Remove(id));

    private static int WithPushContext(CpuContext ctx, Func<HashSet<string>, string, bool> action)
    {
        var idAddress = ctx[CpuRegister.Rsi];
        if (idAddress == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        Span<byte> text = stackalloc byte[PushContextIdLength];
        if (!ctx.Memory.TryRead(idAddress, text))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        var id = Encoding.ASCII.GetString(text);
        return WithUserContext(ctx, (_, user) => action(user.PushContexts, id) ? 0 : ErrorPushContextNotFound);
    }

    // These run an action on the context in rdi under the gate and return its result, or the lookup error.
    private static int WithLibraryContext(CpuContext ctx, Func<LibraryContext, int> action)
    {
        lock (_gate)
        {
            return ctx.SetReturn(
                _libraryContexts.TryGetValue(unchecked((int)ctx[CpuRegister.Rdi]), out var library)
                    ? action(library)
                    : ErrorLibraryContextNotFound);
        }
    }

    private static int WithUserContext(CpuContext ctx, Func<LibraryContext, UserContext, int> action)
    {
        lock (_gate)
        {
            var error = FindUserContext(unchecked((int)ctx[CpuRegister.Rdi]), out var library, out var user);
            return ctx.SetReturn(error != 0 ? error : action(library, user));
        }
    }
}
