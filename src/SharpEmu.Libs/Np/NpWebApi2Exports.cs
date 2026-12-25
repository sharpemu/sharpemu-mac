// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Network;

namespace SharpEmu.Libs.Np;

/// <summary>
/// libSceNpWebApi2 on a console that is not signed in to PSN. Library contexts, user contexts, requests, push
/// handles, filters, callbacks and push contexts are created, looked up and deleted as on the console, because none
/// of that needs the network. Sending a request fails with NOT_SIGNED_IN, which matches the NP state
/// NpManagerExports reports, and no push event ever arrives, so no callback is called.
/// </summary>
/// <remarks>
/// A user context id holds its library context id in bits 16-30, and a request id holds its user context id in the
/// upper 32 bits, so every call finds its parents from the id alone. The error codes and the order of the checks
/// follow the public descriptions of the library; they were not measured on a console.
/// </remarks>
public static partial class NpWebApi2Exports
{
    private const int ErrorInvalidArgument = unchecked((int)0x80553402);
    private const int ErrorInvalidLibraryContextId = unchecked((int)0x80553403);
    private const int ErrorLibraryContextNotFound = unchecked((int)0x80553404);
    private const int ErrorUserContextNotFound = unchecked((int)0x80553405);
    private const int ErrorRequestNotFound = unchecked((int)0x80553406);
    private const int ErrorNotSignedIn = unchecked((int)0x80553407);
    private const int ErrorInvalidContentParameter = unchecked((int)0x80553408);
    private const int ErrorAborted = unchecked((int)0x80553409);
    private const int ErrorPushEventFilterNotFound = unchecked((int)0x8055340B);
    private const int ErrorPushEventCallbackNotFound = unchecked((int)0x8055340C);
    private const int ErrorHandleNotFound = unchecked((int)0x8055340D);
    private const int ErrorProhibitedFunctionCall = unchecked((int)0x80553414);
    private const int ErrorMultipartPartNotFound = unchecked((int)0x80553415);
    private const int ErrorParameterTooLong = unchecked((int)0x80553416);
    private const int ErrorLibraryContextMax = unchecked((int)0x80553418);
    private const int ErrorUserContextMax = unchecked((int)0x80553419);
    private const int ErrorAfterSend = unchecked((int)0x8055341A);
    private const int ErrorPushContextNotFound = unchecked((int)0x8055341C);

    private const int MaxLibraryContextId = 0x7FFF;
    private const int MaxUserContextIndex = 0xFFFF;
    private const int InvalidUserId = -1;

    private static readonly object _gate = new();
    private static readonly Dictionary<int, LibraryContext> _libraryContexts = [];
    private static int _lastLibraryContextId;

    private sealed class LibraryContext(int id, ulong poolSize)
    {
        public int Id { get; } = id;

        public ulong PoolSize { get; } = poolSize;

        public Dictionary<int, UserContext> UserContexts { get; } = [];

        public HashSet<int> PushEventHandles { get; } = [];

        public HashSet<int> PushEventFilters { get; } = [];

        public int LastUserContextIndex { get; set; }

        public int LastPushEventHandleId { get; set; }

        public int LastPushEventFilterId { get; set; }
    }

    private sealed class UserContext(int id)
    {
        public int Id { get; } = id;

        public Dictionary<long, WebRequest> Requests { get; } = [];

        public HashSet<int> PushEventCallbacks { get; } = [];

        public HashSet<int> PushContextCallbacks { get; } = [];

        public HashSet<string> PushContexts { get; } = new(StringComparer.Ordinal);

        public uint LastRequestIndex { get; set; }

        public int LastCallbackId { get; set; }
    }

    public static void ResetRuntimeState()
    {
        lock (_gate)
        {
            _libraryContexts.Clear();
            _lastLibraryContextId = 0;
        }
    }

    [SysAbiExport(
        Nid = "3Tt9zL3tkoc",
        ExportName = "sceNpWebApi2CheckTimeout",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2CheckTimeout()
    {
        // This void API ends requests that wait for the network for too long. A send fails at once here, so there
        // is never one. The return value serves the export bridge, not a guest status contract.
        return 0;
    }

    [SysAbiExport(
        Nid = "+o9816YQhqQ",
        ExportName = "sceNpWebApi2Initialize",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2Initialize(CpuContext ctx)
    {
        var httpContextId = unchecked((int)ctx[CpuRegister.Rdi]);
        var poolSize = ctx[CpuRegister.Rsi];
        if (httpContextId <= 0 || poolSize == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        int id;
        lock (_gate)
        {
            id = NextFreeId(_lastLibraryContextId, MaxLibraryContextId, _libraryContexts.ContainsKey);
            if (id == 0)
            {
                return ctx.SetReturn(ErrorLibraryContextMax);
            }

            _lastLibraryContextId = id;
            _libraryContexts[id] = new LibraryContext(id, poolSize);
        }

        Trace("init", id, poolSize);
        return ctx.SetReturn(id);
    }

    [SysAbiExport(
        Nid = "bEvXpcEk200",
        ExportName = "sceNpWebApi2Terminate",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2Terminate(CpuContext ctx)
    {
        var libraryContextId = unchecked((int)ctx[CpuRegister.Rdi]);
        bool removed;
        lock (_gate)
        {
            // Everything the context owns goes with it.
            removed = _libraryContexts.Remove(libraryContextId);
        }

        Trace("term", libraryContextId, removed ? 1UL : 0UL);
        return ctx.SetReturn(removed ? 0 : ErrorLibraryContextNotFound);
    }

    [SysAbiExport(
        Nid = "Xweb+naPZ8Y",
        ExportName = "sceNpWebApi2GetMemoryPoolStats",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2GetMemoryPoolStats(CpuContext ctx)
    {
        var statsAddress = ctx[CpuRegister.Rsi];
        ulong poolSize;
        lock (_gate)
        {
            if (!_libraryContexts.TryGetValue(unchecked((int)ctx[CpuRegister.Rdi]), out var library))
            {
                return ctx.SetReturn(ErrorLibraryContextNotFound);
            }

            poolSize = library.PoolSize;
        }

        // The library accepts a null output.
        return statsAddress == 0 || MemoryPoolStats.TryWrite(ctx, statsAddress, poolSize)
            ? ctx.SetReturn(0)
            : ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
    }

    [SysAbiExport(
        Nid = "sk54bi6FtYM",
        ExportName = "sceNpWebApi2CreateUserContext",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2CreateUserContext(CpuContext ctx)
    {
        var libraryContextId = unchecked((int)ctx[CpuRegister.Rdi]);
        var userId = unchecked((int)ctx[CpuRegister.Rsi]);
        if (libraryContextId is <= 0 or > MaxLibraryContextId)
        {
            return ctx.SetReturn(ErrorInvalidLibraryContextId);
        }

        if (userId == InvalidUserId)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        int id;
        lock (_gate)
        {
            if (!_libraryContexts.TryGetValue(libraryContextId, out var library))
            {
                return ctx.SetReturn(ErrorLibraryContextNotFound);
            }

            // The console allows one context per user and answers 0x8055340A for a second one. This accepts a
            // second one: a title that gets the error where it got a context before could lose its online set-up,
            // and no game run has shown which titles ask twice.
            var index = NextFreeId(
                library.LastUserContextIndex,
                MaxUserContextIndex,
                candidate => library.UserContexts.ContainsKey(UserContextId(libraryContextId, candidate)));
            if (index == 0)
            {
                return ctx.SetReturn(ErrorUserContextMax);
            }

            library.LastUserContextIndex = index;
            id = UserContextId(libraryContextId, index);
            library.UserContexts[id] = new UserContext(id);
        }

        Trace("create-user-context", id, unchecked((uint)userId));
        return ctx.SetReturn(id);
    }

    [SysAbiExport(
        Nid = "9X9+cneTGUU",
        ExportName = "sceNpWebApi2DeleteUserContext",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2DeleteUserContext(CpuContext ctx)
    {
        var userContextId = unchecked((int)ctx[CpuRegister.Rdi]);
        int error;
        lock (_gate)
        {
            error = FindUserContext(userContextId, out var library, out _);
            if (error == 0)
            {
                library.UserContexts.Remove(userContextId);
            }
        }

        Trace("delete-user-context", userContextId, unchecked((uint)error));
        return ctx.SetReturn(error);
    }

    private static int UserContextId(int libraryContextId, int index) => (libraryContextId << 16) | index;

    // The next id after the last one handed out, so a stale id does not name a new object until the range wraps.
    // 0 when every id is taken.
    private static int NextFreeId(int last, int max, Func<int, bool> taken)
    {
        for (var tries = 0; tries < max; tries++)
        {
            last = last >= max ? 1 : last + 1;
            if (!taken(last))
            {
                return last;
            }
        }

        return 0;
    }

    // Both lookups are called with the gate held.
    private static int FindUserContext(int userContextId, out LibraryContext library, out UserContext user)
    {
        user = null!;
        if (!_libraryContexts.TryGetValue(userContextId >> 16, out library!))
        {
            return ErrorLibraryContextNotFound;
        }

        return library.UserContexts.TryGetValue(userContextId, out user!) ? 0 : ErrorUserContextNotFound;
    }

    private static int FindRequest(long requestId, out UserContext user, out WebRequest request)
    {
        request = null!;
        var error = FindUserContext(unchecked((int)(requestId >> 32)), out _, out user);
        if (error != 0)
        {
            return error;
        }

        return user.Requests.TryGetValue(requestId, out request!) ? 0 : ErrorRequestNotFound;
    }

    private static readonly bool _trace = string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_LOG_NP_WEB_API2"), "1", StringComparison.Ordinal);

    private static void Trace(string operation, long id, ulong arg0)
    {
        if (_trace)
        {
            Console.Error.WriteLine($"[LOADER][TRACE] npwebapi2.{operation} id=0x{id:X} arg0=0x{arg0:X16}");
        }
    }
}
