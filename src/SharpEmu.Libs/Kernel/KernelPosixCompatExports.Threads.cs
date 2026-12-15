// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelPosixCompatExports
{
    [ThreadStatic]
    private static Stack<(ulong Routine, ulong Argument)>? _cleanupHandlers;

    [SysAbiExport(Nid = "1xvtUVx1-Sg", ExportName = "__pthread_cleanup_push_imp", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int PthreadCleanupPush(CpuContext ctx)
    {
        (_cleanupHandlers ??= new()).Push((ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi]));
        return ReturnPosix(ctx, 0);
    }

    [SysAbiExport(Nid = "iWsFlYMf3Kw", ExportName = "__pthread_cleanup_pop_imp", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int PthreadCleanupPop(CpuContext ctx)
    {
        var execute = unchecked((int)ctx[CpuRegister.Rdi]) != 0;
        if (_cleanupHandlers is { Count: > 0 } handlers)
        {
            var (routine, argument) = handlers.Pop();
            if (execute)
            {
                CallCleanupHandler(ctx, routine, argument);
            }
        }

        return ReturnPosix(ctx, 0);
    }

    internal static void RunCleanupHandlers(CpuContext ctx)
    {
        while (_cleanupHandlers is { Count: > 0 } handlers)
        {
            var (routine, argument) = handlers.Pop();
            CallCleanupHandler(ctx, routine, argument);
        }
    }

    private static void CallCleanupHandler(CpuContext ctx, ulong routine, ulong argument)
    {
        if (routine == 0 || GuestThreadExecution.Scheduler is not { } scheduler)
        {
            return;
        }

        if (!scheduler.TryCallGuestFunction(ctx, routine, argument, 0, 0, 0, "pthread_cleanup_handler", out var error))
        {
            Console.Error.WriteLine($"[LOADER][WARN] pthread cleanup handler 0x{routine:X16} could not run: {error}");
        }
    }
}
