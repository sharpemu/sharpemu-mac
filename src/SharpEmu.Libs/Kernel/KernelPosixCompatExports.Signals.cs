// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelPosixCompatExports
{
    private const int Efault = 14;
    private const int Einval = 22;
    private const int MaxSignal = 128;
    private const int SignalSetSize = 16;

    private static int ReturnPosix(CpuContext ctx, long value)
    {
        ctx[CpuRegister.Rax] = unchecked((ulong)value);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int OrbisToErrno(int result) => result & 0xFFFF;

    [SysAbiExport(Nid = "+F7C-hdk7+E", ExportName = "sigemptyset", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int Sigemptyset(CpuContext ctx)
    {
        return GuestWrite(ctx, ctx[CpuRegister.Rdi], new byte[SignalSetSize]) ? ReturnPosix(ctx, 0) : PosixFailure(ctx, Efault);
    }

    [SysAbiExport(Nid = "Nd-u09VFSCA", ExportName = "sigdelset", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int Sigdelset(CpuContext ctx)
    {
        var set = ctx[CpuRegister.Rdi];
        var signal = unchecked((int)ctx[CpuRegister.Rsi]);
        if (signal is < 1 or > MaxSignal) return PosixFailure(ctx, Einval);
        var word = set + (ulong)((signal - 1) / 32 * 4);
        if (!GuestReadU32(ctx, word, out var bits)) return PosixFailure(ctx, Efault);
        bits &= ~(1u << ((signal - 1) % 32));
        return GuestWriteU32(ctx, word, bits) ? ReturnPosix(ctx, 0) : PosixFailure(ctx, Efault);
    }

    /// <summary>The guest handler and sa_flags recorded by sigaction for <paramref name="signal"/>.</summary>
    public static bool TryGetSignalAction(int signal, out ulong handler, out int flags) =>
        KernelSystemInfoExports.TryGetSignalAction(signal, out handler, out flags);

    /// <summary>Restores SIG_DFL for <paramref name="signal"/> (SA_RESETHAND delivery).</summary>
    public static void ResetSignalAction(int signal) => KernelSystemInfoExports.ResetSignalAction(signal);

    [SysAbiExport(Nid = "2G6i6hMIUUY", ExportName = "getdents", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int Getdents(CpuContext ctx)
    {
        var result = KernelMemoryCompatExports.KernelGetdents(ctx);
        return result == (int)OrbisGen2Result.ORBIS_GEN2_OK ? result : PosixFailure(ctx, OrbisToErrno(result));
    }

    [SysAbiExport(Nid = "Jb2uGFMr688", ExportName = "pthread_getaffinity_np", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int PthreadGetaffinityNp(CpuContext ctx)
    {
        var size = ctx[CpuRegister.Rsi];
        var set = ctx[CpuRegister.Rdx];
        if (set == 0 || size < sizeof(ulong)) return ReturnPosix(ctx, Einval);
        if (size > sizeof(ulong) && !GuestWrite(ctx, set + sizeof(ulong), new byte[(int)Math.Min(size - sizeof(ulong), 1024UL)]))
        {
            return ReturnPosix(ctx, Efault);
        }

        ctx[CpuRegister.Rsi] = set;
        var result = KernelPthreadExtendedCompatExports.PthreadGetaffinity(ctx);
        return ReturnPosix(ctx, result == (int)OrbisGen2Result.ORBIS_GEN2_OK ? 0 : OrbisToErrno(result));
    }
}
