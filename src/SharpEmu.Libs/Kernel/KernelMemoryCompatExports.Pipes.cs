// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelMemoryCompatExports
{
    private const int StatusNonBlocking = 0x0004;
    private const int StatusWriteOnly = 0x0001;
    private const int StatusReadWrite = 0x0002;

    private static bool TryGetPipeEnd(int descriptor, out GuestPipeEndStream pipeEnd)
    {
        lock (_fdGate)
        {
            if (_openFiles.TryGetValue(descriptor, out var stream) && stream is GuestPipeEndStream end)
            {
                pipeEnd = end;
                return true;
            }
        }

        pipeEnd = null!;
        return false;
    }

    private static int ReadGuestPipe(CpuContext ctx, GuestPipeEndStream pipeEnd, ulong bufferAddress, int requested)
    {
        if (pipeEnd.ReadPipe is not { } pipe)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        var buffer = GC.AllocateUninitializedArray<byte>(requested);
        if (pipe.Read(buffer, pipeEnd.NonBlocking, out var read) == GuestPipeReadOutcome.WouldBlock)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_TRY_AGAIN;
        }

        if (read > 0 && !TryWriteCompat(ctx, bufferAddress, buffer.AsSpan(0, read)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = unchecked((ulong)read);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }
}
