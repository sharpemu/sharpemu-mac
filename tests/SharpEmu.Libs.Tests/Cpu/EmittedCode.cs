// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>x86-64 code that a backend or a test emitted, called with integers as a C function would be.</summary>
internal static unsafe class EmittedCode
{
    private const int StackBytes = 1 << 20;

    /// <summary>Calls it directly in an x64 process, and through the backend's translator in a native arm64 one.</summary>
    public static ulong Call(DirectExecutionBackend backend, nint code, CpuContext context, ulong first, ulong second = 0,
        ulong third = 0, ulong fourth = 0, ulong fifth = 0)
    {
        if (backend.Translation is not { } translation)
        {
            return ((delegate* unmanaged<ulong, ulong, ulong, ulong, ulong, ulong>)code)(first, second, third, fourth, fifth);
        }

        context[CpuRegister.Rdi] = first;
        context[CpuRegister.Rsi] = second;
        context[CpuRegister.Rdx] = third;
        context[CpuRegister.Rcx] = fourth;
        context[CpuRegister.R8] = fifth;
        var stack = (byte*)NativeMemory.AlignedAlloc(StackBytes, 16);
        try
        {
            var stackPointer = (ulong*)(stack + StackBytes) - 1;
            *stackPointer = translation.ReturnAddress;
            return backend.RunTranslated(translation, context, (ulong)code, (ulong)stackPointer);
        }
        finally
        {
            NativeMemory.AlignedFree(stack);
        }
    }
}

/// <summary>Calls x86-64 code on any thread and without a guest around it.</summary>
internal sealed unsafe class EmittedCodeCaller : IDisposable
{
    private readonly DirectExecutionBackend? _translator = GuestExecution.IsTranslated ? new(new ModuleManager()) : null;

    public ulong Call(nint code) => _translator is null ? ((delegate* unmanaged<ulong>)code)() : Call(code, 0);

    public ulong Call(nint code, ulong first, ulong second = 0, ulong third = 0, ulong fourth = 0, ulong fifth = 0) => _translator is null
        ? ((delegate* unmanaged<ulong, ulong, ulong, ulong, ulong, ulong>)code)(first, second, third, fourth, fifth)
        : EmittedCode.Call(_translator, code, new CpuContext(new FakeCpuMemory(0x1_0000_0000, 0x1000), Generation.Gen5),
            first, second, third, fourth, fifth);

    public void Dispose() => _translator?.Dispose();
}
