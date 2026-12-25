// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Cpu.DirectExecution.MacOS.X64;

/// <summary>Reads the registers of another thread of this process while it runs, from a signal that thread takes.</summary>
/// <remarks>
/// <para>
/// The other way, <c>thread_suspend</c> and <c>thread_get_state</c>, can stop the process for good under Rosetta 2: it
/// rebuilds the x86 registers of a thread parked anywhere in its runtime (RosettaSafeFlush describes how that ends). A
/// signal is delivered between two x86 instructions, with a machine context Rosetta fills in itself, the one every guest
/// fault already relies on.
/// </para>
/// <para>
/// The handler is native code that copies the machine context and returns, on the alternate stack where the thread has
/// one, so neither managed code nor the guest's stack is involved. One capture runs at a time. The request is one word
/// with its state and the thread it is meant for: a signal that arrives after its request was given up finds another
/// thread's name or none, and does nothing.
/// </para>
/// </remarks>
internal static unsafe class MacOSThreadCapture
{
    // Neither the .NET runtime (SIGUSR1 stops managed threads) nor the fault bridge uses it.
    private const int Signal = 31;
    private const int SaOnStack = 0x0001;
    private const int SaRestart = 0x0002;
    private const int UcontextSizeOffset = 40;
    private const int UcontextMachineOffset = 48;

    // pthread keeps the thread's own port in its third reserved slot (__TSD_MACH_THREAD_SELF).
    private const uint ThreadPortSlot = 3 * sizeof(ulong);

    private const int StateOffset = 0;
    private const int ThreadShift = 32;
    private const int SizeOffset = 8;
    private const int MachineOffset = 64;
    private const int PageBytes = 4096;
    private const int MaximumMachineBytes = PageBytes - MachineOffset;

    private const int Idle = 0;
    private const int Requested = 1;
    private const int Copying = 2;
    private const int Copied = 3;

    private const int AnswerMilliseconds = 100;
    private const int SpinsBeforeSleep = 200;

    private static readonly object _gate = new();
    private static byte* _request;
    private static delegate* unmanaged<uint, int, int> _signalThread;
    private static bool _installed;
    private static bool _refused;

    /// <summary>Captures the thread behind a port into a Win64 CONTEXT record; false when it did not answer in time.</summary>
    public static bool TryCapture(uint port, byte* win64Context)
    {
        lock (_gate)
        {
            // Copied: a thread answered after its request was given up.
            if (!TryInstall() || port == 0 || port == mach_thread_self_port() ||
                Volatile.Read(ref *(int*)(_request + StateOffset)) is not (Idle or Copied))
            {
                return false;
            }

            var request = RequestFor(port);
            Volatile.Write(ref *(ulong*)_request, request);
            if (_signalThread(port, Signal) != 0 || !WaitForCopy())
            {
                // A thread that has begun to copy ends; the request stays taken until it has.
                var state = Interlocked.CompareExchange(ref *(ulong*)_request, Idle, request);
                if (state == request || !WaitForCopy())
                {
                    return false;
                }
            }

            var complete = TryTranslate(win64Context);
            Volatile.Write(ref *(int*)(_request + StateOffset), Idle);
            return complete;
        }
    }

    private static ulong RequestFor(uint port) => (ulong)port << ThreadShift | Requested;

    private static bool WaitForCopy()
    {
        var started = Stopwatch.GetTimestamp();
        for (var turn = 0; Volatile.Read(ref *(int*)(_request + StateOffset)) != Copied; turn++)
        {
            if (Stopwatch.GetElapsedTime(started).TotalMilliseconds > AnswerMilliseconds)
            {
                return false;
            }

            if (turn < SpinsBeforeSleep) Thread.SpinWait(20);
            else Thread.Sleep(1);
        }

        return true;
    }

    private static bool TryTranslate(byte* context)
    {
        var size = *(ulong*)(_request + SizeOffset);
        var machine = _request + MachineOffset;
        var frame = stackalloc ulong[8];
        *(ulong*)((byte*)frame + UcontextSizeOffset) = size;
        *(byte**)((byte*)frame + UcontextMachineOffset) = machine;
        var fxsave = PosixSignalLayout.GetFxsaveImageAddress((nint)frame, machine);
        var vectors = PosixSignalLayout.GetVectorRegisterAddress((nint)frame, machine);
        if (fxsave == null || vectors == null)
        {
            return false;
        }

        var offsets = PosixSignalLayout.RegisterOffsets;
        for (var index = 0; index < offsets.Length; index++)
        {
            DirectExecutionFaultFrame.WriteRegister(
                context, DirectExecutionFaultFrame.RaxOffset + index * sizeof(ulong), *(ulong*)(machine + offsets[index]));
        }

        *(uint*)(context + DirectExecutionFaultFrame.EflagsOffset) = (uint)*(ulong*)(machine + PosixSignalLayout.RflagsOffset);
        *(uint*)(context + DirectExecutionFaultFrame.MxcsrOffset) = *(uint*)(fxsave + DirectExecutionFaultFrame.FxsaveMxcsrOffset);
        new ReadOnlySpan<byte>(fxsave, DirectExecutionFaultFrame.FxsaveSize)
            .CopyTo(new Span<byte>(context + DirectExecutionFaultFrame.FltSaveOffset, DirectExecutionFaultFrame.FxsaveSize));
        new ReadOnlySpan<byte>(vectors, PosixFaultBridge.XmmBlockSize)
            .CopyTo(new Span<byte>(context + DirectExecutionFaultFrame.Xmm0Offset, PosixFaultBridge.XmmBlockSize));
        return true;
    }

    private static bool TryInstall()
    {
        if (_installed || _refused)
        {
            return _installed;
        }

        _refused = true;
        if (!NativeLibrary.TryGetExport(NativeLibrary.Load("/usr/lib/libSystem.B.dylib"), "__pthread_kill", out var signalThread))
        {
            return Refuse("libSystem has no __pthread_kill");
        }

        _signalThread = (delegate* unmanaged<uint, int, int>)signalThread;
        _request = (byte*)NativeMemory.AlignedAlloc(PageBytes, PageBytes);
        new Span<byte>(_request, PageBytes).Clear();

        var handler = (byte*)HostMemory.Alloc(null, PageBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
        if (handler == null)
        {
            return Refuse("no memory for the handler");
        }

        var code = BuildHandler();
        code.CopyTo(new Span<byte>(handler, PageBytes));
        if (!HostMemory.Protect(handler, PageBytes, HostMemory.PAGE_EXECUTE_READ, out _))
        {
            return Refuse("the handler's page cannot be made executable");
        }

        // Under Rosetta a signal cannot enter code that was never translated, so it runs once on a made-up context.
        WarmUp((delegate* unmanaged<int, nint, nint, void>)handler);

        var action = stackalloc byte[PosixSignalLayout.SigactionSize];
        var previous = stackalloc byte[PosixSignalLayout.SigactionSize];
        new Span<byte>(action, PosixSignalLayout.SigactionSize).Clear();
        *(nint*)action = (nint)handler;
        *(int*)(action + PosixSignalLayout.SigactionFlagsOffset) = PosixSignalLayout.SaSigInfo | SaOnStack | SaRestart;
        if (PosixSignalLayout.Sigaction(Signal, action, previous) != 0)
        {
            return Refuse($"sigaction failed with errno {Marshal.GetLastPInvokeError()}");
        }

        if (*(nint*)previous is not (0 or 1))
        {
            _ = PosixSignalLayout.Sigaction(Signal, previous, null);
            return Refuse("another library handles SIGUSR2");
        }

        _refused = false;
        return _installed = true;
    }

    private static bool Refuse(string reason)
    {
        Console.Error.WriteLine($"[LOADER][WARN] The registers of a running thread cannot be read: {reason}.");
        return false;
    }

    private static void WarmUp(delegate* unmanaged<int, nint, nint, void> handler)
    {
        var machine = stackalloc byte[256];
        var user = stackalloc ulong[8];
        *(ulong*)((byte*)user + UcontextSizeOffset) = 256;
        *(byte**)((byte*)user + UcontextMachineOffset) = machine;
        *(ulong*)_request = RequestFor(mach_thread_self_port());
        handler(Signal, 0, (nint)user);
        *(ulong*)_request = Idle;
    }

    // void handler(edi = signal, rsi = siginfo, rdx = ucontext), which may use every register: the return from the signal
    // puts them all back.
    private static byte[] BuildHandler()
    {
        var a = new Assembler(64);
        var done = a.CreateLabel();
        a.mov(r8, (ulong)_request);
        a.db(0x65, 0x8B, 0x04, 0x25);           // mov eax, gs:[ThreadPortSlot]
        a.dd(ThreadPortSlot);
        a.shl(rax, ThreadShift);
        a.lea(rcx, __[rax + Copying]);
        a.or(rax, Requested);
        a.@lock.cmpxchg(__qword_ptr[r8], rcx);
        a.jne(done);
        a.mov(rsi, __qword_ptr[rdx + UcontextMachineOffset]);
        a.mov(rcx, __qword_ptr[rdx + UcontextSizeOffset]);
        a.mov(eax, MaximumMachineBytes);
        a.cmp(rcx, rax);
        a.cmova(rcx, rax);
        a.mov(__qword_ptr[r8 + SizeOffset], rcx);
        a.lea(rdi, __[r8 + MachineOffset]);
        a.cld();
        a.rep.movsb();
        a.mov(__dword_ptr[r8 + StateOffset], Copied);
        a.Label(ref done);
        a.ret();
        using var stream = new MemoryStream();
        a.Assemble(new StreamCodeWriter(stream), 0);
        return stream.ToArray();
    }

    [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "pthread_mach_thread_np")]
    private static extern uint pthread_mach_thread_np(nint thread);

    [DllImport("/usr/lib/libSystem.B.dylib", EntryPoint = "pthread_self")]
    private static extern nint pthread_self();

    // Without a right of its own, unlike mach_thread_self.
    private static uint mach_thread_self_port() => pthread_mach_thread_np(pthread_self());
}
