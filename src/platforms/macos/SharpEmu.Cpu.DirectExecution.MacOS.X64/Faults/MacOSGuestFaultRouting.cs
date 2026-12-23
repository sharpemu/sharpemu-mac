// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.DirectExecution.MacOS.X64;

// On macOS the runtime receives EXC_BAD_ACCESS on each of its threads through a Mach exception
// port before the kernel raises SIGSEGV or SIGBUS. It calls any fault in the page holding RSP, or
// the page below it, a stack overflow and aborts, assuming RSP is on a stack it owns. Guest code
// runs on guest stacks, and those pages fault whenever GPU or image write tracking has protected
// them, so a thread running guest code must leave its access faults to the signal handler. The
// handler resolves guest faults and chains every other one to the runtime's own signal handler,
// the same path the runtime uses on Linux.
//
// Illegal instructions go the same way. For those the runtime builds a frame at RSP first and only
// then lets the signal through: the frame starts with RIP at RSP-8, in the red zone, where a guest
// leaf function keeps its locals, so each emulated instruction damaged them. The kernel's own
// signal frame starts below the red zone. Divide errors stay with the runtime: managed code raises
// them too, and only the Mach handler makes a DivideByZeroException of them.
//
// Moved verbatim out of SharpEmu.Core/Cpu/Native/DirectExecutionBackend.MachExceptions.cs by W10;
// the only change is that the macOS checks are gone, because this assembly only loads on macOS.
internal static unsafe class MacOSGuestFaultRouting
{
    // EXC_MASK_BAD_ACCESS and EXC_MASK_BAD_INSTRUCTION.
    private const uint GuestFaultExceptions = 1u << 1 | 1u << 2;
    private const int ExceptionDefault = 1;
    private const int ThreadStateNone = 13;

    [ThreadStatic]
    private static bool _guestFaultsUseSignals;

    private static int _machExceptionPortWarning;

    private static readonly uint MachTaskSelf =
        (uint)Marshal.ReadInt32(NativeLibrary.GetExport(NativeLibrary.Load("libSystem.dylib"), "mach_task_self_"));

    internal static void RouteGuestFaultsToSignals()
    {
        if (_guestFaultsUseSignals)
            return;
        _guestFaultsUseSignals = true;
        var thread = MachThreadSelf();
        var result = ThreadSetExceptionPorts(thread, GuestFaultExceptions, 0, ExceptionDefault, ThreadStateNone);
        _ = MachPortDeallocate(MachTaskSelf, thread);
        if (result != 0 && Interlocked.Exchange(ref _machExceptionPortWarning, 1) == 0)
            Console.Error.WriteLine($"[LOADER][WARN] Cannot hand guest faults to the signal handler: thread_set_exception_ports={result}.");
    }

    [DllImport("libSystem.dylib", EntryPoint = "mach_thread_self")]
    private static extern uint MachThreadSelf();

    [DllImport("libSystem.dylib", EntryPoint = "thread_set_exception_ports")]
    private static extern int ThreadSetExceptionPorts(uint thread, uint exceptionMask, uint newPort, int behavior, int newFlavor);

    [DllImport("libSystem.dylib", EntryPoint = "mach_port_deallocate")]
    private static extern int MachPortDeallocate(uint task, uint name);
}
