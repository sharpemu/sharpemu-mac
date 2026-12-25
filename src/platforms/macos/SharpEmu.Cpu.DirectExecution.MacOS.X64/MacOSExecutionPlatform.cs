// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Cpu.DirectExecution.MacOS.X64;

/// <summary>
/// The macOS x86-64 direct-execution integration: the OS side of the shared
/// direct-execution engine on Darwin.
/// </summary>
/// <remarks>
/// Registered from the application's composition root
/// (<c>src/SharpEmu.CLI/CpuComposition.cs</c>); shared code reaches it only
/// through <see cref="DirectExecutionPlatform.Current"/>. Guest x86-64 code
/// executes natively, so a macOS process runs this under Rosetta 2 on Apple
/// silicon.
/// </remarks>
public sealed unsafe class MacOSExecutionPlatform : IDirectExecutionPlatform
{
    /// <summary>Creates the platform. Cheap: native stub pages are emitted on first use.</summary>
    public static IDirectExecutionPlatform Create() => new MacOSExecutionPlatform();

    public string Name => "macos-x64";

    /// <remarks>
    /// Darwin has no swappable thread stack bounds (gs addresses the pthread
    /// TSD, where the Windows TEB keeps its stack limits), delivers faults as
    /// signals rather than as a Win64 exception record, and the emitted native
    /// guest worker loop is not implemented here. Another thread's registers come
    /// from a signal it takes (<see cref="MacOSThreadCapture"/>).
    /// </remarks>
    // Guest signals: PosixFaultBridge copies the FXSAVE image and the upper YMM halves of the Darwin
    // mcontext (Rosetta 2 honours edits on sigreturn) and TryGetCurrentThreadHostStack tells the stacks apart.
    public DirectExecutionCapabilities Capabilities =>
        DirectExecutionCapabilities.EmittedTlsFastPath |
        DirectExecutionCapabilities.ThreadContextCapture |
        DirectExecutionCapabilities.GuestSignalDelivery;

    /// <remarks>
    /// The 0x7FFx window Windows leaves free is occupied on macOS by the dyld
    /// shared cache and the Rosetta 2 runtime, so guest thread TLS goes below
    /// it. Stacks are where the console's addresses end, not the host's.
    /// </remarks>
    public ulong GuestThreadStackBaseAddress => GuestMemoryLayout.GuestThreadStackSlot;

    public ulong GuestThreadTlsBaseAddress => 0x6FFE_0000_0000UL;

    public uint AllocateTlsSlot() => MacOSExecutionStubs.TlsAlloc();

    public bool FreeTlsSlot(uint slot) => MacOSExecutionStubs.TlsFree(slot);

    public bool SetTlsValue(uint slot, nint value) => MacOSExecutionStubs.TlsSetValue(slot, value);

    public nint GetTlsValue(uint slot) => MacOSExecutionStubs.TlsGetValue(slot);

    public nint GetRuntimeRoutine(HostRuntimeFunction routine) => routine switch
    {
        HostRuntimeFunction.TlsGetValue => MacOSExecutionStubs.TlsGetValueStubAddress,
        HostRuntimeFunction.QueryPerformanceCounter => MacOSExecutionStubs.QueryPerformanceCounterStubAddress,
        HostRuntimeFunction.SwitchToThread => MacOSExecutionStubs.SwitchToThreadStubAddress,
        HostRuntimeFunction.Sleep => MacOSExecutionStubs.SleepStubAddress,
        HostRuntimeFunction.GetCurrentThreadId => MacOSExecutionStubs.CurrentThreadIdStubAddress,
        HostRuntimeFunction.SleepHundredNanoseconds => MacOSExecutionStubs.ShortSleepStubAddress,
        // The emitted native guest worker loop is Windows-only here (see
        // Capabilities), so its event and exit routines have no stub.
        HostRuntimeFunction.WaitForSingleObject => 0,
        HostRuntimeFunction.SetEvent => 0,
        HostRuntimeFunction.ExitThread => 0,
        _ => 0,
    };

    /// <remarks>
    /// <c>mach_absolute_time</c> counts nanoseconds only when the timebase is 1:1 (Intel, and Apple
    /// silicon under Rosetta 2, which reports it that way); any other timebase reports no entry
    /// points so the managed clocks keep their own conversion.
    /// </remarks>
    public bool TryGetHostClockEntryPoints(out nint counter, out nint clockGettime)
    {
        counter = 0;
        clockGettime = 0;
        try
        {
            var libSystem = System.Runtime.InteropServices.NativeLibrary.Load("/usr/lib/libSystem.B.dylib");
            var timebaseInfo = System.Runtime.InteropServices.NativeLibrary.GetExport(libSystem, "mach_timebase_info");
            var timebase = stackalloc uint[2];
            if (((delegate* unmanaged<uint*, int>)timebaseInfo)(timebase) != 0 || timebase[0] != timebase[1] || timebase[0] == 0)
            {
                return false;
            }

            counter = System.Runtime.InteropServices.NativeLibrary.GetExport(libSystem, "mach_absolute_time");
            clockGettime = System.Runtime.InteropServices.NativeLibrary.GetExport(libSystem, "clock_gettime");
            return true;
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
        {
            counter = 0;
            clockGettime = 0;
            return false;
        }
    }

    /// <remarks>
    /// Managed code is compiled for the SysV ABI on POSIX .NET while the
    /// emitted call sites use Win64, so every managed callback the emitted code
    /// calls goes through a thunk.
    /// </remarks>
    public nint ResolveWin64CallbackAddress(nint managedCallback) =>
        MacOSExecutionStubs.CreateWin64ToSysVThunk(managedCallback);

    public uint CurrentThreadId => MacOSExecutionStubs.GetCurrentThreadId();

    /// <remarks>Darwin has no thread pseudo-handle equivalent.</remarks>
    public nint CurrentThreadHandle => 0;

    /// <remarks>
    /// Darwin exposes no thread affinity control (only scheduling affinity
    /// hints, which are advisory). Reports success so callers do not treat the
    /// absence as a failure, matching the behaviour before W10.
    /// </remarks>
    public nuint TrySetThreadAffinity(nint threadHandle, nuint affinityMask) => 1;

    /// <remarks>The handle is a send right to the thread's Mach port, which outlives the thread as a dead name.</remarks>
    public nint OpenThreadForContext(uint threadId) => MacOSThreadPorts.Open(threadId);
    public bool TryReadThreadCpuTime(nint threadHandle, out long nanoseconds) =>
        MacOSThreadPorts.TryReadCpuTime((uint)threadHandle, out nanoseconds);
    public bool TryCaptureThreadContext(nint threadHandle, void* win64Context) =>
        MacOSThreadCapture.TryCapture((uint)threadHandle, (byte*)win64Context);

    /// <remarks>
    /// Rosetta 2 runs AVX and AVX2, but its CPUID says so only when the process asks for it. A guest is built for AVX,
    /// so a Mac whose Rosetta lacks it runs none.
    /// </remarks>
    public bool ExecutesAvx => true;
    public bool TryReadThreadRegisters(uint threadId, Span<ulong> registers) =>
        MacOSThreadRegisters.TryRead(threadId, registers);
    public uint GetThreadId(nint threadHandle) => MacOSThreadPorts.ReadThreadId((uint)threadHandle);
    public bool CloseThreadHandle(nint threadHandle) => MacOSThreadPorts.Close((uint)threadHandle);
    public nint CreateNativeWorker(nuint stackReservation, nint entry, out uint threadId)
    {
        threadId = 0;
        return 0;
    }
    public uint WaitNativeWorker(nint threadHandle, uint timeoutMilliseconds) => uint.MaxValue;
    public bool TerminateNativeWorker(nint threadHandle, uint exitCode) => false;

    public nint CreateWorkerEvent() => MacOSExecutionStubs.CreateWorkerEvent();

    public bool SignalWorkerEvent(nint handle) => MacOSExecutionStubs.SignalWorkerEvent(handle);

    public bool WaitWorkerEvent(nint handle, int timeoutMilliseconds) =>
        MacOSExecutionStubs.WaitWorkerEvent(handle, timeoutMilliseconds);

    public void DestroyWorkerEvent(nint handle) => MacOSExecutionStubs.DestroyWorkerEvent(handle);

    public void InstallFaultHandling(in DirectExecutionFaultHandlers handlers)
    {
        PosixFaultBridge.WarmUpPlatformEntries(this);
        PosixFaultBridge.Install(handlers, MacOSGuestFaultRouting.EmitReturnToRuntime);
    }

    public void RemoveFaultHandling() => PosixFaultBridge.Remove();

    public void RouteGuestFaultsOnCurrentThread() => MacOSGuestFaultRouting.RouteGuestFaultsToSignals();

    public bool TryReadHostMemory(ulong address, byte* destination, int byteCount) =>
        MacOSHostMemoryProbe.TryRead(GuestAddressWindow.ToHost(address), destination, byteCount);

    /// <remarks>
    /// Mach reads ignore page protection, so execute-only guest code needs no
    /// separate path here.
    /// </remarks>
    public bool TryReadExecutableHostMemory(ulong address, byte* destination, int byteCount) =>
        MacOSHostMemoryProbe.TryRead(address, destination, byteCount);

    public bool TryResolveHostImageSymbol(ulong address, out HostImageSymbol symbol) =>
        MacOSHostSymbolizer.TryResolve(address, out symbol);

    public double HostLoadAverage => MacOSExecutionStubs.ReadLoadAverage();

    // ---------------------------------------------------------------------
    // Thread stack bounds
    // ---------------------------------------------------------------------

    /// <remarks>
    /// No equivalent of the Windows memory-information query that reports a
    /// thread stack's whole reservation; the engine's neutral host region
    /// lookup answers instead.
    /// </remarks>
    public bool TryGetCommittedStackRegion(ulong stackPointer, out ulong bottom, out ulong top)
    {
        bottom = 0;
        top = 0;
        return false;
    }

    /// <remarks>
    /// pthread_get_stackaddr_np reports the stack's top (highest address) and
    /// pthread_get_stacksize_np its size, for the main thread as well as for
    /// threads the runtime or the engine created. Both only read the pthread
    /// structure, so they are safe inside the fault handler once bound.
    /// </remarks>
    public bool TryGetCurrentThreadHostStack(out ulong bottom, out ulong top) =>
        MacOSExecutionStubs.TryGetCurrentThreadStack(out bottom, out top);

    /// <remarks>
    /// Emits nothing. There is no thread block whose stack bounds emitted code
    /// may swap: gs addresses the pthread TSD, not a TEB, and writing stack
    /// bounds into it corrupts unrelated thread-specific slots. The fault
    /// bridge moves the handler onto the host stack instead.
    /// </remarks>
    public void EmitHostStackBounds(byte* code, ref int offset, bool save)
    {
    }

    /// <inheritdoc cref="EmitHostStackBounds"/>
    public void EmitFiberStackBounds(byte* code, ref int offset)
    {
    }

    /// <inheritdoc cref="EmitHostStackBounds"/>
    public void EmitGuestStackBounds(byte* code, ref int offset, ulong stackBottom, ulong stackTop)
    {
    }

    /// <inheritdoc cref="EmitHostStackBounds"/>
    public void EmitSavedStackBounds(byte* code, ref int offset, bool restore)
    {
    }

}
