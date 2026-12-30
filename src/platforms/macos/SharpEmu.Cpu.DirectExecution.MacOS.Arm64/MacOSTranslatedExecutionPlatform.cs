// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Cpu.Translation;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Cpu.DirectExecution.MacOS.Arm64;

/// <summary>
/// The macOS side of the execution engine in a native arm64 process.
/// </summary>
/// <remarks>
/// The CPU cannot run guest code, so nothing here emits any: the engine sees
/// <see cref="DirectExecutionCapabilities.TranslatedGuestCode"/> and hands guest code to SharpEmu.Cpu.Translation.
/// Faults of guest code reach the engine as a return value of the translated code. This class adds only the faults of
/// the emulator's own code on guest memory.
/// </remarks>
public sealed unsafe class MacOSTranslatedExecutionPlatform : IDirectExecutionPlatform
{
    private const uint StatusAccessViolation = 0xC000_0005;

    private static delegate* managed<void*, int> _rawRecovery;
    private static delegate* managed<void*, int> _recovery;

    public static IDirectExecutionPlatform Create() => new MacOSTranslatedExecutionPlatform();

    public string Name => "macos-arm64";

    public DirectExecutionCapabilities Capabilities =>
        DirectExecutionCapabilities.TranslatedGuestCode |
        DirectExecutionCapabilities.EmittedTlsFastPath |
        DirectExecutionCapabilities.ThreadContextCapture |
        DirectExecutionCapabilities.GuestSignalDelivery;

    /// <remarks>Where the x86-64 process has them, unless the host keeps those addresses.</remarks>
    public ulong GuestThreadStackBaseAddress => GuestMemoryLayout.GuestThreadStackSlot;

    public ulong GuestThreadTlsBaseAddress => 0x6FFE_0000_0000UL;

    public uint AllocateTlsSlot() => MacOSThreads.AllocateSlot();

    public bool FreeTlsSlot(uint slot) => MacOSThreads.FreeSlot(slot);

    public bool SetTlsValue(uint slot, nint value) => MacOSThreads.SetSlot(slot, value);

    public nint GetTlsValue(uint slot) => MacOSThreads.GetSlot(slot);

    /// <remarks>Only emitted x86-64 code calls these.</remarks>
    public nint GetRuntimeRoutine(HostRuntimeFunction routine) => 0;

    /// <inheritdoc cref="GetRuntimeRoutine"/>
    public nint ResolveWin64CallbackAddress(nint managedCallback) => managedCallback;

    public uint CurrentThreadId => MacOSThreads.CurrentId;

    public nint CurrentThreadHandle => 0;

    /// <remarks>macOS has no way to pin a thread. Success, so that callers do not take it for a failure.</remarks>
    public nuint TrySetThreadAffinity(nint threadHandle, nuint affinityMask) => 1;

    /// <remarks>
    /// A send right to the thread's Mach port, for its CPU time. The registers of the guest come from the thread itself, and
    /// the engine asks it (<see cref="DirectExecutionCapabilities.TranslatedGuestCode"/>).
    /// </remarks>
    public nint OpenThreadForContext(uint threadId) => MacOSThreadPorts.Open(threadId);

    public bool TryReadThreadCpuTime(nint threadHandle, out long nanoseconds) =>
        MacOSThreadPorts.TryReadCpuTime((uint)threadHandle, out nanoseconds);

    /// <remarks>The translator carries them out.</remarks>
    public bool ExecutesAvx => true;

    public uint GetThreadId(nint threadHandle) => MacOSThreadPorts.ReadThreadId((uint)threadHandle);

    public bool CloseThreadHandle(nint threadHandle) => MacOSThreadPorts.Close((uint)threadHandle);

    public nint CreateNativeWorker(nuint stackReservation, nint entry, out uint threadId)
    {
        threadId = 0;
        return 0;
    }

    public uint WaitNativeWorker(nint threadHandle, uint timeoutMilliseconds) => uint.MaxValue;

    public bool TerminateNativeWorker(nint threadHandle, uint exitCode) => false;

    /// <remarks>Only the emitted worker loop waits for these.</remarks>
    public nint CreateWorkerEvent() => 0;

    public bool SignalWorkerEvent(nint handle) => false;

    public bool WaitWorkerEvent(nint handle, int timeoutMilliseconds) => false;

    public void DestroyWorkerEvent(nint handle)
    {
    }

    public void InstallFaultHandling(in DirectExecutionFaultHandlers handlers)
    {
        _rawRecovery = handlers.RawRecovery;
        _recovery = handlers.Recovery;
        handlers.WarmUp();
        HostFaults.Install(&Recover);
    }

    /// <remarks>Stays: a guest thread can still be in the emulator's code when the session ends.</remarks>
    public void RemoveFaultHandling()
    {
    }

    /// <remarks>The translator does this each time the thread enters guest code.</remarks>
    public void RouteGuestFaultsOnCurrentThread()
    {
    }

    public bool TryReadHostMemory(ulong address, byte* destination, int byteCount) =>
        MacOSHostMemoryProbe.TryRead(GuestAddressWindow.ToHost(address), destination, byteCount);

    public bool TryReadExecutableHostMemory(ulong address, byte* destination, int byteCount) =>
        MacOSHostMemoryProbe.TryRead(address, destination, byteCount);

    public bool TryResolveHostImageSymbol(ulong address, out HostImageSymbol symbol) =>
        MacOSHostSymbolizer.TryResolve(address, out symbol);

    public double HostLoadAverage => MacOSThreads.LoadAverage;

    public bool TryGetCommittedStackRegion(ulong stackPointer, out ulong bottom, out ulong top)
    {
        bottom = top = 0;
        return false;
    }

    public bool TryGetCurrentThreadHostStack(out ulong bottom, out ulong top) => MacOSThreads.TryGetStack(out bottom, out top);

    public void EmitHostStackBounds(byte* code, ref int offset, bool save)
    {
    }

    public void EmitFiberStackBounds(byte* code, ref int offset)
    {
    }

    public void EmitGuestStackBounds(byte* code, ref int offset, ulong stackBottom, ulong stackTop)
    {
    }

    public void EmitSavedStackBounds(byte* code, ref int offset, bool restore)
    {
    }

    /// <summary>
    /// A fault of native host code, for example of a copy into a page that the GPU caches watch. It goes through the
    /// same recovery as a fault of guest code. Called in a signal handler on the faulting thread.
    /// </summary>
    [UnmanagedCallersOnly]
    private static int Recover(HostFaults.Fault* fault)
    {
        try
        {
            DirectExecutionFaultFrame.Record record = default;
            record.ExceptionCode = StatusAccessViolation;
            record.ExceptionAddress = (void*)fault->Pc;
            record.NumberParameters = 3;
            record.ExceptionInformation[0] = fault->IsWrite != 0 ? 1ul : 0;
            record.ExceptionInformation[1] = GuestAddressWindow.ToGuest(fault->Address);
            record.ExceptionInformation[2] = fault->Address;

            // The host's registers mean nothing to handlers that expect those of an x86-64 CPU. Where the thread
            // stands is enough for them to see that it is not in guest code.
            var registers = stackalloc byte[DirectExecutionFaultFrame.ContextSize];
            new Span<byte>(registers, DirectExecutionFaultFrame.ContextSize).Clear();
            DirectExecutionFaultFrame.WriteRegister(registers, DirectExecutionFaultFrame.RipOffset, fault->Pc);
            DirectExecutionFaultFrame.WriteRegister(registers, DirectExecutionFaultFrame.RspOffset, (ulong)&record);
            DirectExecutionFaultContext.VectorRegistersBridged = false;
            DirectExecutionFaultContext.FloatingPointStateBridged = false;
            DirectExecutionFaultContext.UpperYmmRegisters = 0;
            DirectExecutionFaultFrame.Pointers pointers;
            pointers.ExceptionRecord = &record;
            pointers.ContextRecord = registers;
            const int resolved = -1;
            return _rawRecovery(&pointers) == resolved || _recovery(&pointers) == resolved ? 1 : 0;
        }
        catch (Exception exception)
        {
            // Nothing can unwind through a signal.
            SharpEmu.Logging.ConsoleFileMirror.FailFast($"A memory fault of the emulator at 0x{fault->Address:X} could not be handled.", exception);
            return 0;
        }
    }
}
