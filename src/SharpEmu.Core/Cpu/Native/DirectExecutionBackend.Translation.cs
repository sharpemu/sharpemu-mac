// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Core.Loader;
using SharpEmu.Cpu.Translation;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Core.Cpu.Native;

// Runs guest code through the arm64 translator where the platform says the CPU cannot run it itself. Only the lowest
// step differs from x64: what emitted entry stubs, import trampolines and the signal bridge do there is ordinary code
// here, because translated code returns to its caller for every import and every fault. The scheduler, the import
// gateway, guest callbacks and the fault recovery chain are the same.
public sealed unsafe partial class DirectExecutionBackend
{
    private const int GuestRsp = 4;

    // What an import trampoline pushes, lowest address first, by the number of the register in x86 code. Here the block
    // is in host memory. Behind it is what the guest's stack held: the return address and the stack arguments.
    private static ReadOnlySpan<byte> ImportPackRegisters => [7, 6, 2, 1, 8, 9, 3, 5, 12, 13, 14, 15];
    private const int ImportPackReturnIndex = 12;
    private const int ImportPackStackSlots = 7;

    // What it stores below them.
    private const int ImportPackRaxOffset = -0xB0;
    private const int ImportPackR10Offset = -0xA8;
    private const int ImportPackR11Offset = -0xA0;
    private const int ImportPackMxcsrOffset = -0x98;
    private const int ImportPackFpuControlOffset = -0x94;
    private const int ImportPackXmmOffset = -0x80;
    private const int ImportPackXmmBytes = 8 * 16;
    private const int ImportPackXmmResultBytes = 2 * 16;

    // Only here: the guest's stack pointer, and how many stack arguments could be read.
    private const int ImportPackStackPointerOffset = -0xC0;
    private const int ImportPackArgumentsOffset = -0xB8;

    private const int ImportBlockBytes = -ImportPackStackPointerOffset + ((ImportPackReturnIndex + ImportPackStackSlots) * sizeof(ulong));

    // The registers of a context transfer frame behind its rip and rsp, in the frame's order.
    private static ReadOnlySpan<byte> TransferFrameRegisters => [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    private const int TransferFrameFirstRegister = 2;
    private const int TransferFrameMxcsr = 17;
    private const int TransferFrameFpuControl = 18;
    private const int TransferFrameRestoreFull = 19;
    private const uint MxcsrStatusBits = 0x3F;

    private const uint StatusBreakpoint = 0x8000_0003;
    private const uint StatusIntegerDivideByZero = 0xC000_0094;
    private const int FaultAccessWrite = 1;
    private const int FaultAccessExecute = 8;

    private readonly GuestTranslation? _translation;

    /// <summary>The session's translated code, or null where the CPU runs guest code itself.</summary>
    internal GuestTranslation? Translation => _translation;

    internal static bool TranslatesGuestCode =>
        (ExecutionPlatform.Capabilities & DirectExecutionCapabilities.TranslatedGuestCode) != 0;

    /// <summary>
    /// Whether x86-64 code that the emulator emits and the guest calls runs in this process: import stubs that need
    /// nothing of the host but memory are translated like any other code.
    /// </summary>
    internal static bool RunsEmittedGuestCode =>
        RuntimeInformation.ProcessArchitecture == Architecture.X64 || TranslatesGuestCode;

    /// <summary>
    /// One stretch of a guest thread or callback: from <paramref name="entryPoint"/> until the guest returns to its
    /// caller, blocks or is made to leave.
    /// </summary>
    /// <param name="translation">The session's translated code.</param>
    /// <param name="context">The registers to start with.</param>
    /// <param name="entryPoint">Where to start.</param>
    /// <param name="returnSlotAddress">
    /// For a continuation: where the return address of the guest's outermost function is. Zero starts a new function.
    /// </param>
    /// <param name="reason">Why it ended, for the log.</param>
    private GuestNativeCallExitReason ExecuteTranslatedSlice(GuestTranslation translation, CpuContext context,
        ulong entryPoint, ulong returnSlotAddress, out string? reason)
    {
        var previousActiveBackend = _activeExecutionBackend;
        var previousActiveContext = _activeCpuContext;
        var previousSentinel = _activeEntryReturnSentinelRip;
        var previousReturnSlotAddress = _activeGuestReturnSlotAddress;
        var previousForcedExit = _activeForcedGuestExit;
        var previousYieldRequested = _activeGuestThreadYieldRequested;
        var previousYieldReason = _activeGuestThreadYieldReason;
        var previousExecutingHostThreadId = Interlocked.Exchange(
            ref _executingHostThreadId, unchecked((int)GetCurrentThreadId()));
        try
        {
            _activeExecutionBackend = this;
            _activeCpuContext = context;
            _activeForcedGuestExit = false;
            _activeGuestThreadYieldRequested = false;
            _activeGuestThreadYieldReason = null;
            BindTlsBase(context);
            var stackPointer = context[CpuRegister.Rsp];
            if (returnSlotAddress == 0 && !TryPushEntryReturn(translation, context, ref stackPointer))
            {
                reason = $"failed to write the guest thread's return address below 0x{stackPointer:X16}";
                return GuestNativeCallExitReason.Exception;
            }

            if (returnSlotAddress != 0 && !context.TryWriteUInt64(returnSlotAddress, translation.ReturnAddress))
            {
                reason = $"failed to patch guest continuation return slot at 0x{returnSlotAddress:X16}";
                return GuestNativeCallExitReason.Exception;
            }

            _activeEntryReturnSentinelRip = translation.ReturnAddress;
            _activeGuestReturnSlotAddress = returnSlotAddress != 0 ? returnSlotAddress : stackPointer;
            var result = RunTranslated(translation, context, entryPoint, stackPointer);
            if (ActiveGuestThreadYieldRequested)
            {
                reason = ActiveGuestThreadYieldReason ?? "guest thread blocked";
                return GuestNativeCallExitReason.Blocked;
            }

            if (ActiveForcedGuestExit)
            {
                reason = LastError ?? "guest thread forced exit";
                return GuestNativeCallExitReason.ForcedExit;
            }

            context[CpuRegister.Rax] = result;
            reason = $"returned 0x{result:X16}";
            return GuestNativeCallExitReason.Returned;
        }
        catch (Exception exception)
        {
            reason = exception.GetType().Name + ": " + exception.Message;
            return GuestNativeCallExitReason.Exception;
        }
        finally
        {
            Volatile.Write(ref _executingHostThreadId, previousExecutingHostThreadId);
            RestoreActiveExecutionThread(
                previousActiveBackend,
                previousActiveContext,
                previousSentinel,
                previousReturnSlotAddress,
                previousForcedExit,
                previousYieldRequested,
                previousYieldReason);
        }
    }

    /// <summary>
    /// Leaves the stack as the x64 entry stubs do: the return address 16 bytes below the thread's stack pointer, and
    /// once more at the stack pointer itself.
    /// </summary>
    private static bool TryPushEntryReturn(GuestTranslation translation, CpuContext context, ref ulong stackPointer)
    {
        var top = stackPointer;
        stackPointer -= 16;
        return context.TryWriteUInt64(top, translation.ReturnAddress) &&
            context.TryWriteUInt64(stackPointer, translation.ReturnAddress);
    }

    /// <summary>The main thread's entry. <see cref="ExecuteEntry"/> has set up everything but the stack.</summary>
    private ulong RunTranslatedEntry(GuestTranslation translation, CpuContext context, ulong entryPoint)
    {
        var stackPointer = context[CpuRegister.Rsp];
        return TryPushEntryReturn(translation, context, ref stackPointer)
            ? RunTranslated(translation, context, entryPoint, stackPointer)
            : throw new InvalidOperationException($"Failed to write the guest's return address at 0x{stackPointer:X16}.");
    }

    /// <summary>Runs guest code until it reaches the return address of its entry function. The result is its rax.</summary>
    internal ulong RunTranslated(GuestTranslation translation, CpuContext context, ulong entryPoint, ulong stackPointer)
    {
        var runner = translation.Rent();
        var thread = TranslatedThread.Current;
        var outerRunner = thread.Runner;
        try
        {
            var state = runner.State;
            LoadContext(state, context);
            thread.Runner = runner;
            runner.BeginThread();
            state->Gpr[GuestRsp] = stackPointer;
            state->Rip = entryPoint;
            while (true)
            {
                var exit = runner.Run();
                switch (exit)
                {
                    case GuestExit.StopAddress when state->Rip == translation.ReturnAddress:
                        return state->Gpr[0];
                    case GuestExit.StopAddress when translation.TryGetImport(state->Rip, out var importIndex):
                        CallImport(runner, importIndex);
                        break;
                    case GuestExit.StopAddress when GuestTranslation.TryGetRoutine(state->Rip, out var routine):
                        CallRoutine(runner, routine);
                        break;
                    case GuestExit.System when TryExecuteSystem(runner):
                        break;
                    case GuestExit.Spinning:
                        SpinNapRuntime.NapTranslated(runner);
                        break;
                    case GuestExit.Requested:
                        Interlocked.And(ref state->ExitRequested, ~GuestState.Leave);
                        break;
                    default:
                        RecoverTranslated(runner, exit);
                        break;
                }
            }
        }
        finally
        {
            thread.Runner = outerRunner;
            translation.Return(runner);
        }
    }

    /// <summary>What the console's CPU answers itself, among it the clock a waiting thread watches.</summary>
    private static bool TryExecuteSystem(GuestRunner runner)
    {
        var state = runner.State;
        var address = state->Rip;
        if (!ConsoleCpu.TryExecute(state, runner.Instruction))
        {
            return false;
        }

        IdleClockWaits.Look(address, state->Gpr[GuestRsp]);
        return true;
    }

    /// <summary>A host routine that emitted x86-64 code calls, with the Win64 calling convention.</summary>
    private void CallRoutine(GuestRunner runner, HostRuntimeFunction routine)
    {
        var state = runner.State;
        ulong back;
        if (!runner.TryRead(state->Gpr[GuestRsp], new Span<byte>(&back, sizeof(ulong))))
        {
            // Once this is resolved the guest is still at the routine.
            RecoverTranslated(runner, GuestExit.MemoryFault);
            return;
        }

        switch (routine)
        {
            case HostRuntimeFunction.SwitchToThread:
                state->Gpr[0] = Thread.Yield() ? 1ul : 0;
                break;
            case HostRuntimeFunction.GetCurrentThreadId:
                state->Gpr[0] = GetCurrentThreadId();
                break;
            case HostRuntimeFunction.SleepHundredNanoseconds:
                const ulong unitsPerMicrosecond = 10;
                HostPreciseClock.SleepMicroseconds((long)(state->Gpr[1] / unitsPerMicrosecond));
                break;
            default:
                throw new InvalidOperationException($"Translated code cannot call {routine}.");
        }

        state->Gpr[GuestRsp] += sizeof(ulong);
        state->Rip = back;
    }

    private static void LoadContext(GuestState* state, CpuContext context)
    {
        for (var n = 0; n < 16; n++)
        {
            state->Gpr[n] = context[(CpuRegister)n];
        }

        // Entries and continuations are function calls, across which no vector register is kept.
        new Span<ulong>(state->Lower, 32).Clear();
        new Span<ulong>(state->Upper, 32).Clear();
        state->Flags = (uint)context.Rflags;
        state->FsBase = context.FsBase;

        // Emitted stubs read the thread's slots through gs, as in a macOS x86-64 process, where gs is the host's too.
        state->GsBase = HostThread.SlotBase;
        state->Mxcsr = context.Mxcsr;
        state->X87 = X87State.Initial with { Control = context.FpuControlWord };
    }

    /// <summary>
    /// What the emitted import trampoline does: lays the registers out for the gateway, calls it, and returns to the
    /// guest with what it left there.
    /// </summary>
    /// <remarks>
    /// The trampoline uses the guest's stack for that. Here nothing of it is on that stack, because the gateway is managed
    /// code, which must not touch memory that can fault, and a GPU cache may begin to watch a page of the stack at any time.
    /// <para>
    /// An import keeps its place in the order of the guest's memory accesses: reading the stack puts a full barrier behind
    /// what the guest did before (sharpemu_guest_copy), and what it does afterwards comes after the import's own reads.
    /// </para>
    /// </remarks>
    private void CallImport(GuestRunner runner, int importIndex)
    {
        var state = runner.State;
        var stackPointer = state->Gpr[GuestRsp];
        var block = stackalloc byte[ImportBlockBytes];
        var below = block - ImportPackStackPointerOffset;
        var pack = (ulong*)below;
        var stack = pack + ImportPackReturnIndex;
        var slots = ImportPackStackSlots;
        if (!runner.TryRead(stackPointer, new Span<byte>(stack, slots * sizeof(ulong))))
        {
            // Close to the end of the stack there are fewer arguments, or a page of it is watched.
            if (!runner.TryRead(stackPointer, new Span<byte>(stack, sizeof(ulong))))
            {
                // Once this is resolved the guest is still at the import.
                RecoverTranslated(runner, GuestExit.MemoryFault);
                return;
            }

            slots = 1;
            while (slots < ImportPackStackSlots &&
                   runner.TryRead(stackPointer + (ulong)(slots * sizeof(ulong)), new Span<byte>(stack + slots, sizeof(ulong))))
            {
                slots++;
            }

            new Span<ulong>(stack + slots, ImportPackStackSlots - slots).Clear();
        }

        for (var n = 0; n < ImportPackReturnIndex; n++)
        {
            pack[n] = state->Gpr[ImportPackRegisters[n]];
        }

        *(ulong*)(below + ImportPackStackPointerOffset) = stackPointer;
        *(int*)(below + ImportPackArgumentsOffset) = slots - 1;
        *(ulong*)(below + ImportPackRaxOffset) = state->Gpr[0];
        *(ulong*)(below + ImportPackR10Offset) = state->Gpr[10];
        *(ulong*)(below + ImportPackR11Offset) = state->Gpr[11];
        *(uint*)(below + ImportPackMxcsrOffset) = state->Mxcsr;
        *(ushort*)(below + ImportPackFpuControlOffset) = state->X87.Control;
        Unsafe.CopyBlockUnaligned(below + ImportPackXmmOffset, state->Lower, ImportPackXmmBytes);

        nint transfer;
        var result = ImportDispatchGatewayManaged(_selfHandlePtr, importIndex, (nint)pack, (nint)(&transfer));
        Volatile.ReadBarrier();
        if (transfer != 0)
        {
            LoadTransferFrame(state, (ulong*)result);
            return;
        }

        Unsafe.CopyBlockUnaligned(state->Lower, below + ImportPackXmmOffset, ImportPackXmmResultBytes);
        for (var n = 0; n < ImportPackReturnIndex; n++)
        {
            state->Gpr[ImportPackRegisters[n]] = pack[n];
        }

        state->Gpr[0] = result;
        state->Gpr[GuestRsp] = stackPointer + sizeof(ulong);
        state->Rip = pack[ImportPackReturnIndex];
    }

    /// <summary>Goes on in another guest context, as the emitted context transfer stub does.</summary>
    private static void LoadTransferFrame(GuestState* state, ulong* frame)
    {
        state->Rip = frame[0];
        state->Gpr[GuestRsp] = frame[1];
        var registers = TransferFrameRegisters;
        for (var n = 0; n < registers.Length; n++)
        {
            state->Gpr[registers[n]] = frame[TransferFrameFirstRegister + n];
        }

        // A new fiber gets the MXCSR of the frame; one that goes on keeps the exceptions noted so far.
        var mxcsr = (uint)frame[TransferFrameMxcsr];
        state->Mxcsr = frame[TransferFrameRestoreFull] != 0
            ? mxcsr
            : (mxcsr & ~MxcsrStatusBits) | (state->Mxcsr & MxcsrStatusBits);
        state->X87.Control = (ushort)frame[TransferFrameFpuControl];
    }

    /// <summary>
    /// Hands what stopped the guest to the recovery chain that serves the signal bridges on x64, in the same form. The
    /// guest has left translated code, so this runs outside any signal handler and may take locks and allocate.
    /// </summary>
    private void RecoverTranslated(GuestRunner runner, GuestExit exit)
    {
        var state = runner.State;
        DirectExecutionFaultFrame.Record record = default;
        var rip = state->Rip;
        switch (exit)
        {
            case GuestExit.MemoryFault:
                record.ExceptionCode = StatusAccessViolation;
                record.NumberParameters = 3;
                record.ExceptionInformation[0] = state->FaultIsWrite != 0 ? FaultAccessWrite : 0ul;
                record.ExceptionInformation[1] = GuestAddressWindow.ToGuest(state->FaultAddress);
                record.ExceptionInformation[2] = state->FaultAddress;
                break;
            case GuestExit.UnmappedCode:
                record.ExceptionCode = StatusAccessViolation;
                record.NumberParameters = 3;
                record.ExceptionInformation[0] = FaultAccessExecute;
                record.ExceptionInformation[1] = GuestAddressWindow.ToGuest(rip);
                record.ExceptionInformation[2] = rip;
                break;
            case GuestExit.DivideError:
                record.ExceptionCode = StatusIntegerDivideByZero;
                break;
            case GuestExit.Breakpoint:
                // As after a trap: behind the int3.
                record.ExceptionCode = StatusBreakpoint;
                rip = runner.Instruction.NextIP;
                break;
            case GuestExit.Syscall:
                // As from a kernel that refused the call: behind it.
                record.ExceptionCode = DirectExecutionFaultFrame.HostSyscallTrapCode;
                rip = runner.Instruction.NextIP;
                break;
            case GuestExit.Unsupported when runner.Instruction.Code == Iced.Intel.Code.Int_imm8:
                // User code may not raise it: a general protection fault, which has no address (MayBeSoftwareInterrupt).
                record.ExceptionCode = StatusAccessViolation;
                record.NumberParameters = 2;
                record.ExceptionInformation[1] = ulong.MaxValue;
                break;
            default:
                record.ExceptionCode = StatusIllegalInstruction;
                break;
        }

        record.ExceptionAddress = (void*)rip;
        var registers = stackalloc byte[DirectExecutionFaultFrame.ContextSize];
        new Span<byte>(registers, DirectExecutionFaultFrame.ContextSize).Clear();
        var gpr = (ulong*)(registers + DirectExecutionFaultFrame.RaxOffset);
        new ReadOnlySpan<ulong>(state->Gpr, 16).CopyTo(new Span<ulong>(gpr, 16));
        DirectExecutionFaultFrame.WriteRegister(registers, DirectExecutionFaultFrame.RipOffset, rip);
        const uint alwaysSet = 0x202;
        *(uint*)(registers + DirectExecutionFaultFrame.EflagsOffset) = state->Flags | alwaysSet;
        var image = new Span<byte>(registers + DirectExecutionFaultFrame.FltSaveOffset, FxState.Bytes);
        FxState.Save(state, image);
        *(uint*)(registers + DirectExecutionFaultFrame.MxcsrOffset) = state->Mxcsr;
        DirectExecutionFaultContext.VectorRegistersBridged = true;
        DirectExecutionFaultContext.FloatingPointStateBridged = true;
        DirectExecutionFaultContext.UpperYmmRegisters = (nint)state->Upper;
        DirectExecutionFaultFrame.Pointers pointers;
        pointers.ExceptionRecord = &record;
        pointers.ContextRecord = registers;
        if (SharedRawFaultRecovery(&pointers) != -1 && VectoredHandler(&pointers) != -1)
        {
            EndWithUnrecoveredFault(runner, exit);
        }

        new ReadOnlySpan<ulong>(gpr, 16).CopyTo(new Span<ulong>(state->Gpr, 16));
        state->Rip = DirectExecutionFaultFrame.ReadRegister(registers, DirectExecutionFaultFrame.RipOffset);
        state->Flags = *(uint*)(registers + DirectExecutionFaultFrame.EflagsOffset);
        FxState.Load(state, image);
    }

    /// <summary>The recovery chain has written its report. As on x64, a guest that crashed takes the process with it.</summary>
    private static void EndWithUnrecoveredFault(GuestRunner runner, GuestExit exit)
    {
        var state = runner.State;
        var what = exit switch
        {
            GuestExit.MemoryFault => $"{(state->FaultIsWrite != 0 ? "wrote to" : "read")} 0x{state->FaultAddress:X}",
            GuestExit.UnmappedCode => "jumped to where no code is",
            _ => $"{exit}: {runner.Instruction}",
        };
        var message = $"Guest code at 0x{state->Rip:X} cannot go on ({what}).";
        Console.Error.WriteLine("[LOADER][FATAL] " + message);
        Console.Error.Flush();
        SharpEmu.Logging.ConsoleFileMirror.FailFast(message);
    }
}
