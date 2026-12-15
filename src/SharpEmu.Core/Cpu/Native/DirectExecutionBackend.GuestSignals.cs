// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
	private const int GuestSigsegv = 11;
	private const int GuestSaSiginfo = 0x40;
	private const int GuestSaResethand = 0x04;
	private const int GuestSegvMaperr = 1;
	private const int GuestSegvAccerr = 2;
	private const uint GuestPageFaultTrap = 12;
	private const uint StatusPrivilegedInstruction = 0xC0000096u;
	private const uint StatusIllegalInstructionCode = 0xC000001Du;
	private const uint StatusAccessViolation = 0xC0000005u;

	private const int GuestSiginfoSize = 80;
	private const int GuestSiginfoAddrOffset = 24;
	private const int GuestSiginfoTrapnoOffset = 40;
	private const int GuestUcontextSize = 0x500;
	private const int GuestUcontextMcontextOffset = 0x40;
	private const int GuestUcontextStackOffset = 0x4C8;
	private const int GuestMcontextSize = 0x480;
	private const int GuestMcontextTrapnoOffset = 128;
	private const int GuestMcontextAddrOffset = 136;
	private const int GuestMcontextErrOffset = 152;
	private const int GuestMcontextRipOffset = 160;
	private const int GuestMcontextCsOffset = 168;
	private const int GuestMcontextRflagsOffset = 176;
	private const int GuestMcontextRspOffset = 184;
	private const int GuestMcontextSsOffset = 192;
	private const int GuestMcontextLenOffset = 200;
	private const int GuestMcontextFpformatOffset = 208;
	private const int GuestMcontextOwnedfpOffset = 216;
	private const int GuestMcontextFpstateOffset = 0x100;
	private const int GuestMcontextFsbaseOffset = 0x440;
	private const int GuestXsaveHeaderOffset = 512;
	private const int GuestXsaveUpperYmmOffset = 576;
	private const ulong GuestXsaveLegacyFeatures = 0x3;
	private const long GuestFpformatXmm = 0x10002;
	private const long GuestFpownedFpu = 0x20001;
	private const ulong GuestUserCodeSelector = 0x43;
	private const ulong GuestUserDataSelector = 0x3B;

	private const int ContextFlagsOffset = 0x30;
	private const int ContextMxcsrOffset = 0x34;
	private const int ContextEflagsOffset = 0x44;
	private const int ContextFltSaveOffset = 0x100;
	private const int FxsaveSize = 512;
	private const int FxsaveMxcsrOffset = 24;
	private const uint ContextXstateFlag = 0x40;
	private const uint XstateAvx = 2;
	private const ulong XstateMaskAvx = 1UL << 2;
	private const int UpperYmmBytes = 256;
	private const uint GuestUserFlagsMask = 0xCD5;
	private const uint TrapAndDirectionFlags = 0x500;

	private static readonly (int Mcontext, int Context)[] GuestSignalRegisterSlots =
	[
		(8, 176), (16, 168), (24, 136), (32, 128), (40, 184), (48, 192), (56, 120), (64, 144),
		(72, 160), (80, 200), (88, 208), (96, 216), (104, 224), (112, 232), (120, 240),
	];

	private readonly ConcurrentDictionary<ulong, GuestSignalThread> _guestSignalThreads = new();
	private nint _guestSignalReturnStub;
	private long _guestSignalDeliveries;
	private long _guestSignalReturns;
	private long _guestSignalsRefused;

	/// <summary>Guest SIGSEGVs delivered to a guest handler.</summary>
	internal long GuestSignalDeliveryCount => Interlocked.Read(ref _guestSignalDeliveries);

	/// <summary>Guest signal handlers that returned and resumed the interrupted guest context.</summary>
	internal long GuestSignalReturnCount => Interlocked.Read(ref _guestSignalReturns);

	/// <summary>
	/// Guest faults in guest code a guest SIGSEGV handler was installed for, that this host
	/// refused to deliver (nested fault in the handler, no signal stack, no return stub, or a
	/// fault frame without the floating-point state the guest ucontext needs). Each is logged.
	/// </summary>
	internal long RefusedGuestSignalCount => Interlocked.Read(ref _guestSignalsRefused);

	private sealed class GuestSignalThread
	{
		public ulong StackBase;
		public readonly Stack<GuestSignalFrame> Frames = new();
	}

	private sealed class GuestSignalFrame(ulong ucontext)
	{
		public ulong Ucontext { get; } = ucontext;
	}

	private static ulong GuestSignalThreadKey()
	{
		var handle = GuestThreadExecution.CurrentGuestThreadHandle;
		return handle != 0 ? handle : (1UL << 63) | GetCurrentThreadId();
	}

	// Delivers a guest SIGSEGV the way the PS5 kernel does: the handler runs on a signal stack
	// with (signo, siginfo or si_code, ucontext), and returning from it resumes the context saved
	// in the ucontext, which the handler may have edited. Only a fault in guest code (stack pointer
	// on a guest stack) that no host handler above explained reaches this point: GPU write
	// tracking, PageGuard, lazy commit, the guest allocator hole and the TBB worker abort all run
	// first. Windows builds the frame from its CONTEXT; a POSIX bridge provides the same CONTEXT
	// view from the signal frame, including the FXSAVE image (FloatingPointStateBridged) and the
	// upper YMM halves (UpperYmmRegisters), and sigreturn applies the edits.
	private bool TryDeliverGuestSignal(EXCEPTION_RECORD* exceptionRecord, void* contextRecord, ulong rip, ulong rsp)
	{
		if (exceptionRecord->ExceptionCode != StatusAccessViolation ||
			exceptionRecord->NumberParameters < 2 || rip == StackCheckGuardValue || IsUnresolvedSentinel(rip) ||
			IsUnresolvedSentinel((ulong)exceptionRecord->ExceptionAddress) ||
			!KernelPosixCompatExports.TryGetSignalAction(GuestSigsegv, out var handler, out var flags) ||
			!IsGuestStackFault(rsp))
		{
			return false;
		}

		var thread = _guestSignalThreads.GetOrAdd(GuestSignalThreadKey(), static _ => new GuestSignalThread());
		if (thread.StackBase != 0 && rsp >= thread.StackBase && rsp - thread.StackBase < GuestThreadStackSize)
		{
			Console.Error.WriteLine(
				$"[LOADER][ERROR] Guest SIGSEGV inside its own handler is not delivered: rip=0x{rip:X16} " +
				$"address=0x{exceptionRecord->ExceptionInformation[1]:X16}");
			Interlocked.Increment(ref _guestSignalsRefused);
			return false;
		}

		if (!OperatingSystem.IsWindows() && !DirectExecutionFaultContext.FloatingPointStateBridged)
		{
			RefuseGuestSignal("the fault frame does not carry the FXSAVE image the guest ucontext needs", rip);
			return false;
		}

		lock (thread.Frames)
		{
			thread.Frames.Clear();
		}

		if (thread.StackBase == 0 && !TryMapGuestSignalStack(out thread.StackBase))
		{
			Interlocked.Increment(ref _guestSignalsRefused);
			return false;
		}

		if (!EnsureGuestSignalReturnStub())
		{
			RefuseGuestSignal("the signal return stub could not be allocated", rip);
			return false;
		}

		var accessType = exceptionRecord->ExceptionInformation[0];
		var faultAddress = exceptionRecord->ExceptionInformation[1];
		var mapped = VirtualQuery((void*)faultAddress, out var region, (nuint)sizeof(MEMORY_BASIC_INFORMATION64)) != 0 &&
			region.State == MEM_COMMIT && (region.Protect & 0xFF) is not (0 or 1);
		var errorCode = 4UL | (mapped ? 1UL : 0) | (accessType == 1 ? 2UL : 0) | (accessType == 8 ? 0x10UL : 0);

		var top = thread.StackBase + GuestThreadStackSize;
		var siginfo = (top - 128 - GuestSiginfoSize) & ~0xFUL;
		var ucontext = (siginfo - GuestUcontextSize) & ~0x3FUL;
		var returnSlot = ucontext - sizeof(ulong);
		new Span<byte>((void*)siginfo, GuestSiginfoSize).Clear();
		new Span<byte>((void*)ucontext, GuestUcontextSize).Clear();

		var code = mapped ? GuestSegvAccerr : GuestSegvMaperr;
		*(int*)siginfo = GuestSigsegv;
		*(int*)(siginfo + 8) = code;
		*(ulong*)(siginfo + GuestSiginfoAddrOffset) = faultAddress;
		*(uint*)(siginfo + GuestSiginfoTrapnoOffset) = GuestPageFaultTrap;

		var mcontext = (byte*)ucontext + GuestUcontextMcontextOffset;
		foreach (var (mcontextOffset, contextOffset) in GuestSignalRegisterSlots)
		{
			*(ulong*)(mcontext + mcontextOffset) = ReadCtxU64(contextRecord, contextOffset);
		}

		*(uint*)(mcontext + GuestMcontextTrapnoOffset) = GuestPageFaultTrap;
		*(ulong*)(mcontext + GuestMcontextAddrOffset) = faultAddress;
		*(ulong*)(mcontext + GuestMcontextErrOffset) = errorCode;
		*(ulong*)(mcontext + GuestMcontextRipOffset) = rip;
		*(ulong*)(mcontext + GuestMcontextCsOffset) = GuestUserCodeSelector;
		*(ulong*)(mcontext + GuestMcontextRflagsOffset) = *(uint*)((byte*)contextRecord + ContextEflagsOffset);
		*(ulong*)(mcontext + GuestMcontextRspOffset) = rsp;
		*(ulong*)(mcontext + GuestMcontextSsOffset) = GuestUserDataSelector;
		*(long*)(mcontext + GuestMcontextLenOffset) = GuestMcontextSize;
		*(long*)(mcontext + GuestMcontextFpformatOffset) = GuestFpformatXmm;
		*(long*)(mcontext + GuestMcontextOwnedfpOffset) = GuestFpownedFpu;
		var fpstate = mcontext + GuestMcontextFpstateOffset;
		new ReadOnlySpan<byte>((byte*)contextRecord + ContextFltSaveOffset, FxsaveSize).CopyTo(new Span<byte>(fpstate, FxsaveSize));
		*(ulong*)(fpstate + GuestXsaveHeaderOffset) = GuestXsaveLegacyFeatures | (CaptureUpperYmm(contextRecord, fpstate + GuestXsaveUpperYmmOffset) ? XstateMaskAvx : 0);
		*(ulong*)(mcontext + GuestMcontextFsbaseOffset) = ActiveCpuContext?.FsBase ?? 0;
		*(ulong*)(ucontext + GuestUcontextStackOffset) = thread.StackBase;
		*(ulong*)(ucontext + GuestUcontextStackOffset + 8) = GuestThreadStackSize;

		lock (thread.Frames)
		{
			thread.Frames.Push(new GuestSignalFrame(ucontext));
		}
		*(ulong*)returnSlot = (ulong)_guestSignalReturnStub;

		WriteCtxU64(contextRecord, CTX_RIP, handler);
		WriteCtxU64(contextRecord, CTX_RSP, returnSlot);
		WriteCtxU64(contextRecord, 176, GuestSigsegv);
		WriteCtxU64(contextRecord, 168, (flags & GuestSaSiginfo) != 0 ? siginfo : (ulong)code);
		WriteCtxU64(contextRecord, 136, ucontext);
		WriteCtxU64(contextRecord, 128, faultAddress);
		WriteCtxU64(contextRecord, CTX_RAX, 0);
		*(uint*)((byte*)contextRecord + ContextEflagsOffset) &= ~TrapAndDirectionFlags;

		if ((flags & GuestSaResethand) != 0)
		{
			KernelPosixCompatExports.ResetSignalAction(GuestSigsegv);
		}

		var delivery = Interlocked.Increment(ref _guestSignalDeliveries);
		if (delivery <= 4 || (delivery & (delivery - 1)) == 0)
		{
			Console.Error.WriteLine(
				$"[LOADER][INFO] Delivered guest SIGSEGV #{delivery}: rip=0x{rip:X16} address=0x{faultAddress:X16} " +
				$"err=0x{errorCode:X} handler=0x{handler:X16}");
		}

		return true;
	}

	private void RefuseGuestSignal(string reason, ulong rip)
	{
		Interlocked.Increment(ref _guestSignalsRefused);
		Console.Error.WriteLine($"[LOADER][ERROR] Guest SIGSEGV is not delivered: {reason}; rip=0x{rip:X16}");
	}

	private bool TryCompleteGuestSignalReturn(EXCEPTION_RECORD* exceptionRecord, void* contextRecord, ulong rip)
	{
		// The stub is HLT on Windows (STATUS_PRIVILEGED_INSTRUCTION) and UD2 elsewhere: HLT in user
		// mode is a #GP that POSIX reports as a SIGSEGV with no fault address (Rosetta 2 included,
		// measured), which the GPU and lazy-commit paths would look at first; UD2 is an unambiguous
		// SIGILL.
		var stub = _guestSignalReturnStub;
		if (stub == 0 || rip != (ulong)stub ||
			exceptionRecord->ExceptionCode != (OperatingSystem.IsWindows() ? StatusPrivilegedInstruction : StatusIllegalInstructionCode))
		{
			return false;
		}

		GuestSignalFrame? frame = null;
		if (_guestSignalThreads.TryGetValue(GuestSignalThreadKey(), out var thread))
		{
			lock (thread.Frames)
			{
				thread.Frames.TryPop(out frame);
			}
		}

		if (frame is null)
		{
			Console.Error.WriteLine("[LOADER][ERROR] Guest signal handler returned without a delivered frame.");
			return false;
		}

		var mcontext = (byte*)frame.Ucontext + GuestUcontextMcontextOffset;
		foreach (var (mcontextOffset, contextOffset) in GuestSignalRegisterSlots)
		{
			WriteCtxU64(contextRecord, contextOffset, *(ulong*)(mcontext + mcontextOffset));
		}

		WriteCtxU64(contextRecord, CTX_RIP, *(ulong*)(mcontext + GuestMcontextRipOffset));
		WriteCtxU64(contextRecord, CTX_RSP, *(ulong*)(mcontext + GuestMcontextRspOffset));
		var eflags = (uint*)((byte*)contextRecord + ContextEflagsOffset);
		*eflags = (*eflags & ~GuestUserFlagsMask) | ((uint)*(ulong*)(mcontext + GuestMcontextRflagsOffset) & GuestUserFlagsMask);
		var fpstate = mcontext + GuestMcontextFpstateOffset;
		new ReadOnlySpan<byte>(fpstate, FxsaveSize).CopyTo(new Span<byte>((byte*)contextRecord + ContextFltSaveOffset, FxsaveSize));
		*(uint*)((byte*)contextRecord + ContextMxcsrOffset) = *(uint*)(fpstate + FxsaveMxcsrOffset);
		RestoreUpperYmm(contextRecord, fpstate + GuestXsaveUpperYmmOffset, (*(ulong*)(fpstate + GuestXsaveHeaderOffset) & XstateMaskAvx) != 0);
		Interlocked.Increment(ref _guestSignalReturns);
		return true;
	}

	private bool IsGuestStackFault(ulong rsp)
	{
		var state = TlsGetValue(_hostRspSlotTlsIndex);
		if (state == 0)
		{
			return false;
		}

		if (!OperatingSystem.IsWindows())
		{
			// No swappable stack bounds here (EmitHostStackBounds emits nothing): a saved host RSP
			// says this thread entered guest code, and the platform reports the host thread's stack.
			if (*(ulong*)state == 0 || !ExecutionPlatform.TryGetCurrentThreadHostStack(out var bottom, out var top))
			{
				return false;
			}

			return rsp < bottom || rsp >= top;
		}

		var hostTop = *(ulong*)(state + 8);
		if (hostTop == 0)
		{
			return false;
		}

		GetCurrentThreadStackLimits(out var hostReservationBottom, out _);
		return rsp < hostReservationBottom || rsp >= hostTop;
	}

	private bool TryMapGuestSignalStack(out ulong stackBase)
	{
		stackBase = 0;
		string? error = null;
		var context = ActiveCpuContext ?? _cpuContext;
		if (context is null || !TryGetVirtualMemory(context, out var virtualMemory) ||
			!TryMapGuestThreadRegion(virtualMemory, GuestThreadStackBaseAddress, GuestThreadStackSize,
				ProgramHeaderFlags.Read | ProgramHeaderFlags.Write, out stackBase, out error))
		{
			Console.Error.WriteLine($"[LOADER][ERROR] Guest signal stack could not be mapped: {error ?? "no guest memory"}");
			return false;
		}

		return true;
	}

	private bool EnsureGuestSignalReturnStub()
	{
		if (Volatile.Read(ref _guestSignalReturnStub) != 0)
		{
			return true;
		}

		var memory = (byte*)VirtualAlloc(null, 4096, 12288u, 4u);
		if (memory == null)
		{
			return false;
		}

		if (OperatingSystem.IsWindows())
		{
			memory[0] = 0xF4; // hlt
		}
		else
		{
			memory[0] = 0x0F; // ud2
			memory[1] = 0x0B;
		}
		uint oldProtect;
		if (!VirtualProtect(memory, 4096, 32u, &oldProtect))
		{
			VirtualFree(memory, 0, 32768u);
			return false;
		}

		FlushInstructionCache(GetCurrentProcess(), memory, 1);
		if (Interlocked.CompareExchange(ref _guestSignalReturnStub, (nint)memory, 0) != 0)
		{
			VirtualFree(memory, 0, 32768u);
		}

		return true;
	}

	private static bool CaptureUpperYmm(void* contextRecord, byte* destination)
	{
		if (!OperatingSystem.IsWindows())
		{
			var live = (byte*)DirectExecutionFaultContext.UpperYmmRegisters;
			if (live == null)
			{
				return false;
			}

			new ReadOnlySpan<byte>(live, UpperYmmBytes).CopyTo(new Span<byte>(destination, UpperYmmBytes));
			return true;
		}

		if ((*(uint*)((byte*)contextRecord + ContextFlagsOffset) & ContextXstateFlag) == 0 ||
			GetXStateFeaturesMask(contextRecord, out var mask) == 0 || (mask & XstateMaskAvx) == 0)
		{
			return false;
		}

		var upper = LocateXStateFeature(contextRecord, XstateAvx, out var length);
		if (upper == null || length < UpperYmmBytes)
		{
			return false;
		}

		new ReadOnlySpan<byte>(upper, UpperYmmBytes).CopyTo(new Span<byte>(destination, UpperYmmBytes));
		return true;
	}

	private static void RestoreUpperYmm(void* contextRecord, byte* source, bool present)
	{
		if (!OperatingSystem.IsWindows())
		{
			var live = (byte*)DirectExecutionFaultContext.UpperYmmRegisters;
			if (live == null)
			{
				return;
			}

			var halves = new Span<byte>(live, UpperYmmBytes);
			if (present)
			{
				new ReadOnlySpan<byte>(source, UpperYmmBytes).CopyTo(halves);
			}
			else
			{
				halves.Clear();
			}

			return;
		}

		if ((*(uint*)((byte*)contextRecord + ContextFlagsOffset) & ContextXstateFlag) == 0 ||
			GetXStateFeaturesMask(contextRecord, out var mask) == 0)
		{
			return;
		}

		var upper = LocateXStateFeature(contextRecord, XstateAvx, out var length);
		if (upper == null || length < UpperYmmBytes)
		{
			return;
		}

		var target = new Span<byte>(upper, UpperYmmBytes);
		if (present)
		{
			new ReadOnlySpan<byte>(source, UpperYmmBytes).CopyTo(target);
		}
		else
		{
			target.Clear();
		}

		_ = SetXStateFeaturesMask(contextRecord, mask | XstateMaskAvx);
	}

	// Upstream declares this next to its stack-bounds code, which the fork moved into the Windows
	// execution platform (WindowsStackBounds). Only the Windows branch of IsGuestStackFault calls it.
	[DllImport("kernel32.dll", ExactSpelling = true)]
	private static extern void GetCurrentThreadStackLimits(out ulong lowLimit, out ulong highLimit);

	[DllImport("kernel32.dll", ExactSpelling = true)]
	private static extern void* LocateXStateFeature(void* context, uint featureId, out uint length);

	[DllImport("kernel32.dll", ExactSpelling = true)]
	private static extern int GetXStateFeaturesMask(void* context, out ulong featureMask);

	[DllImport("kernel32.dll", ExactSpelling = true)]
	private static extern int SetXStateFeaturesMask(void* context, ulong featureMask);
}
