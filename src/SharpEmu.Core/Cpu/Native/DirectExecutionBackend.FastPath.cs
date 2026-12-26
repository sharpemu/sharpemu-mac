// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;

using SharpEmu.Core.Cpu.Native.Platform;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Native fast-path stubs for the trivial per-thread imports that dominate the
/// HLE call count. Each stub answers from <see cref="GuestFastPath"/>'s
/// per-host-thread block and jumps to the normal import trampoline whenever it
/// cannot, so the managed implementation stays the single source of truth for
/// every case the stub does not handle.
/// </summary>
public sealed unsafe partial class DirectExecutionBackend
{
	internal enum GuestFastPathStub
	{
		None,
		PthreadSelf,
		PthreadGetspecific,
		MemoryCopy,
		MemorySet,

		/// <summary>
		/// An export whose whole observable effect is RAX = 0. The thunk is
		/// <c>xor eax,eax; ret</c>, so the guest never crosses into managed code.
		/// </summary>
		ConstantZero,

		/// <summary>clock_gettime / sceKernelClockGettime for the realtime and monotonic clock ids.</summary>
		ClockGettime,

		/// <summary>gettimeofday(tv, NULL).</summary>
		GetTimeOfDay,

		/// <summary>sceKernelGetProcessTime: microseconds since process start.</summary>
		ProcessTimeMicroseconds,

		/// <summary>
		/// scePthreadGetthreadid / pthread_getthreadid_np: the unique id the managed export published
		/// for the self handle bound to this host thread (GuestFastPath.BlockThreadUniqueIdOffset).
		/// </summary>
		PthreadGetthreadid,
	}

	// clock_gettime / sceKernelClockGettime / gettimeofday / sceKernelGetProcessTime.
	private const string ClockGettimeNid = "lLMT9vJAck0";
	private const string KernelClockGettimeNid = "QBi7HCK03hw";
	private const string GettimeofdayNid = "n88vx3C5nW8";
	private const string KernelGetProcessTimeNid = "4J2sUJmuHZQ";

	/// <summary>
	/// What a clock stub calls and subtracts: the host's monotonic counter (the same
	/// <c>mach_absolute_time</c> the managed Stopwatch reads, which makes the stub's answer
	/// exactly the managed export's), the process start in that counter, the host realtime clock, and
	/// the guest clock hold's published state (<see cref="GuestClockHold.NativeState"/>): the monotonic
	/// and process-time stubs subtract the time the guest clock was held, as the managed clocks do.
	/// </summary>
	internal readonly record struct ClockStubTargets(nint MachAbsoluteTime, long ProcessStartCounter, nint ClockGettime, nint ClockHoldState);

	// SHARPEMU_HLE_FAST_CLOCK=0 keeps the clock reads on the managed exports.
	private static readonly bool ClockStubsEnabled =
		!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_HLE_FAST_CLOCK"), "0", StringComparison.Ordinal);

	private ClockStubTargets? _clockStubTargets;

	// scePthreadSelf / pthread_self.
	private const string PthreadSelfNid = "aI+OeCz8xrQ";
	private const string PosixPthreadSelfNid = "EotR8a3ASf4";

	// scePthreadGetthreadid / pthread_getthreadid_np.
	private const string PthreadGetthreadidNid = "EI-5-jlq2dE";
	private const string PosixPthreadGetthreadidNid = "3eqs37G74-s";

	// scePthreadGetspecific / pthread_getspecific.
	private const string PthreadGetspecificNid = "eoht7mQOCmo";
	private const string PosixPthreadGetspecificNid = "0-KXaS70xy4";

	// memcpy / memmove.
	private const string MemcpyNid = "Q3VBxCXhUHs";
	private const string MemmoveNid = "+P6FRGH4LfA";
	private const string MemsetNid = "8zTFvBIAIN8";

	// Guest memory is identity-mapped and every fault the copy can take (write tracking, lazy
	// commit) is resolved from the fault address alone, so the copy may run as guest-side code.
	// SHARPEMU_HLE_FAST_MEMCPY=0 keeps it on the managed export.
	private static readonly bool GuestMemoryCopyStubEnabled =
		!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_HLE_FAST_MEMCPY"), "0", StringComparison.Ordinal);

	// SHARPEMU_NATIVE_IMPORT_THUNKS=0 routes the constant-result imports back
	// through the managed gateway, which is the way to tell a thunk apart from
	// the export it stands in for.
	private static readonly bool NativeImportThunksEnabled =
		!string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_NATIVE_IMPORT_THUNKS"),
			"0",
			StringComparison.Ordinal);

	/// <summary>
	/// Imports whose managed export does nothing but set RAX to 0 and report
	/// success, for every argument and in every state.
	/// </summary>
	/// <remarks>
	/// These are the unimplemented input and gesture surfaces a title polls
	/// every frame regardless: Quake crosses into managed code 22.1 million
	/// times in two minutes for the five hottest of them, and the import
	/// profile measures their export bodies at 23-42 ns behind a ~300 ns
	/// crossing. A native thunk removes the crossing rather than shortening it.
	///
	/// The list is only sound while those exports really are constant, so
	/// NativeImportThunkTests drives each managed export with varied arguments
	/// and fails if one ever answers with anything but RAX = 0 - which is what
	/// would happen the day somebody implements it for real.
	/// </remarks>
	private static bool IsConstantZeroImport(string nid) => nid is
		// libSceSystemGesture is entirely unimplemented; a title's touch
		// pipeline polls these on every frame.
		"3pcAvmwKCvM" or // sceSystemGestureInitializePrimitiveTouchRecognizer
		"FWF8zkhr854" or // sceSystemGestureCreateTouchRecognizer
		"qpo-mEOwje0" or // sceSystemGestureOpen
		"GgFMb22sbbI" or // sceSystemGestureUpdatePrimitiveTouchRecognizer
		"j4h82CQWENo" or // sceSystemGestureUpdateTouchRecognizer
		"h8uongcBNVs" or // sceSystemGestureGetTouchEventsCount
		"1MMK0W-kMgA" or // sceSystemGestureAppendTouchRecognizer
		"wPJGwI2RM2I" or // sceSystemGestureUpdateAllTouchRecognizer
		// Keyboard and mouse surfaces the host does not present to the guest.
		"-4GCfYdNF1s" or // sceImeUpdate
		"x8qnXqh-tiM" or // sceMouseRead
		// The CPU profiler, which is never attached: a title marks up every scope, and the job manager module it
		// ships reports every job.
		"zw+celG7zSI" or // sceRazorCpuPushMarker
		"uZrOwuNJX-M" or // sceRazorCpuPushMarkerStatic
		"YpkGsMXP3ew" or // sceRazorCpuPopMarker
		"9FowWFMEIM8" or // sceRazorCpuJobManagerSequence
		"KP+TBWGHlgs" or // sceRazorCpuJobManagerJob
		"dnEdyY4+klQ";   // sceRazorCpuJobManagerDispatch

	private uint _fastPathBlockTlsIndex = uint.MaxValue;
	private bool _guestFastPathEnabled;
	private bool _nativeConstantThunksAllowed;
	private int _guestFastPathStubCount;
	private int _nativeConstantThunkCount;

	/// <summary>
	/// Decides whether native fast-path stubs may be installed for this run and
	/// arms <see cref="GuestFastPath"/> if so. Any diagnostic mode that must
	/// observe every import call keeps the fast path off, because a stub answers
	/// without ever reaching the managed gateway that does the tracing.
	/// </summary>
	private void ConfigureGuestFastPath()
	{
		_guestFastPathEnabled = false;
		_guestFastPathStubCount = 0;
		_nativeConstantThunkCount = 0;

		// A constant thunk answers without reaching the managed gateway, so a
		// diagnostic mode that has to observe every import call rules it out -
		// the same reason the TLS stubs below are gated. It needs no TLS read,
		// so it survives on a platform whose TLS access is a real call, and it
		// needs no per-thread block, so it does not depend on GuestFastPath
		// being armed at all.
		_nativeConstantThunksAllowed =
			RunsEmittedGuestCode &&
			!_logAllImports &&
			string.IsNullOrEmpty(_importFilter);

		_clockStubTargets = ResolveClockStubTargets();

		// Emission needs a TLS read the platform can express as inline code
		// (the Darwin pthread gs-indexed key array). Platforms whose TLS read is
		// a real call keep the managed gateway.
		if ((ExecutionPlatform.Capabilities & DirectExecutionCapabilities.EmittedTlsFastPath) == 0 ||
			!RunsEmittedGuestCode)
		{
			return;
		}

		if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_HLE_FAST_PATH"), "0", StringComparison.Ordinal))
		{
			Console.Error.WriteLine("[LOADER][INFO] HLE native fast path disabled by SHARPEMU_HLE_FAST_PATH=0.");
			return;
		}

		if (_logAllImports ||
			!string.IsNullOrEmpty(_importFilter) ||
			string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_PTHREADS"), "1", StringComparison.Ordinal))
		{
			Console.Error.WriteLine(
				"[LOADER][INFO] HLE native fast path disabled: import/pthread tracing needs every call in the gateway.");
			return;
		}

		if (_fastPathBlockTlsIndex == uint.MaxValue)
		{
			_fastPathBlockTlsIndex = TlsAlloc();
			if (_fastPathBlockTlsIndex == uint.MaxValue)
			{
				return;
			}
		}

		var tlsIndex = _fastPathBlockTlsIndex;
		// The same per-thread publish also hands the thread its guest CPU number for rewritten RDTSCPs (see
		// RdtscRewrite.TscAuxSource.ThreadKey).
		GuestFastPath.Enable(block =>
		{
			TlsSetValue(tlsIndex, block);
			SharpEmu.Core.Loader.RdtscRewrite.PublishThreadTscAux(TlsSetValue);
		});
		_guestFastPathEnabled = true;
	}

	private ClockStubTargets? ResolveClockStubTargets()
	{
		// The stubs read the host clocks without entering managed code, so anything that must see
		// every import call - and the import-loop guard, which time reads reset - rules them out.
		if (!ClockStubsEnabled ||
			RuntimeInformation.ProcessArchitecture != Architecture.X64 ||
			!_nativeConstantThunksAllowed ||
			!NativeImportThunksEnabled ||
			GuestWriteWatch.Armed ||
			string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_DISABLE_IMPORT_LOOP_GUARD"), "0", StringComparison.Ordinal) ||
			!SharpEmu.Libs.Kernel.KernelRuntimeCompatExports.HostCounterMatchesProcessTimeFrequency)
		{
			return null;
		}

		// The platform names the routines (and vouches that its counter ticks in nanoseconds, as
		// Stopwatch does), so no OS-specific code lives here.
		if (!ExecutionPlatform.TryGetHostClockEntryPoints(out var counter, out var clockGettime) ||
			counter == 0 ||
			clockGettime == 0)
		{
			return null;
		}

		return new ClockStubTargets(counter, SharpEmu.Libs.Kernel.KernelRuntimeCompatExports.ProcessStartCounter, clockGettime,
			GuestClockHold.NativeState);
	}

	internal static GuestFastPathStub ClassifyGuestFastPathStub(string nid) => nid switch
	{
		PthreadSelfNid or PosixPthreadSelfNid => GuestFastPathStub.PthreadSelf,
		PthreadGetspecificNid or PosixPthreadGetspecificNid => GuestFastPathStub.PthreadGetspecific,
		PthreadGetthreadidNid or PosixPthreadGetthreadidNid => GuestFastPathStub.PthreadGetthreadid,
		MemcpyNid or MemmoveNid => GuestFastPathStub.MemoryCopy,
		MemsetNid => GuestFastPathStub.MemorySet,
		ClockGettimeNid or KernelClockGettimeNid => GuestFastPathStub.ClockGettime,
		GettimeofdayNid => GuestFastPathStub.GetTimeOfDay,
		KernelGetProcessTimeNid => GuestFastPathStub.ProcessTimeMicroseconds,
		// SYNC-e0a109650: the sceAgc builder stubs moved to upstream's DirectExecutionBackend.AgcStubs.cs
		// (TryCreateGuestStub), which now owns them on every host.
		_ => IsConstantZeroImport(nid)
			? GuestFastPathStub.ConstantZero
			: GuestFastPathStub.None,
	};

	/// <summary>
	/// Builds the native stub for <paramref name="nid"/>, falling back to
	/// <paramref name="fallbackTrampoline"/> (the import's managed gateway
	/// trampoline) for every case the stub declines.
	/// </summary>
	private unsafe bool TryCreateGuestFastPathStub(string nid, nint fallbackTrampoline, out nint address)
	{
		address = 0;
		if (fallbackTrampoline == 0)
		{
			return false;
		}

		var kind = ClassifyGuestFastPathStub(nid);
		if (kind == GuestFastPathStub.None ||
			// The write watch inspects every managed guest write, which a native copy never reaches.
			(kind is GuestFastPathStub.MemoryCopy or GuestFastPathStub.MemorySet && (!GuestMemoryCopyStubEnabled || GuestWriteWatch.Armed)) ||
			// SHARPEMU_HLE_FAST_THREADID=0 keeps the thread-id query on the managed export.
			(kind == GuestFastPathStub.PthreadGetthreadid && !SharpEmu.Libs.Kernel.KernelPthreadState.FastThreadIdEnabled))
		{
			return false;
		}

		if (kind == GuestFastPathStub.ConstantZero)
		{
			// A constant answer needs neither the per-thread block nor a
			// fallback, so it does not depend on the emitted TLS read the other
			// stubs do - but it is still invisible to import tracing, which has
			// to see every call.
			if (!NativeImportThunksEnabled || !_nativeConstantThunksAllowed)
			{
				return false;
			}
		}
		else if (kind is GuestFastPathStub.ClockGettime or GuestFastPathStub.GetTimeOfDay or GuestFastPathStub.ProcessTimeMicroseconds)
		{
			// Needs neither the per-thread block nor the emitted TLS read.
			if (_clockStubTargets is null)
			{
				return false;
			}
		}
		else if (!_guestFastPathEnabled)
		{
			return false;
		}

		var code = AsInstalled(kind is GuestFastPathStub.ClockGettime or GuestFastPathStub.GetTimeOfDay or GuestFastPathStub.ProcessTimeMicroseconds
			? EmitGuestClockStub(kind, _clockStubTargets!.Value, fallbackTrampoline)
			: EmitGuestFastPathStub(kind, _fastPathBlockTlsIndex, fallbackTrampoline, GuestCopyWatchMap.Enabled ? GuestCopyWatchMap.CellAddress : 0,
				TranslatesGuestCode));
		var stubAllocationSize = FastPathStubAllocationSize;
		if (code.Count > stubAllocationSize)
		{
			ReportOversizedStub(nid, code.Count, stubAllocationSize);
			return false;
		}

		void* memory = VirtualAlloc(null, stubAllocationSize, 12288u, 64u);
		if (memory == null)
		{
			return false;
		}

		for (var i = 0; i < code.Count; i++)
		{
			((byte*)memory)[i] = code[i];
		}

		uint oldProtect = 0;
		if (!VirtualProtect(memory, stubAllocationSize, 32u, &oldProtect))
		{
			VirtualFree(memory, 0u, 32768u);
			return false;
		}

		FlushInstructionCache(GetCurrentProcess(), memory, (nuint)code.Count);
		address = (nint)memory;
		if (kind is GuestFastPathStub.MemoryCopy or GuestFastPathStub.MemorySet && CallReturnOffset(code) is not 0 and var requestReturn)
		{
			_copyReleaseReturns[(ulong)address + (ulong)requestReturn] = 0;
		}

		_importHandlerTrampolines.Add(address);
		_guestFastPathStubCount++;
		if (kind == GuestFastPathStub.ConstantZero)
		{
			_nativeConstantThunkCount++;
		}
		else if (kind is GuestFastPathStub.MemoryCopy or GuestFastPathStub.MemorySet)
		{
			GuestCopyWatchMap.PublishLocal();
		}

		return true;
	}

	internal const uint FastPathStubAllocationSize = 512;

	/// <summary>
	/// Emits one fast-path stub. The stubs obey the SysV ABI the guest calls
	/// them with: the answer goes in RAX, only RAX and the arithmetic flags are
	/// clobbered (both caller-saved across a call), and on the slow path every
	/// register - including the incoming RAX that carries the variadic vector
	/// count - is restored before jumping to the trampoline.
	/// </summary>
	/// <param name="copyWatchCell">The cell of <see cref="GuestCopyWatchMap"/>, or 0 for copies that test no map.</param>
	/// <param name="translated">Whether SharpEmu.Cpu.Translation runs the stub, not the CPU or Rosetta.</param>
	internal static List<byte> EmitGuestFastPathStub(
		GuestFastPathStub kind,
		uint blockTlsIndex,
		nint fallbackTrampoline,
		nint copyWatchCell = 0,
		bool translated = false)
	{
		if (kind is GuestFastPathStub.MemoryCopy or GuestFastPathStub.MemorySet)
		{
			var copy = kind == GuestFastPathStub.MemoryCopy
				? translated ? EmitGuestTranslatedMemoryCopyStub(fallbackTrampoline) : EmitGuestRosettaMemoryCopyStub(fallbackTrampoline)
				: translated ? EmitGuestTranslatedMemorySetStub(fallbackTrampoline) : EmitGuestRosettaMemorySetStub(fallbackTrampoline);
			return copyWatchCell == 0 ? copy
				: WithCopyWatchTest(copy, kind == GuestFastPathStub.MemorySet, fallbackTrampoline, copyWatchCell);
		}

		if (kind == GuestFastPathStub.ConstantZero)
		{
			// xor eax,eax / ret. The guest's incoming RAX carries the SysV
			// variadic vector count, which the managed export overwrote with the
			// result just the same, and only RAX and the flags change - both
			// caller-saved across a call.
			return [0x31, 0xC0, 0xC3];
		}

		var code = new List<byte>(48);
		var slowPathFixups = new List<int>();

		void Emit(params byte[] bytes) => code.AddRange(bytes);

		// Emits a short conditional branch to the slow path; 0x74 is JE, 0x73 is JAE.
		void EmitBranchToSlowPath(byte opcode)
		{
			Emit(opcode, 0x00); // rel8, patched once the slow-path offset is known
			slowPathFixups.Add(code.Count - 1);
		}

		void EmitJumpToSlowPath() => EmitBranchToSlowPath(0x74);

		// push rax: the guest's incoming RAX/AL must survive a slow-path bail.
		Emit(0x50);

		// mov rax, gs:[blockTlsIndex * 8] - the macOS pthread key array is the
		// gs-based thread specific data array, so a key read is a single load.
		Emit(0x65, 0x48, 0x8B, 0x04, 0x25);
		code.AddRange(BitConverter.GetBytes(checked(blockTlsIndex * 8u)));

		// test rax, rax / je slow: no block published on this host thread.
		Emit(0x48, 0x85, 0xC0);
		EmitJumpToSlowPath();

		switch (kind)
		{
			case GuestFastPathStub.PthreadSelf:
				// cmp qword [rax + SelfHandleOffset], 0 / je slow: no guest
				// thread bound here, and a host thread's pthread_self has to
				// reach the managed export for its scheduler registration.
				Emit(0x48, 0x83, 0x78, checked((byte)GuestFastPath.BlockSelfHandleOffset), 0x00);
				EmitJumpToSlowPath();
				// inc qword [rax + SelfHitsOffset]
				Emit(0x48, 0xFF, 0x40, checked((byte)GuestFastPath.BlockSelfHitsOffset));
				// mov rax, [rax + SelfHandleOffset]
				Emit(0x48, 0x8B, 0x40, checked((byte)GuestFastPath.BlockSelfHandleOffset));
				break;

			case GuestFastPathStub.PthreadGetthreadid:
				// cmp qword [rax + SelfHandleOffset], 0 / je slow: nothing bound here.
				Emit(0x48, 0x83, 0x78, checked((byte)GuestFastPath.BlockSelfHandleOffset), 0x00);
				EmitJumpToSlowPath();
				// cmp qword [rax + ThreadUniqueIdOffset], 0 / je slow: the export has not
				// answered for this handle yet (it publishes the id when it does).
				Emit(0x48, 0x83, 0x78, checked((byte)GuestFastPath.BlockThreadUniqueIdOffset), 0x00);
				EmitJumpToSlowPath();
				// mov rax, [rax + ThreadUniqueIdOffset]
				Emit(0x48, 0x8B, 0x40, checked((byte)GuestFastPath.BlockThreadUniqueIdOffset));
				break;

			case GuestFastPathStub.PthreadGetspecific:
				// cmp qword [rax + TlsValuesOffset], 0 / je slow: this thread
				// has no value table published.
				Emit(0x48, 0x83, 0x78, checked((byte)GuestFastPath.BlockTlsValuesOffset), 0x00);
				EmitJumpToSlowPath();
				// cmp rdi, TlsSlotCount / jae slow. An out-of-range or
				// sign-extended negative key is answered by the managed path,
				// which truncates it to int and consults the key registry.
				Emit(0x48, 0x81, 0xFF);
				code.AddRange(BitConverter.GetBytes(GuestFastPath.TlsSlotCount));
				EmitBranchToSlowPath(0x73);
				// inc qword [rax + GetspecificHitsOffset]
				Emit(0x48, 0xFF, 0x40, checked((byte)GuestFastPath.BlockGetspecificHitsOffset));
				// mov rax, [rax + TlsValuesOffset] / mov rax, [rax + rdi*8]
				Emit(0x48, 0x8B, 0x40, checked((byte)GuestFastPath.BlockTlsValuesOffset));
				Emit(0x48, 0x8B, 0x04, 0xF8);
				break;

			default:
				throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown fast-path stub kind.");
		}

		// add rsp, 8 (drop the saved RAX - the result replaces it) / ret
		Emit(0x48, 0x83, 0xC4, 0x08);
		Emit(0xC3);

		var slowPathOffset = code.Count;

		// pop rax / jmp qword [rip+0] - the absolute target follows the
		// instruction, so nothing else is clobbered on the way out.
		Emit(0x58);
		Emit(0xFF, 0x25, 0x00, 0x00, 0x00, 0x00);
		code.AddRange(BitConverter.GetBytes((long)fallbackTrampoline));

		foreach (var fixup in slowPathFixups)
		{
			var delta = slowPathOffset - (fixup + 1);
			if (delta is < 0 or > 127)
			{
				throw new InvalidOperationException("Fast-path stub slow-path branch is out of rel8 range.");
			}

			code[fixup] = (byte)delta;
		}

		return code;
	}

	/// <summary>
	/// Emits a clock stub. Each one checks, before touching anything, that the call is one it can
	/// answer exactly as the managed export does, and jumps to the import's trampoline otherwise.
	/// The answer is computed from the host clocks and written straight to the guest's timespec or
	/// timeval; RAX is 0 (success) and only caller-saved registers and the flags change.
	/// </summary>
	internal static List<byte> EmitGuestClockStub(GuestFastPathStub kind, ClockStubTargets targets, nint fallbackTrampoline)
	{
		var code = new List<byte>(160);
		var slowPathFixups = new List<int>();
		void Emit(params byte[] bytes) => code.AddRange(bytes);
		void EmitImm64(long value) => code.AddRange(BitConverter.GetBytes(value));
		// Conditional near branch (0F 8x rel32) to a label patched once its offset is known.
		void EmitBranch(byte shortOpcode, List<int> fixups)
		{
			Emit(0x0F, (byte)(shortOpcode + 0x10), 0, 0, 0, 0);
			fixups.Add(code.Count - 4);
		}

		void Patch(List<int> fixups)
		{
			foreach (var fixup in fixups)
			{
				var delta = BitConverter.GetBytes(code.Count - (fixup + 4));
				for (var i = 0; i < 4; i++)
				{
					code[fixup + i] = delta[i];
				}
			}
		}

		void EmitJump(List<int> fixups)
		{
			Emit(0xE9, 0, 0, 0, 0);                                          // jmp rel32
			fixups.Add(code.Count - 4);
		}

		// The guest clock's nanoseconds since process start in RAX, read the way
		// GuestClockHold.GuestStopwatchTicks reads them: the host counter minus the time the guest
		// clock was held, all under the hold's sequence. The caller has reserved [rsp] (8 bytes) and
		// aligned the stack for the call. While a hold is on, or while one begins or ends (odd or
		// changed sequence), the managed clock returns the frozen hold start minus the earlier holds:
		// the stub leaves that to the export (a branch to frameFixups, with the frame still on), so the
		// two never disagree. A negative result (holds that began before the process start counter)
		// is also the export's (a branch to slowPathFixups once the caller dropped its frame).
		void EmitGuestElapsedNanoseconds(List<int> frameFixups)
		{
			Emit(0x49, 0xBA); EmitImm64(targets.ClockHoldState);             // mov r10, imm64 (hold state)
			Emit(0x49, 0x8B, 0x42, (byte)GuestClockHold.NativeSequenceOffset); // mov rax, [r10+seq]
			Emit(0xA8, 0x01);                                                // test al, 1
			EmitBranch(0x75, frameFixups);                                   // jnz slow (a hold begins or ends)
			Emit(0x49, 0x83, 0x7A, (byte)GuestClockHold.NativePausedOffset, 0x00); // cmp qword [r10+paused], 0
			EmitBranch(0x75, frameFixups);                                   // jne slow (held)
			Emit(0x48, 0x89, 0x04, 0x24);                                    // mov [rsp], rax (sequence)
			Emit(0x48, 0xB8); EmitImm64(targets.MachAbsoluteTime);           // mov rax, imm64
			Emit(0xFF, 0xD0);                                                // call rax
			Emit(0x49, 0xBA); EmitImm64(targets.ClockHoldState);             // mov r10, imm64 (call clobbered it)
			Emit(0x49, 0x2B, 0x42, (byte)GuestClockHold.NativeHeldStopwatchOffset); // sub rax, [r10+held]
			Emit(0x48, 0x8B, 0x0C, 0x24);                                    // mov rcx, [rsp]
			Emit(0x49, 0x3B, 0x4A, (byte)GuestClockHold.NativeSequenceOffset); // cmp rcx, [r10+seq]
			EmitBranch(0x75, frameFixups);                                   // jne slow (a hold began or ended meanwhile)
			Emit(0x48, 0xB9); EmitImm64(targets.ProcessStartCounter);        // mov rcx, imm64
			Emit(0x48, 0x29, 0xC8);                                          // sub rax, rcx
		}

		// call clock_gettime(CLOCK_REALTIME, rsp) into a 16-byte scratch the caller already reserved.
		void EmitRealtimeIntoStack()
		{
			Emit(0x31, 0xFF);                                                // xor edi, edi
			Emit(0x48, 0x89, 0xE6);                                          // mov rsi, rsp
			Emit(0x48, 0xB8); EmitImm64(targets.ClockGettime);               // mov rax, imm64
			Emit(0xFF, 0xD0);                                                // call rax
		}

		var realtimeFixups = new List<int>();
		switch (kind)
		{
			case GuestFastPathStub.ClockGettime:
			{
				// rdi = clock id, rsi = timespec*. A null pointer, an id outside the realtime and
				// monotonic families, or one with high bits set is the managed export's business.
				Emit(0x48, 0x85, 0xF6);                                      // test rsi, rsi
				EmitBranch(0x74, slowPathFixups);                            // jz slow
				Emit(0x48, 0x83, 0xFF, 0x0C);                                // cmp rdi, 12
				EmitBranch(0x77, slowPathFixups);                            // ja slow
				Emit(0xB8, 0xB0, 0x19, 0x00, 0x00);                          // mov eax, 0x19B0 (monotonic ids 4 5 7 8 11 12)
				Emit(0x0F, 0xA3, 0xF8);                                      // bt eax, edi
				EmitBranch(0x73, realtimeFixups);                            // jnc not-monotonic
				var monotonicFrameFixups = new List<int>();
				// The arguments are kept for the export: the call clobbers rdi and rsi.
				Emit(0x56);                                                  // push rsi
				Emit(0x57);                                                  // push rdi
				Emit(0x48, 0x83, 0xEC, 0x08);                                // sub rsp, 8 (sequence slot; 16-aligned for the call)
				EmitGuestElapsedNanoseconds(monotonicFrameFixups);
				Emit(0x48, 0x83, 0xC4, 0x08);                                // add rsp, 8
				Emit(0x5F);                                                  // pop rdi
				Emit(0x5E);                                                  // pop rsi
				Emit(0x48, 0x85, 0xC0);                                      // test rax, rax
				EmitBranch(0x78, slowPathFixups);                            // js slow
				Emit(0x31, 0xD2);                                            // xor edx, edx
				Emit(0xB9, 0x00, 0xCA, 0x9A, 0x3B);                          // mov ecx, 1000000000
				Emit(0x48, 0xF7, 0xF1);                                      // div rcx -> rax = seconds, rdx = nanoseconds
				Emit(0x48, 0x89, 0x06);                                      // mov [rsi], rax
				Emit(0x48, 0x89, 0x56, 0x08);                                // mov [rsi+8], rdx
				Emit(0x31, 0xC0);                                            // xor eax, eax
				Emit(0xC3);                                                  // ret
				Patch(monotonicFrameFixups);
				Emit(0x48, 0x83, 0xC4, 0x08);                                // add rsp, 8
				Emit(0x5F);                                                  // pop rdi
				Emit(0x5E);                                                  // pop rsi
				EmitJump(slowPathFixups);                                    // jmp slow
				Patch(realtimeFixups);
				Emit(0xB8, 0x01, 0x06, 0x00, 0x00);                          // mov eax, 0x601 (realtime ids 0 9 10)
				Emit(0x0F, 0xA3, 0xF8);                                      // bt eax, edi
				EmitBranch(0x73, slowPathFixups);                            // jnc slow
				Emit(0x56);                                                  // push rsi
				Emit(0x48, 0x83, 0xEC, 0x10);                                // sub rsp, 16
				EmitRealtimeIntoStack();
				Emit(0x48, 0x8B, 0x04, 0x24);                                // mov rax, [rsp]
				Emit(0x48, 0x8B, 0x54, 0x24, 0x08);                          // mov rdx, [rsp+8]
				Emit(0x48, 0x83, 0xC4, 0x10);                                // add rsp, 16
				Emit(0x5E);                                                  // pop rsi
				Emit(0x48, 0x89, 0x06);                                      // mov [rsi], rax
				Emit(0x48, 0x89, 0x56, 0x08);                                // mov [rsi+8], rdx
				Emit(0x31, 0xC0);                                            // xor eax, eax
				Emit(0xC3);                                                  // ret
				break;
			}

			case GuestFastPathStub.GetTimeOfDay:
			{
				// rdi = timeval*, rsi = timezone*. Only the common (tv, NULL) call is answered here.
				Emit(0x48, 0x85, 0xFF);                                      // test rdi, rdi
				EmitBranch(0x74, slowPathFixups);                            // jz slow
				Emit(0x48, 0x85, 0xF6);                                      // test rsi, rsi
				EmitBranch(0x75, slowPathFixups);                            // jnz slow
				Emit(0x57);                                                  // push rdi
				Emit(0x48, 0x83, 0xEC, 0x10);                                // sub rsp, 16
				EmitRealtimeIntoStack();
				Emit(0x48, 0x8B, 0x44, 0x24, 0x08);                          // mov rax, [rsp+8] (nanoseconds)
				Emit(0x31, 0xD2);                                            // xor edx, edx
				Emit(0xB9, 0xE8, 0x03, 0x00, 0x00);                          // mov ecx, 1000
				Emit(0x48, 0xF7, 0xF1);                                      // div rcx -> rax = microseconds
				Emit(0x48, 0x89, 0xC2);                                      // mov rdx, rax
				Emit(0x48, 0x8B, 0x04, 0x24);                                // mov rax, [rsp] (seconds)
				Emit(0x48, 0x83, 0xC4, 0x10);                                // add rsp, 16
				Emit(0x5F);                                                  // pop rdi
				Emit(0x48, 0x89, 0x07);                                      // mov [rdi], rax
				Emit(0x48, 0x89, 0x57, 0x08);                                // mov [rdi+8], rdx
				Emit(0x31, 0xC0);                                            // xor eax, eax
				Emit(0xC3);                                                  // ret
				break;
			}

			case GuestFastPathStub.ProcessTimeMicroseconds:
			{
				var processFrameFixups = new List<int>();
				Emit(0x48, 0x83, 0xEC, 0x08);                                // sub rsp, 8 (sequence slot; 16-aligned for the call)
				EmitGuestElapsedNanoseconds(processFrameFixups);
				Emit(0x48, 0x83, 0xC4, 0x08);                                // add rsp, 8
				Emit(0x48, 0x85, 0xC0);                                      // test rax, rax
				EmitBranch(0x78, slowPathFixups);                            // js slow (the export clamps to 0)
				Emit(0x31, 0xD2);                                            // xor edx, edx
				Emit(0xB9, 0xE8, 0x03, 0x00, 0x00);                          // mov ecx, 1000
				Emit(0x48, 0xF7, 0xF1);                                      // div rcx
				Emit(0xC3);                                                  // ret
				Patch(processFrameFixups);
				Emit(0x48, 0x83, 0xC4, 0x08);                                // add rsp, 8
				EmitJump(slowPathFixups);                                    // jmp slow (held, or a hold began or ended)
				break;
			}

			default:
				throw new ArgumentOutOfRangeException(nameof(kind), kind, "Not a clock stub kind.");
		}

		Patch(slowPathFixups);
		// jmp qword [rip+0] with the absolute trampoline address after it.
		Emit(0xFF, 0x25, 0x00, 0x00, 0x00, 0x00);
		code.AddRange(BitConverter.GetBytes((long)fallbackTrampoline));
		return code;
	}

	/// <summary>
	/// memcpy/memmove(dst, src, n) as a forward 32-byte SSE loop (16-byte step, then
	/// <c>rep movsb</c> for the last 0-15 bytes), returning dst. Rosetta translates
	/// <c>rep movsb</c> to a byte-granular loop, which measured 10-40x slower than
	/// movdqu pairs for 256 B - 1 MiB. The libc export copies with memmove semantics, so a
	/// destination that starts inside the source (where a forward copy would read bytes it
	/// already overwrote) takes the managed path. Only RAX, RCX, RSI, RDI, XMM0, XMM1 and the
	/// flags change - all caller-saved - and the direction flag is clear on entry per the
	/// SysV ABI.
	/// </summary>
	internal static List<byte> EmitGuestRosettaMemoryCopyStub(nint fallbackTrampoline)
	{
		var code = new List<byte>(104);
		// mov rcx,rdi / sub rcx,rsi / cmp rcx,rdx / jb slow: dst - src < n (unsigned) is
		// exactly a destination in (src, src + n) or equal to src with a non-empty copy.
		code.AddRange([0x48, 0x89, 0xF9, 0x48, 0x29, 0xF1, 0x48, 0x39, 0xD1, 0x72, 0x00]);
		var slowPathFixup = code.Count - 1;
		code.AddRange([
			0x48, 0x89, 0xF8,                   // mov rax, rdi
			0x48, 0x89, 0xD1,                   // mov rcx, rdx
			0x48, 0x83, 0xF9, 0x20,             // cmp rcx, 32
			0x72, 0x24,                         // jb l16
			0xF3, 0x0F, 0x6F, 0x06,             // l32: movdqu xmm0, [rsi]
			0xF3, 0x0F, 0x6F, 0x4E, 0x10,       // movdqu xmm1, [rsi+16]
			0xF3, 0x0F, 0x7F, 0x07,             // movdqu [rdi], xmm0
			0xF3, 0x0F, 0x7F, 0x4F, 0x10,       // movdqu [rdi+16], xmm1
			0x48, 0x83, 0xC6, 0x20,             // add rsi, 32
			0x48, 0x83, 0xC7, 0x20,             // add rdi, 32
			0x48, 0x83, 0xE9, 0x20,             // sub rcx, 32
			0x48, 0x83, 0xF9, 0x20,             // cmp rcx, 32
			0x73, 0xDC,                         // jae l32
			0x48, 0x83, 0xF9, 0x10,             // l16: cmp rcx, 16
			0x72, 0x14,                         // jb tail
			0xF3, 0x0F, 0x6F, 0x06,             // movdqu xmm0, [rsi]
			0xF3, 0x0F, 0x7F, 0x07,             // movdqu [rdi], xmm0
			0x48, 0x83, 0xC6, 0x10,             // add rsi, 16
			0x48, 0x83, 0xC7, 0x10,             // add rdi, 16
			0x48, 0x83, 0xE9, 0x10,             // sub rcx, 16
			0xF3, 0xA4,                         // tail: rep movsb
			0xC3,                               // ret
		]);
		code[slowPathFixup] = checked((byte)(code.Count - (slowPathFixup + 1)));
		// jmp qword [rip+0] with the absolute trampoline address after it.
		code.AddRange([0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
		code.AddRange(BitConverter.GetBytes((long)fallbackTrampoline));
		return code;
	}

	/// <summary>
	/// memset(dst, value, n) as a 16-byte SSE store loop (then <c>rep stosb</c> for the last
	/// 0-15 bytes), returning dst. The managed export tolerates a null/low or non-canonical
	/// destination and clamps oversized clears that run off the mapped range, so those cases
	/// (dst below 0x10000, dst at or above 2^47, n above 1 MiB) take the managed path; so does
	/// everything while the write watch is armed (see <c>TryCreateGuestFastPathStub</c>).
	/// Changes only RAX, RCX, R8, XMM0 and the flags, all caller-saved.
	/// </summary>
	internal static List<byte> EmitGuestRosettaMemorySetStub(nint fallbackTrampoline)
	{
		var code = new List<byte>(112);
		var slowPathFixups = new List<int>();
		code.AddRange([0x48, 0x81, 0xFF, 0x00, 0x00, 0x01, 0x00]);                         // cmp rdi, 0x10000
		code.AddRange([0x72, 0x00]); slowPathFixups.Add(code.Count - 1);                   // jb slow
		code.AddRange([0x48, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00]);       // mov rax, 0x7FFFFFFFFFFF
		code.AddRange([0x48, 0x39, 0xC7]);                                                 // cmp rdi, rax
		code.AddRange([0x77, 0x00]); slowPathFixups.Add(code.Count - 1);                   // ja slow
		code.AddRange([0x48, 0x81, 0xFA, 0x00, 0x00, 0x10, 0x00]);                         // cmp rdx, 0x100000
		code.AddRange([0x77, 0x00]); slowPathFixups.Add(code.Count - 1);                   // ja slow
		code.AddRange([
			0x40, 0x0F, 0xB6, 0xC6,                                                         // movzx eax, sil
			0x48, 0xB9, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,                     // mov rcx, 0x0101010101010101
			0x48, 0x0F, 0xAF, 0xC1,                                                         // imul rax, rcx
			0x66, 0x48, 0x0F, 0x6E, 0xC0,                                                   // movq xmm0, rax
			0x66, 0x0F, 0x6C, 0xC0,                                                         // punpcklqdq xmm0, xmm0
			0x49, 0x89, 0xF8,                                                               // mov r8, rdi
			0x48, 0x89, 0xD1,                                                               // mov rcx, rdx
			0x48, 0x83, 0xF9, 0x10,                                                         // cmp rcx, 16
			0x72, 0x12,                                                                     // jb tail
			0xF3, 0x0F, 0x7F, 0x07,                                                         // l16: movdqu [rdi], xmm0
			0x48, 0x83, 0xC7, 0x10,                                                         // add rdi, 16
			0x48, 0x83, 0xE9, 0x10,                                                         // sub rcx, 16
			0x48, 0x83, 0xF9, 0x10,                                                         // cmp rcx, 16
			0x73, 0xEE,                                                                     // jae l16
			0xF3, 0xAA,                                                                     // tail: rep stosb (AL = value)
			0x4C, 0x89, 0xC0,                                                               // mov rax, r8
			0xC3,                                                                           // ret
		]);
		foreach (var fixup in slowPathFixups)
		{
			code[fixup] = checked((byte)(code.Count - (fixup + 1)));
		}

		code.AddRange([0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
		code.AddRange(BitConverter.GetBytes((long)fallbackTrampoline));
		return code;
	}

	/// <summary>
	/// memcpy/memmove for the emulator's own translator: the answers and the slow path of
	/// <see cref="EmitGuestRosettaMemoryCopyStub"/> around a <c>rep movsb</c>, which the translator turns into a loop of
	/// 32 bytes with one barrier before and one behind it. The SSE loop would have a barrier at every load and store.
	/// </summary>
	internal static List<byte> EmitGuestTranslatedMemoryCopyStub(nint fallbackTrampoline)
	{
		var a = new Assembler(64);
		var slow = a.CreateLabel();
		a.mov(rcx, rdi);
		a.sub(rcx, rsi);
		a.cmp(rcx, rdx);
		a.jb(slow);
		a.mov(rax, rdi);
		a.mov(rcx, rdx);
		a.rep.movsb();
		a.ret();
		a.Label(ref slow);
		EmitGuestStubFallback(a, fallbackTrampoline);
		return AssembleGuestStub(a);
	}

	/// <summary>memset for the emulator's own translator, as <see cref="EmitGuestRosettaMemorySetStub"/> otherwise.</summary>
	internal static List<byte> EmitGuestTranslatedMemorySetStub(nint fallbackTrampoline)
	{
		var a = new Assembler(64);
		var slow = a.CreateLabel();
		a.cmp(rdi, 0x10000);
		a.jb(slow);
		a.mov(rcx, 0x7FFF_FFFF_FFFFUL);
		a.cmp(rdi, rcx);
		a.ja(slow);
		a.cmp(rdx, 0x100000);
		a.ja(slow);
		a.mov(r8, rdi);
		a.movzx(eax, sil);
		a.mov(rcx, rdx);
		a.rep.stosb();
		a.mov(rax, r8);
		a.ret();
		a.Label(ref slow);
		EmitGuestStubFallback(a, fallbackTrampoline);
		return AssembleGuestStub(a);
	}
}
