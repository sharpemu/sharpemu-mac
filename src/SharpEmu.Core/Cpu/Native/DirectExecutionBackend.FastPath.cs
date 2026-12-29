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

		/// <summary>
		/// scePthreadGetthreadid / pthread_getthreadid_np: the unique id the managed export published
		/// for the self handle bound to this host thread (GuestFastPath.BlockThreadUniqueIdOffset).
		/// </summary>
		PthreadGetthreadid,
	}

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

	internal static GuestFastPathStub ClassifyGuestFastPathStub(string nid) => nid switch
	{
		PthreadSelfNid or PosixPthreadSelfNid => GuestFastPathStub.PthreadSelf,
		PthreadGetspecificNid or PosixPthreadGetspecificNid => GuestFastPathStub.PthreadGetspecific,
		PthreadGetthreadidNid or PosixPthreadGetthreadidNid => GuestFastPathStub.PthreadGetthreadid,
		MemcpyNid or MemmoveNid => GuestFastPathStub.MemoryCopy,
		MemsetNid => GuestFastPathStub.MemorySet,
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
		else if (!_guestFastPathEnabled)
		{
			return false;
		}

		var code = EmitGuestFastPathStub(kind, _fastPathBlockTlsIndex, fallbackTrampoline,
			GuestCopyWatchMap.Enabled ? GuestCopyWatchMap.CellAddress : 0);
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
	internal static List<byte> EmitGuestFastPathStub(
		GuestFastPathStub kind,
		uint blockTlsIndex,
		nint fallbackTrampoline,
		nint copyWatchCell = 0)
	{
		if (kind is GuestFastPathStub.MemoryCopy or GuestFastPathStub.MemorySet)
		{
			var copy = kind == GuestFastPathStub.MemoryCopy
				? EmitGuestTranslatedMemoryCopyStub(fallbackTrampoline)
				: EmitGuestTranslatedMemorySetStub(fallbackTrampoline);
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
	/// memcpy/memmove(dst, src, n), returning dst, around a <c>rep movsb</c>, which SharpEmu.Cpu.Translation turns into a
	/// loop of 32 bytes with one barrier before and one behind it; an SSE loop would have a barrier at every load and store.
	/// The libc export copies with memmove semantics, so a destination that starts inside the source (where a forward copy
	/// would read bytes it already overwrote) takes the managed path. Changes only RAX, RCX, RSI, RDI and the flags, all
	/// caller-saved; the direction flag is clear on entry per the SysV ABI.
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

	/// <summary>
	/// memset(dst, value, n) as a <c>rep stosb</c>, returning dst. The managed export tolerates a null, low or
	/// non-canonical destination and clamps oversized clears that run off the mapped range, so those cases (dst below
	/// 0x10000, dst at or above 2^47, n above 1 MiB) take the managed path; so does everything while the write watch is
	/// armed (see <c>TryCreateGuestFastPathStub</c>). Changes only RAX, RCX, RDI, R8 and the flags, all caller-saved.
	/// </summary>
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
