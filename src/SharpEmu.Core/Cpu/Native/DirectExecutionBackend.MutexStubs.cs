// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
	internal const string MutexLockStubNid = "9UK1vLZQft4";
	internal const string MutexUnlockStubNid = "tn3VlD0hG60";
	internal const string PosixMutexLockStubNid = "7H0iTOciTLo";
	internal const string PosixMutexUnlockStubNid = "2Z+PpY6CaJg";
	internal const uint WindowsTebTlsSlotsOffset = 0x1480;
	internal const uint WindowsTebTlsExpansionSlotsOffset = 0x1780;
	internal const uint WindowsTebTlsSlotCount = 64;
	internal const uint WindowsTlsMaximumSlots = 1088;

	private static readonly bool MutexStubsEnabled =
		!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_HLE_FAST_MUTEX"), "0", StringComparison.Ordinal);

	/// <summary>How emitted guest stubs load the calling thread's fast-path block from its TLS slot.</summary>
	internal enum GuestTlsBlockLoad
	{
		/// <summary>The thread block's TLS slot array (the Windows TEB at <c>gs:[0x1480]</c> and its expansion array);
		/// <see cref="DirectExecutionCapabilities.EmittedThreadBlockTlsSlots"/>.</summary>
		ThreadBlockSlots,

		/// <summary>A gs-indexed key array, one 8-byte slot per key at <c>gs:[key * 8]</c> (the Darwin pthread
		/// thread-specific data array); <see cref="DirectExecutionCapabilities.EmittedTlsFastPath"/>, the read the
		/// fast-path stubs in DirectExecutionBackend.FastPath.cs emit.</summary>
		GsIndexedKeys,
	}

	private uint _guestFastPathTlsIndex = uint.MaxValue;
	private GuestTlsBlockLoad _guestStubTlsBlockLoad;
	private bool _mutexStubsReady;
	private bool _threadStubsReady;

	internal static bool IsMutexStubImport(string nid) =>
		nid is MutexLockStubNid or MutexUnlockStubNid or PosixMutexLockStubNid or PosixMutexUnlockStubNid;

	private void ConfigureGuestStubs()
	{
		_mutexStubsReady = false;
		_threadStubsReady = false;
		ConfigureAgcNativeWriterRecord();
		// The stubs find the calling thread's fast-path block through a TLS slot: read from the thread block's slot
		// array, or from the gs-indexed key array the fast-path stubs in DirectExecutionBackend.FastPath.cs read.
		var capabilities = ExecutionPlatform.Capabilities;
		var threadBlockSlots = (capabilities & DirectExecutionCapabilities.EmittedThreadBlockTlsSlots) != 0;
		var gsIndexedKeys = !threadBlockSlots && (capabilities & DirectExecutionCapabilities.EmittedTlsFastPath) != 0;
		if ((!threadBlockSlots && !gsIndexedKeys) ||
			RuntimeInformation.ProcessArchitecture != Architecture.X64 ||
			_logAllImports ||
			!string.IsNullOrEmpty(_importFilter))
		{
			return;
		}

		var mutexStubs = MutexStubsEnabled && KernelPthreadCompatExports.NativeMutexStubsAllowed;
		// With the gs-indexed read, pthread_self, pthread_getspecific and pthread_getthreadid already have native
		// stubs (DirectExecutionBackend.FastPath.cs, installed first) on the same block, so only the mutex stubs come
		// from here.
		var threadStubs = threadBlockSlots && FastPathStubsEnabled && KernelPthreadCompatExports.NativeThreadStubsAllowed;
		if (!mutexStubs && !threadStubs)
		{
			return;
		}

		if (gsIndexedKeys)
		{
			// Share the slot ConfigureGuestFastPath armed GuestFastPath with: a block is published once per host
			// thread, and the owner handle the stubs compare is the one that block carries.
			if (!_guestFastPathEnabled || _fastPathBlockTlsIndex == uint.MaxValue)
			{
				Console.Error.WriteLine(
					"[LOADER][INFO] Native mutex stubs off: the HLE fast path that publishes their TLS block is off.");
				return;
			}

			_guestFastPathTlsIndex = _fastPathBlockTlsIndex;
			_guestStubTlsBlockLoad = GuestTlsBlockLoad.GsIndexedKeys;
			KernelPthreadCompatExports.EnableNativeMutexWords();
			_mutexStubsReady = true;
			Console.Error.WriteLine(
				$"[LOADER][INFO] Native mutex stubs enabled: TLS key {_guestFastPathTlsIndex} (gs-indexed; SHARPEMU_HLE_FAST_MUTEX=0 turns them off).");
			return;
		}

		_guestStubTlsBlockLoad = GuestTlsBlockLoad.ThreadBlockSlots;
		if (_guestFastPathTlsIndex == uint.MaxValue)
		{
			_guestFastPathTlsIndex = TlsAlloc();
		}

		if (_guestFastPathTlsIndex >= WindowsTlsMaximumSlots)
		{
			Console.Error.WriteLine("[LOADER][WARN] Native mutex and thread stubs disabled: no TLS slot for the guest fast-path block.");
			return;
		}

		var tlsIndex = _guestFastPathTlsIndex;
		GuestFastPath.Enable(block => TlsSetValue(tlsIndex, block));
		if (mutexStubs)
		{
			KernelPthreadCompatExports.EnableNativeMutexWords();
			_mutexStubsReady = true;
			Console.Error.WriteLine($"[LOADER][INFO] Native mutex stubs enabled: TLS slot {tlsIndex}.");
		}

		if (threadStubs)
		{
			_threadStubsReady = true;
			Console.Error.WriteLine($"[LOADER][INFO] Native pthread_self and pthread_getspecific stubs enabled: TLS slot {tlsIndex}.");
		}
	}

	internal static List<byte> EmitGuestMutexStub(
		string nid, uint blockTlsIndex, nint fallbackTrampoline, GuestTlsBlockLoad load = GuestTlsBlockLoad.ThreadBlockSlots) => nid switch
	{
		MutexLockStubNid or PosixMutexLockStubNid => EmitGuestMutexLockStub(blockTlsIndex, fallbackTrampoline, load),
		MutexUnlockStubNid or PosixMutexUnlockStubNid => EmitGuestMutexUnlockStub(blockTlsIndex, fallbackTrampoline, load),
		_ => throw new InvalidOperationException("The import has no mutex stub: " + nid),
	};

	internal static void EmitGuestFastPathBlockLoad(
		Assembler a, uint blockTlsIndex, Label slow, GuestTlsBlockLoad load = GuestTlsBlockLoad.ThreadBlockSlots)
	{
		if (load == GuestTlsBlockLoad.GsIndexedKeys)
		{
			// mov r10, gs:[key * 8]: the key array is the gs-based thread-specific data array, one load per read.
			a.db(0x65, 0x4C, 0x8B, 0x14, 0x25);
			a.dd(checked(blockTlsIndex * 8u));
			a.test(r10, r10);
			a.jz(slow);
			return;
		}

		if (blockTlsIndex >= WindowsTlsMaximumSlots)
		{
			throw new ArgumentOutOfRangeException(nameof(blockTlsIndex));
		}

		a.db(0x65, 0x4C, 0x8B, 0x14, 0x25);
		if (blockTlsIndex < WindowsTebTlsSlotCount)
		{
			a.dd(WindowsTebTlsSlotsOffset + blockTlsIndex * 8);
		}
		else
		{
			a.dd(WindowsTebTlsExpansionSlotsOffset);
			a.test(r10, r10);
			a.jz(slow);
			a.mov(r10, __qword_ptr[r10 + (int)((blockTlsIndex - WindowsTebTlsSlotCount) * 8)]);
		}

		a.test(r10, r10);
		a.jz(slow);
	}

	private static void EmitGuestMutexEntry(Assembler a, uint blockTlsIndex, Label slow, GuestTlsBlockLoad load)
	{
		if (load == GuestTlsBlockLoad.ThreadBlockSlots && blockTlsIndex >= WindowsTlsMaximumSlots)
		{
			throw new ArgumentOutOfRangeException(nameof(blockTlsIndex));
		}

		a.test(rdi, rdi);
		a.jz(slow);
		EmitGuestUserPointerCheck(a, rdi, slow);
		a.mov(rax, __qword_ptr[rdi]);
		EmitGuestUserPointerCheck(a, rax, slow);
		a.mov(r10, KernelPthreadCompatExports.NativeMutexMagic);
		a.cmp(__qword_ptr[rax + KernelPthreadCompatExports.NativeMutexMagicOffset], r10);
		a.jne(slow);
		EmitGuestFastPathBlockLoad(a, blockTlsIndex, slow, load);
		a.mov(r10, __qword_ptr[r10 + GuestFastPath.BlockOwnerHandleOffset]);
		a.test(r10, r10);
		a.jz(slow);
		a.mov(r11, rax);
	}

	internal static List<byte> EmitGuestMutexLockStub(
		uint blockTlsIndex, nint fallbackTrampoline, GuestTlsBlockLoad load = GuestTlsBlockLoad.ThreadBlockSlots)
	{
		var a = new Assembler(64);
		var slow = a.CreateLabel();
		EmitGuestMutexEntry(a, blockTlsIndex, slow, load);
		a.xor(eax, eax);
		a.@lock.cmpxchg(__qword_ptr[r11 + KernelPthreadCompatExports.NativeMutexOwnerOffset], r10);
		a.jne(slow);
		a.mov(__dword_ptr[r11 + KernelPthreadCompatExports.NativeMutexRecursionOffset], 1);
		a.xor(eax, eax);
		a.ret();

		a.Label(ref slow);
		EmitGuestStubFallback(a, fallbackTrampoline);
		return AssembleGuestStub(a);
	}

	internal static List<byte> EmitGuestMutexUnlockStub(
		uint blockTlsIndex, nint fallbackTrampoline, GuestTlsBlockLoad load = GuestTlsBlockLoad.ThreadBlockSlots)
	{
		var a = new Assembler(64);
		var slow = a.CreateLabel();
		var restore = a.CreateLabel();
		EmitGuestMutexEntry(a, blockTlsIndex, slow, load);
		a.cmp(__qword_ptr[r11 + KernelPthreadCompatExports.NativeMutexOwnerOffset], r10);
		a.jne(slow);
		a.cmp(__dword_ptr[r11 + KernelPthreadCompatExports.NativeMutexRecursionOffset], 1);
		a.jne(slow);
		a.mov(__dword_ptr[r11 + KernelPthreadCompatExports.NativeMutexRecursionOffset], 0);
		a.mov(rax, r10);
		a.xor(r10d, r10d);
		a.@lock.cmpxchg(__qword_ptr[r11 + KernelPthreadCompatExports.NativeMutexOwnerOffset], r10);
		a.jne(restore);
		a.xor(eax, eax);
		a.ret();

		a.Label(ref restore);
		a.mov(__dword_ptr[r11 + KernelPthreadCompatExports.NativeMutexRecursionOffset], 1);
		a.Label(ref slow);
		EmitGuestStubFallback(a, fallbackTrampoline);
		return AssembleGuestStub(a);
	}
}
