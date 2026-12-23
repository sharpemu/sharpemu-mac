// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.Libs.Agc;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
	private const uint GuestStubAllocationSize = 1024;

	private const ulong GuestStubLowestAddress = 0x10000;

	private int _guestStubCount;

	private Func<string, nint, List<byte>?>? _modeGuestStubs;

	private bool TryCreateGuestStub(string nid, nint fallbackTrampoline, out nint address)
	{
		address = 0;
		if (fallbackTrampoline == 0 ||
			RuntimeInformation.ProcessArchitecture != Architecture.X64 ||
			_logAllImports ||
			!string.IsNullOrEmpty(_importFilter) ||
			GuestWriteWatch.Armed)
		{
			return false;
		}

		if (TryEmitGuestStub(nid, fallbackTrampoline, out var copyReturn) is not { } emitted)
		{
			return false;
		}

		var code = AsInstalled(emitted);
		if (code.Count > GuestStubAllocationSize)
		{
			ReportOversizedStub(nid, code.Count, GuestStubAllocationSize);
			return false;
		}

		void* memory = VirtualAlloc(null, GuestStubAllocationSize, 12288u, 64u);
		if (memory == null)
		{
			return false;
		}

		for (var index = 0; index < code.Count; index++)
		{
			((byte*)memory)[index] = code[index];
		}

		uint oldProtect = 0;
		if (!VirtualProtect(memory, GuestStubAllocationSize, 32u, &oldProtect))
		{
			VirtualFree(memory, 0u, 32768u);
			return false;
		}

		FlushInstructionCache(GetCurrentProcess(), memory, (nuint)code.Count);
		address = (nint)memory;
		if (copyReturn != 0) _copyReleaseReturns[(ulong)address + (ulong)copyReturn] = 0;
		_importHandlerTrampolines.Add(address);
		_guestStubCount++;
		return true;
	}

	private List<byte>? TryEmitGuestStub(string nid, nint fallbackTrampoline, out int copyReturn)
	{
		copyReturn = 0;
		if (_modeGuestStubs?.Invoke(nid, fallbackTrampoline) is { } modeStub)
		{
			return modeStub;
		}

		if (IsAgcStubImport(nid))
		{
			return !AgcExports.PacketStubsBlockedByTracing && IsAgcStubAllowed(nid, AgcPacketStubsEnabled, AgcPatchStubsEnabled, _moduleManager)
				? EmitGuestAgcStub(nid, fallbackTrampoline, _agcNativeWriterRecord)
				: null;
		}

		if (IsMemoryStubImport(nid))
		{
			if (!MemoryStubsEnabled) return null;
			if (!CopyReleasePrefixSupported) return EmitGuestMemoryStub(nid, fallbackTrampoline);
			return EmitCopyReleasePrefix(EmitGuestMemoryStub(nid, fallbackTrampoline), nid == MemsetStubNid,
				fallbackTrampoline, SharpEmu.HLE.GpuMemory.ReadOnlyPageMap.Address, out copyReturn);
		}

		if (IsMutexStubImport(nid))
		{
			return _mutexStubsReady ? EmitGuestMutexStub(nid, _guestFastPathTlsIndex, fallbackTrampoline, _guestStubTlsBlockLoad) : null;
		}

		if (IsThreadStubImport(nid))
		{
			return _threadStubsReady ? EmitGuestThreadStub(nid, _guestFastPathTlsIndex, fallbackTrampoline) : null;
		}

		if (IsQueryStubImport(nid))
		{
			return FastPathStubsEnabled ? TryEmitGuestQueryStub(nid, fallbackTrampoline) : null;
		}

		return null;
	}

	// Off on macOS, whose own stubs answer first and test GuestCopyWatchMap (WithCopyWatchTest). The prefix asks
	// ReadOnlyPageMap, which stays empty under the GPU process, and the copy it asks for (TryWriteProtected) writes the
	// backing alias without the ordinary-write admission and the single-copy restore a macOS backing needs.
	// The prefix also gives the offset of the instruction after its own call, which AsInstalled moves where it rewrites a stub.
	internal static bool CopyReleasePrefixSupported =>
		PlatformHas(DirectExecutionCapabilities.GuestCopyReleasePrefix) && !GuestAddressWindow.Enabled;

	private int _oversizedStubs;

	/// <summary>Stubs that were built and then left out because they do not fit into their allocation.</summary>
	internal int OversizedStubCount => Volatile.Read(ref _oversizedStubs);

	private void ReportOversizedStub(string nid, int size, nuint room)
	{
		Interlocked.Increment(ref _oversizedStubs);
		Console.Error.WriteLine(
			$"[LOADER][ERROR] The native stub of import {nid} takes {size} bytes and has room for {room}: it is left out, and every call goes through the emulator.");
	}

	// Where guest addresses can be ones the host blocks, a stub's accesses are rewritten like the guest's own.
	private static IReadOnlyList<byte> AsInstalled(IReadOnlyList<byte> code) =>
		GuestAddressWindow.Enabled ? EmittedStubLayout.WithRoomForJumps(code) : code;

	internal static List<byte> AssembleGuestStub(Assembler assembler)
	{
		var writer = new GuestStubCodeWriter();
		assembler.Assemble(writer, 0);
		return writer.Bytes;
	}

	internal static void EmitGuestStubFallback(Assembler assembler, nint fallbackTrampoline)
	{
		assembler.mov(r11, (ulong)fallbackTrampoline);
		assembler.jmp(r11);
	}

	internal static void EmitGuestUserPointerCheck(Assembler assembler, AssemblerRegister64 pointer, Label slow)
	{
		assembler.cmp(pointer, (int)GuestStubLowestAddress);
		assembler.jb(slow);
		assembler.mov(r11, pointer);
		assembler.shr(r11, 47);
		assembler.jnz(slow);
	}

	private sealed class GuestStubCodeWriter : CodeWriter
	{
		public readonly List<byte> Bytes = new(256);

		public override void WriteByte(byte value) => Bytes.Add(value);
	}
}
