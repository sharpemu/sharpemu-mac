// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Collections.Generic;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Libs.Agc;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Where the AGC packet stubs that advance a cursor record their writer (AgcExports.NativeWriters.cs):
/// the table, and the host TLS slot holding the calling guest thread's TLS base, read as <paramref name="Load"/> describes.
/// </summary>
internal readonly record struct AgcNativeWriterRecord(nint Table, uint TlsKey, DirectExecutionBackend.GuestTlsBlockLoad Load);

public sealed unsafe partial class DirectExecutionBackend
{
	private AgcNativeWriterRecord? _agcNativeWriterRecord;

	// Run with ConfigureGuestStubs, before any AGC stub is emitted. The record needs the guest TLS base slot to be
	// readable from emitted code; where it is not, the stubs record nothing and a marker from another thread on a buffer
	// only they wrote is not refused (said once here).
	private void ConfigureAgcNativeWriterRecord()
	{
		_agcNativeWriterRecord = null;
		AgcExports.SetNativeWriterIdentity(null);
		if (!AgcExports.NativeWriterRecordEnabled || !AgcPacketStubsEnabled || _guestTlsBaseTlsIndex == uint.MaxValue)
		{
			return;
		}

		var capabilities = ExecutionPlatform.Capabilities;
		GuestTlsBlockLoad load;
		if ((capabilities & DirectExecutionCapabilities.EmittedThreadBlockTlsSlots) != 0 && _guestTlsBaseTlsIndex < WindowsTebTlsSlotCount)
		{
			load = GuestTlsBlockLoad.ThreadBlockSlots;
		}
		else if ((capabilities & DirectExecutionCapabilities.EmittedThreadBlockTlsSlots) == 0 &&
			(capabilities & DirectExecutionCapabilities.EmittedTlsFastPath) != 0)
		{
			load = GuestTlsBlockLoad.GsIndexedKeys;
		}
		else
		{
			Console.Error.WriteLine(
				"[LOADER][WARN] AGC packet stubs do not record their writer here (the guest TLS slot is not readable from emitted code): " +
				"a marker from another guest thread on a buffer only stubs wrote is not refused.");
			return;
		}

		var key = _guestTlsBaseTlsIndex;
		_agcNativeWriterRecord = new AgcNativeWriterRecord(AgcExports.NativeWriterTable, key, load);
		AgcExports.SetNativeWriterIdentity(() => (ulong)TlsGetValue(key));
	}

	/// <summary>
	/// The writer record a stub makes after its stores (AgcExports.NoteNativeWriter in x86-64): slot =
	/// table + ((rdi * multiplier) &gt;&gt; shift &lt;&lt; slot shift); [slot] = rdi; [slot+8] = the guest TLS base.
	/// Uses R10, R11 and the flags; nothing when <paramref name="record"/> is null.
	/// </summary>
	internal static void EmitAgcNativeWriterRecord(Assembler a, AgcNativeWriterRecord? record)
	{
		if (record is not { } r)
		{
			return;
		}

		a.mov(r11, unchecked((long)AgcExports.NativeWriterHashMultiplier));
		a.imul(r11, rdi);
		a.shr(r11, AgcExports.NativeWriterHashShift);
		a.shl(r11, AgcExports.NativeWriterSlotShift);
		a.mov(r10, (long)r.Table);
		a.add(r11, r10);
		// mov r10, gs:[disp32]: the guest TLS base from the host TLS slot.
		a.db(0x65, 0x4C, 0x8B, 0x14, 0x25);
		a.dd(r.Load == GuestTlsBlockLoad.GsIndexedKeys
			? checked(r.TlsKey * 8u)
			: r.TlsKey < WindowsTebTlsSlotCount
				? WindowsTebTlsSlotsOffset + r.TlsKey * 8u
				: throw new ArgumentOutOfRangeException(nameof(record)));
		a.mov(__qword_ptr[r11], rdi);
		a.mov(__qword_ptr[r11 + 8], r10);
	}

	private static void AppendAgcNativeWriterRecord(List<byte> code, AgcNativeWriterRecord? record)
	{
		if (record is null)
		{
			return;
		}

		var a = new Assembler(64);
		EmitAgcNativeWriterRecord(a, record);
		code.AddRange(AssembleGuestStub(a));
	}
}
