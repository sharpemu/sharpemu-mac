// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using Iced.Intel;
using SharpEmu.Libs.Agc;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
	/// <summary>
	/// sceAgcCbReleaseMem as guest code, under the constraints of <see cref="EmitGuestAgcPacketStub"/> (plain dword
	/// stores; only RAX, R10, R11 and the flags change). RDI = buffer, SIL = action, DX = cache control, CL =
	/// destination, R8B = cache policy, R9 = address, and on the stack above the return address the data selection,
	/// the data, the GDS offset and size, the interrupt and its context. It declines, with every register and the
	/// buffer as they came, for a null buffer, a destination, data selection or interrupt whose packet is not the
	/// arguments as they are (AgcExports.ReleaseMemStubMax*: GDS data, the interrupts that change or check the
	/// address, invalid values) and a buffer without room for the packet and its reserve.
	/// </summary>
	internal static List<byte> EmitGuestAgcReleaseMemStub(nint fallbackTrampoline, AgcNativeWriterRecord? writerRecord = null)
	{
		const int CursorUpOffset = 0x10;
		const int CursorDownOffset = 0x18;
		const int ReservedDwordsOffset = 0x30;
		const int DataSelection = 8;
		const int Data = 16;
		const int Interrupt = 40;
		const int InterruptContext = 48;
		var a = new Assembler(64);
		var slow = a.CreateLabel();

		a.test(rdi, rdi);
		a.jz(slow);
		a.cmp(cl, AgcExports.ReleaseMemStubMaxDestination);
		a.ja(slow);
		a.cmp(__byte_ptr[rsp + DataSelection], AgcExports.ReleaseMemStubMaxDataSelection);
		a.ja(slow);
		a.cmp(__byte_ptr[rsp + Interrupt], AgcExports.ReleaseMemStubMaxInterrupt);
		a.ja(slow);

		// The available dwords as AgcExports.GetRemainingCommandDwords computes them (EmitAgcAvailableDwords).
		a.mov(rax, __qword_ptr[rdi + CursorUpOffset]);
		a.mov(r10, __qword_ptr[rdi + CursorDownOffset]);
		a.sub(r10, rax);
		a.lea(r11, __[r10 + 3]);
		a.test(r10, r10);
		a.cmovs(r10, r11);
		a.sar(r10, 2);
		a.mov(r10d, r10d);
		a.mov(r11d, __dword_ptr[rdi + ReservedDwordsOffset]);
		a.add(r11, AgcExports.ReleaseMemPacketDwords);
		a.cmp(r10, r11);
		a.jb(slow);

		a.mov(__dword_ptr[rax], unchecked((int)AgcExports.ReleaseMemPacketHeader));
		a.movzx(r10d, r8b);
		a.shl(r10d, 8);
		a.movzx(r11d, sil);
		a.or(r10d, r11d);
		a.mov(__dword_ptr[rax + 4], r10d);
		a.movzx(r10d, __byte_ptr[rsp + Interrupt]);
		a.shl(r10d, 8);
		a.movzx(r11d, __byte_ptr[rsp + DataSelection]);
		a.or(r10d, r11d);
		a.shl(r10d, 16);
		a.movzx(r11d, dx);
		a.or(r10d, r11d);
		a.mov(__dword_ptr[rax + 8], r10d);
		a.mov(__dword_ptr[rax + 12], r9d);
		a.mov(r10, r9);
		a.shr(r10, 32);
		a.mov(__dword_ptr[rax + 16], r10d);
		a.mov(r10, __qword_ptr[rsp + Data]);
		a.mov(__dword_ptr[rax + 20], r10d);
		a.shr(r10, 32);
		a.mov(__dword_ptr[rax + 24], r10d);
		a.mov(r10d, __dword_ptr[rsp + InterruptContext]);
		a.and(r10d, unchecked((int)AgcExports.ReleaseMemInterruptContextMask));
		a.mov(__dword_ptr[rax + 28], r10d);
		a.lea(r11, __[rax + AgcExports.ReleaseMemPacketDwords * sizeof(uint)]);
		a.mov(__qword_ptr[rdi + CursorUpOffset], r11);
		EmitAgcNativeWriterRecord(a, writerRecord);
		a.ret();

		a.Label(ref slow);
		EmitGuestStubFallback(a, fallbackTrampoline);
		return AssembleGuestStub(a);
	}
}
