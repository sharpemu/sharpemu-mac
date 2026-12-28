// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Collections.Generic;
using System.Numerics;
using Iced.Intel;
using SharpEmu.HLE.GpuMemory;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
	/// <summary>A shorter copy touches two pages at most, so the test would cost more than the faults it saves.</summary>
	internal const int CopyWatchMinimumBytes = 4096;

	/// <summary>
	/// A copy or fill stub with <see cref="GuestCopyWatchMap"/>'s test for destinations of a page or more. A copy with a
	/// watched page under it calls the managed export, which reports the range to the GPU caches once and writes it
	/// through the backing; without it every watched page faults, and under the GPU process each fault is a signal and a
	/// blocking call. The backing has none of the guest's page protection, so the call is a request the dispatch answers
	/// with the export only where the guest may make the copy itself (CopyRequestThroughExport). Any answer but the
	/// destination runs the stub, whose own access is then the guest's fault. The test stands behind the stub, so a shorter
	/// copy pays one compare. It reads RDI and RDX, which both stubs take alike (destination, source or value, length), and
	/// changes only RAX, RCX, R8-R11 and the flags.
	/// </summary>
	internal static List<byte> WithCopyWatchTest(List<byte> stub, bool fill, nint trampoline, nint cell)
	{
		var a = new Assembler(64);
		var test = a.CreateLabel();
		var ordinary = a.CreateLabel();
		var scan = a.CreateLabel();
		var nextWord = a.CreateLabel();
		var watched = a.CreateLabel();

		a.cmp(rdx, CopyWatchMinimumBytes);
		a.jae(test);
		a.Label(ref ordinary);
		a.db(stub.ToArray());

		a.Label(ref test);
		// The managed memcpy copies int.MaxValue bytes at most.
		a.cmp(rdx, int.MaxValue);
		a.ja(ordinary);
		a.mov(r8, (ulong)cell);
		a.mov(r8, __qword_ptr[r8]);
		a.test(r8, r8);
		a.jz(ordinary);
		// Both ends inside the tracked space: the map has a bit for every page tested, and the sum cannot wrap.
		a.lea(r9, __[rdi + rdx - 1]);
		a.mov(r10, r9);
		a.or(r10, rdi);
		a.shr(r10, (byte)BitOperations.Log2(TrackerLayout.SpaceBytes));
		a.jnz(ordinary);
		a.shr(r9, ReadOnlyPageMap.PageShift);
		a.mov(r10, rdi);
		a.shr(r10, ReadOnlyPageMap.PageShift);
		// R10 = the first page not tested yet, R9 = the last one.
		a.Label(ref scan);
		a.mov(r11, r10);
		a.shr(r11, 6);
		a.mov(rax, __qword_ptr[r8 + r11 * 8]);
		a.mov(ecx, r10d);
		a.shr(rax, cl);
		a.test(rax, rax);
		a.jz(nextWord);
		a.bsf(rax, rax);
		a.add(rax, r10);
		a.cmp(rax, r9);
		a.jbe(watched);
		a.Label(ref nextWord);
		a.or(r10, 63);
		a.inc(r10);
		a.cmp(r10, r9);
		a.jbe(scan);
		a.jmp(ordinary);
		// As in EmitCopyReleasePrefix: the trampoline returns with RDI, RSI and RDX as it was entered.
		a.Label(ref watched);
		a.sub(rsp, 8);
		a.mov(rcx, CopyReleaseRequest);
		a.mov(r8d, (int)(CopyRequestThroughExport | (fill ? CopyRequestFill : 0)));
		a.mov(r11, (ulong)trampoline);
		a.call(r11);
		a.add(rsp, 8);
		a.cmp(rax, rdi);
		a.jne(ordinary);
		a.ret();
		return AssembleGuestStub(a);
	}

	/// <summary>
	/// The offset of the instruction behind the stub's only call, or 0 when it has none: the return address that tells its
	/// request from a guest call. Read from the code as it is installed, which AsInstalled may have moved.
	/// </summary>
	internal static int CallReturnOffset(IReadOnlyList<byte> code)
	{
		var reader = new ByteArrayCodeReader([.. code]);
		var decoder = Decoder.Create(64, reader, 0);
		var found = 0;
		while (reader.CanReadByte)
		{
			decoder.Decode(out var instruction);
			if (instruction.IsIPRelativeMemoryOperand)
			{
				// jmp [rip+0]: the address it reads stands behind it.
				reader.Position += sizeof(ulong);
				decoder.IP += sizeof(ulong);
			}
			else if (instruction.Code == Code.Call_rm64)
			{
				if (found != 0)
				{
					throw new InvalidOperationException("An emitted stub with a request makes a second call.");
				}

				found = (int)instruction.NextIP;
			}
		}

		return found;
	}
}
