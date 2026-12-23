// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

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
	/// watched page under it jumps to the managed export, which reports the range to the GPU caches once and writes it
	/// through the backing; without it every watched page faults, and under the GPU process each fault is a signal and a
	/// blocking call. The test stands behind the stub, so a shorter copy pays one compare. It reads RDI and RDX, which both
	/// stubs take alike (destination, source or value, length), and changes only RAX, RCX, R8-R11 and the flags.
	/// </summary>
	internal static List<byte> WithCopyWatchTest(List<byte> stub, nint fallbackTrampoline, nint cell)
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
		a.shr(r9, 12);
		a.mov(r10, rdi);
		a.shr(r10, 12);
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
		a.Label(ref watched);
		EmitGuestStubFallback(a, fallbackTrampoline);
		return AssembleGuestStub(a);
	}
}
