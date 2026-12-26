// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Cpu.Native;

// The ranges a guest fault asks the write ring about when nobody named any (SHARPEMU_FAULT_DUMP): the memory operand of the
// faulting instruction and of the call that led to a bad address, the objects the registers point at, and those the top of
// the stack points at. A foreign word in a guest object is rarely in the first bytes a register window prints: one
// title called through a table 0x68A0 bytes into the object one register held.
public sealed unsafe partial class DirectExecutionBackend
{
	internal const ulong FaultRegisterRangeBytes = 0x8000;
	private const ulong FaultStackRangeBytes = 0x400;
	private const int FaultStackSlots = 64;

	/// <summary>
	/// The ranges for these registers. <paramref name="readBytes"/> reads code, <paramref name="readQword"/> a stack slot and
	/// says whether an address can be read at all.
	/// </summary>
	internal static List<(ulong Start, ulong Size, string Label)> FaultRingRanges(
		IReadOnlyDictionary<string, ulong> registers, Func<ulong, byte[], bool> readBytes, FaultQwordReader readQword)
	{
		var ranges = new List<(ulong Start, ulong Size, string Label)>();
		registers.TryGetValue("rip", out var rip);
		registers.TryGetValue("rsp", out var rsp);
		var code = new byte[16];
		if (rip != 0 && readBytes(rip, code))
		{
			AddOperand(Decode(code, 0, rip), $"operand of the instruction at 0x{rip:X}");
		}

		// The instruction before the return address on top of the stack, when it is a call: a bad target came from its operand.
		if (readQword(rsp, out var returnAddress) && returnAddress > 16)
		{
			var before = new byte[16];
			if (readBytes(returnAddress - (ulong)before.Length, before))
			{
				// Longest first, and every one that decodes: without its REX prefix the same bytes are a call through other
				// registers, and the byte before a call may only look like a prefix.
				for (var length = 8; length >= 2; length--)
				{
					var call = Decode(before, before.Length - length, returnAddress - (ulong)length);
					if (call.Length == length && call.FlowControl is FlowControl.IndirectCall)
					{
						AddOperand(call, $"operand of the call at 0x{returnAddress - (ulong)length:X}");
					}
				}
			}
		}

		foreach (var (name, value) in registers)
		{
			if (name is "rip" or "rsp" or "rbp" || !IsGuestObject(value))
			{
				continue;
			}

			Add((value & ~0xFFUL) - 0x100, FaultRegisterRangeBytes, name);
		}

		for (var slot = 0; slot < FaultStackSlots; slot++)
		{
			if (readQword(rsp + (ulong)(slot * 8), out var value) && IsGuestObject(value))
			{
				Add((value & ~0x3FUL) - 0x40, FaultStackRangeBytes, $"rsp+0x{slot * 8:X}");
			}
		}

		return ranges;

		static Instruction Decode(byte[] bytes, int offset, ulong address)
		{
			var decoder = Decoder.Create(64, new ByteArrayCodeReader(bytes, offset, bytes.Length - offset), address);
			decoder.Decode(out var instruction);
			return instruction;
		}

		void AddOperand(in Instruction instruction, string label)
		{
			for (var operand = 0; operand < instruction.OpCount; operand++)
			{
				if (instruction.GetOpKind(operand) != OpKind.Memory || instruction.MemorySegment is Register.FS or Register.GS)
				{
					continue;
				}

				var address = instruction.IsIPRelativeMemoryOperand
					? instruction.IPRelativeMemoryAddress
					: instruction.MemoryDisplacement64 + RegisterValue(instruction.MemoryBase) +
						(RegisterValue(instruction.MemoryIndex) * (ulong)instruction.MemoryIndexScale);
				if (address >= 0x10000 && readQword(address, out _))
				{
					ranges.Add((address & ~0x3FUL, 0x80, $"{label} = 0x{address:X}"));
				}

				return;
			}
		}

		ulong RegisterValue(Register register) =>
			register != Register.None && registers.TryGetValue(register.GetFullRegister().ToString(), out var value) ? value : 0;

		// Not the module's code and not a stack: memory the guest allocated or a module's data.
		bool IsGuestObject(ulong value) =>
			value >= 0x10000 && IsCanonicalUserAddress(value) && value < 0x6000_0000_0000UL &&
			!KernelMemoryCompatExports.IsExecutableForFault(value) && readQword(value, out _);

		// A range inside one already listed says nothing new.
		void Add(ulong start, ulong size, string label)
		{
			for (var index = 0; index < ranges.Count; index++)
			{
				var (known, knownSize, knownLabel) = ranges[index];
				if (start >= known && start + size <= known + knownSize)
				{
					ranges[index] = (known, knownSize, $"{knownLabel},{label}");
					return;
				}
			}

			ranges.Add((start, size, label));
		}
	}

	internal delegate bool FaultQwordReader(ulong address, out ulong value);

	// Asks the write ring (this process's and, in the split, the GPU process's) which host writes touched them.
	private void ReportFaultRingRanges(Dictionary<string, ulong> registers, List<(ulong Start, ulong Size, string Label)> ranges)
	{
		if (!GpuWriteRing.Enabled && !GpuWriteRing.HleEnabled)
		{
			return;
		}

		try
		{
			var own = FaultRingRanges(registers, (address, bytes) => TryReadGuestOrHostBytes(address, bytes), TryReadDiagnosticHostQword);
			foreach (var (start, size, label) in own)
			{
				Console.Error.WriteLine(
					$"[LOADER][INFO]   fault-ring range {label} [0x{start:X16}, 0x{start + size:X16}): {KernelMemoryCompatExports.DescribeMappingForFault(start + 0x100)}");
			}

			ranges.AddRange(own);
			Console.Error.Flush();
		}
		catch (Exception exception)
		{
			Console.Error.WriteLine($"[LOADER][WARN]   fault-ring ranges: {exception.Message}");
		}
	}
}
