// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Reads guest code. Returns how many bytes were copied; fewer than asked means the mapping ends.</summary>
public delegate int GuestCodeReader(ulong address, Span<byte> destination);

/// <summary>Decodes guest instructions. Keeps nothing, so any thread may use it.</summary>
internal sealed class GuestDecoder(GuestCodeReader reader, GuestRange stops)
{
    private const int LongestInstruction = 15;

    /// <summary>False means that no whole instruction is readable there. One that does not decode is invalid instead.</summary>
    public bool TryRead(ulong address, out Instruction instruction)
    {
        var bytes = new byte[LongestInstruction];
        var length = reader(address, bytes);
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(bytes, 0, length));
        decoder.IP = address;
        decoder.Decode(out instruction);
        return !instruction.IsInvalid || decoder.LastError != DecoderError.NoMoreBytes;
    }

    /// <summary>The instruction translated code just stopped at.</summary>
    public Instruction InstructionAt(ulong address) => TryRead(address, out var instruction)
        ? instruction
        : throw new InvalidOperationException($"The code at 0x{address:X} is gone while it is running.");

    /// <summary>The instruction for managed code at an address and those that follow without a gap.</summary>
    public Instruction[] ManagedRunAt(ulong address)
    {
        var run = new List<Instruction> { InstructionAt(address) };
        while (!stops.Contains(run[^1].NextIP) && TryRead(run[^1].NextIP, out var next) && ManagedCode.Supports(next))
        {
            run.Add(next);
        }

        return [.. run];
    }
}
