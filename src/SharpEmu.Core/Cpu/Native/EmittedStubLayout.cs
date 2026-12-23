// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Gives the memory accesses of the emulator's own stubs the length of a jump. The stubs take the guest's pointers and
/// follow them themselves, so where the host blocks a range of the guest's addresses they are access sites like the
/// guest's own code (DirectExecutionBackend.WindowAccess). A site shorter than a jump can only be rewritten where the
/// bytes behind it happen to point at free memory. For the guest's code that is luck; here it is ours to decide: the
/// mutex stubs' <c>mov rax, [rdi]</c> had none and faulted 200,000 times while one title loaded.
/// </summary>
internal static class EmittedStubLayout
{
    internal const int JumpBytes = 5;

    // CS: in 64-bit mode it changes no address, and in front of an instruction that does not branch it means nothing.
    private const byte IdlePrefix = 0x2E;

    // jmp [rip+0] and the address behind it.
    private const int FarJumpBytes = 14;

    // Where the code is decoded and encoded. It does not matter: a stub reaches outside itself by absolute addresses only.
    private const ulong Origin = 0x1_0000_0000;

    /// <summary>
    /// The same code with no memory access through a register shorter than <see cref="JumpBytes"/>. Code that has none
    /// comes back unchanged. The stack is not such an access, nor is thread-local storage.
    /// </summary>
    internal static byte[] WithRoomForJumps(IReadOnlyList<byte> code)
    {
        byte[] bytes = [.. code];
        var reader = new ByteArrayCodeReader(bytes);
        var decoder = Decoder.Create(64, reader, Origin);
        var instructions = new List<Instruction>();
        var changed = false;
        while (reader.CanReadByte)
        {
            var start = reader.Position;
            decoder.Decode(out var instruction);
            if (instruction.IsInvalid)
            {
                throw new InvalidOperationException($"An emitted stub does not decode at +0x{start:X}.");
            }

            if (instruction.IsIPRelativeMemoryOperand)
            {
                if (instruction.Code != Code.Jmp_rm64 || instruction.IPRelativeMemoryAddress != instruction.NextIP || start + FarJumpBytes > bytes.Length)
                {
                    throw new InvalidOperationException($"An emitted stub refers to itself at +0x{start:X}: {instruction}.");
                }

                var jump = Instruction.CreateDeclareByte(bytes, start, FarJumpBytes);
                jump.IP = instruction.IP;
                instructions.Add(jump);
                reader.Position = start + FarJumpBytes;
                decoder.IP = Origin + (ulong)reader.Position;
                continue;
            }

            if (instruction.Length < JumpBytes && AccessesThroughRegister(in instruction, out var implied))
            {
                changed = true;
                if (implied)
                {
                    // A string instruction has no operand bytes. What branches to it has to find the prefixes.
                    var prefixes = new byte[JumpBytes - instruction.Length];
                    prefixes.AsSpan().Fill(IdlePrefix);
                    var padding = Instruction.CreateDeclareByte(prefixes);
                    padding.IP = instruction.IP;
                    instruction.IP = 0;
                    instructions.Add(padding);
                }
                else
                {
                    instruction.MemoryDisplSize = 8; // what Iced calls a 32-bit displacement of a 64-bit address
                }
            }

            instructions.Add(instruction);
        }

        if (!changed)
        {
            return bytes;
        }

        var writer = new ByteWriter();
        if (!BlockEncoder.TryEncode(64, new InstructionBlock(writer, instructions, Origin), out var error, out _))
        {
            throw new InvalidOperationException("An emitted stub cannot be encoded again: " + error);
        }

        return [.. writer.Bytes];
    }

    /// <summary>Whether the instruction accesses memory at an address in a register other than RSP. implied: the
    /// register is not an operand but RSI or RDI, as for a string instruction.</summary>
    internal static bool AccessesThroughRegister(in Instruction instruction, out bool implied)
    {
        implied = false;
        if (instruction.Mnemonic is Mnemonic.Lea or Mnemonic.Nop || instruction.SegmentPrefix is Register.FS or Register.GS)
        {
            return false;
        }

        for (var operand = 0; operand < instruction.OpCount; operand++)
        {
            switch (instruction.GetOpKind(operand))
            {
                case OpKind.Memory:
                    return (instruction.MemoryBase.IsGPR64() && instruction.MemoryBase != Register.RSP) || instruction.MemoryIndex != Register.None;
                case OpKind.MemorySegRSI or OpKind.MemorySegRDI or OpKind.MemoryESRDI:
                    implied = true;
                    return true;
            }
        }

        return false;
    }

    private sealed class ByteWriter : CodeWriter
    {
        public List<byte> Bytes { get; } = [];

        public override void WriteByte(byte value) => Bytes.Add(value);
    }
}
