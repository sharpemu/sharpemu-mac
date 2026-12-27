// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;

namespace SharpEmu.ShaderCompiler;

// Whether a decoded program can store to memory other programs see. Read from the instructions alone, so it holds for
// every state the program is drawn with and needs no translation.
public static class Gen5MemoryStores
{
    private static readonly ConditionalWeakTable<Gen5ShaderProgram, StrongBox<bool>> Known = new();

    // False only when no instruction can: a call or a jump to an address (its target is not part of the program) and
    // every data share instruction (global data share, append and consume, ordered counts) answer true.
    public static bool MayStore(Gen5ShaderProgram program) =>
        Known.GetValue(program, static program =>
        {
            foreach (var instruction in program.Instructions)
            {
                if (MayStore(instruction.Opcode))
                {
                    return new StrongBox<bool>(true);
                }
            }

            return new StrongBox<bool>(false);
        }).Value;

    internal static bool MayStore(string opcode)
    {
        // Scratch memory is the thread's own.
        if (opcode.StartsWith("Scratch", StringComparison.Ordinal))
        {
            return false;
        }

        return opcode.Contains("Store", StringComparison.Ordinal) ||
            opcode.Contains("Atomic", StringComparison.Ordinal) ||
            opcode.StartsWith("Ds", StringComparison.Ordinal) ||
            // A buffer instruction the decoder has no name for.
            opcode.StartsWith("MubufRaw", StringComparison.Ordinal) ||
            opcode is "SSwappcB64" or "SSetpcB64" or "SCallB64" or "SRfeB64";
    }
}
