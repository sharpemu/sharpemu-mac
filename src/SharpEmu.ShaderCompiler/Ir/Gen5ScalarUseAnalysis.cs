// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// Where the value an SGPR holds may still reach one of the uses a caller names (the loads through a base address, say):
/// plain backward liveness over the program's control flow, counting only those uses.
/// </summary>
public static class Gen5ScalarUseAnalysis
{
    /// <summary>The SGPRs an instruction may write, a linked call's return address included, EXEC aside.</summary>
    public static UInt128 Writes(Gen5ShaderInstruction instruction)
    {
        var writes = Gen5LaneObservationAnalysis.ScalarWrites(instruction);
        return instruction.Control is ShaderCallEntryControl call ? writes | Pair(call.ReturnRegister) : writes;
    }

    /// <summary>The bits of an SGPR pair.</summary>
    public static UInt128 Pair(uint register) => register < 127 ? new UInt128(0, 3) << (int)register : 0;

    /// <summary>For each instruction, the SGPRs whose value right after it may reach a use; null where a branch target is
    /// not known.</summary>
    /// <param name="uses">The SGPRs an instruction uses, of the uses that count.</param>
    /// <param name="atEntry">The SGPRs whose value at entry may reach a use.</param>
    public static UInt128[]? LiveAfter(
        IReadOnlyList<Gen5ShaderInstruction> instructions, Func<Gen5ShaderInstruction, UInt128> uses, out UInt128 atEntry)
    {
        atEntry = 0;
        if (instructions.Count == 0 || Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return null;
        }

        var generated = new UInt128[instructions.Count];
        var killed = new UInt128[instructions.Count];
        for (var index = 0; index < instructions.Count; index++)
        {
            generated[index] = uses(instructions[index]);
            // A relative move writes one register of many: it ends no value for certain.
            killed[index] = instructions[index].Opcode.StartsWith("SMovrel", StringComparison.Ordinal) ? 0 : Writes(instructions[index]);
        }

        var after = new UInt128[instructions.Count];
        var before = new UInt128[instructions.Count];
        // Backward passes over the program in order: each settles every forward edge, so the count is the loop nesting.
        for (var changed = true; changed;)
        {
            changed = false;
            for (var index = instructions.Count - 1; index >= 0; index--)
            {
                UInt128 live = 0;
                foreach (var successor in successors[index])
                {
                    live |= before[successor];
                }

                after[index] = live;
                live = (live & ~killed[index]) | generated[index];
                if (live != before[index])
                {
                    before[index] = live;
                    changed = true;
                }
            }
        }

        atEntry = before[0];
        return after;
    }
}
