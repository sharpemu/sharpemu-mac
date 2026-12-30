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

    /// <summary>The SGPRs an instruction writes whatever happens: not those of a relative or conditional move, and one
    /// register for a mask a vector instruction writes, which a 32-lane wave does not pair.</summary>
    public static UInt128 CertainWrites(Gen5ShaderInstruction instruction) =>
        instruction.Opcode.StartsWith("SMovrel", StringComparison.Ordinal) || instruction.Opcode.StartsWith("SCmov", StringComparison.Ordinal)
            ? 0 : Gen5LaneObservationAnalysis.ScalarWrites(instruction, singleWrites: true);

    private const uint M0 = 124;

    /// <summary>The bits of an SGPR pair.</summary>
    public static UInt128 Pair(uint register) => register < 127 ? new UInt128(0, 3) << (int)register : 0;

    /// <summary>For each instruction, the SGPRs whose value right after it may reach a use; null where a branch target is
    /// not known.</summary>
    /// <param name="uses">The SGPRs an instruction uses, of the uses that count.</param>
    /// <param name="atEntry">The SGPRs whose value at entry may reach a use.</param>
    /// <param name="kills">The SGPRs an instruction writes for certain, where a register wrongly taken as written would hide
    /// a use (<see cref="CertainWrites"/>); null takes every register it may write.</param>
    /// <param name="throughCopies">Whether an S_MOV_B32 uses its source only where its result may reach a use: a register saved
    /// around other work and never read again is not used.</param>
    public static UInt128[]? LiveAfter(
        IReadOnlyList<Gen5ShaderInstruction> instructions, Func<Gen5ShaderInstruction, UInt128> uses, out UInt128 atEntry,
        Func<Gen5ShaderInstruction, UInt128>? kills = null, bool throughCopies = false)
    {
        atEntry = 0;
        if (instructions.Count == 0 || Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return null;
        }

        var generated = new UInt128[instructions.Count];
        var killed = new UInt128[instructions.Count];
        var copied = new UInt128[instructions.Count];
        for (var index = 0; index < instructions.Count; index++)
        {
            generated[index] = uses(instructions[index]);
            copied[index] = throughCopies ? CopyTarget(instructions[index]) : 0;
            // A relative move writes one register of many: it ends no value for certain.
            killed[index] = kills is not null ? kills(instructions[index])
                : instructions[index].Opcode.StartsWith("SMovrel", StringComparison.Ordinal) ? 0 : Writes(instructions[index]);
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
                live = Before(live, generated[index], killed[index], copied[index]);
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

    /// <summary>The SGPRs whose value right before an instruction may reach a use, from those right after it: one step of
    /// <see cref="LiveAfter"/> with <see cref="CertainWrites"/> and through copies.</summary>
    public static UInt128 LiveBefore(Gen5ShaderInstruction instruction, UInt128 after, Func<Gen5ShaderInstruction, UInt128> uses) =>
        Before(after, uses(instruction), CertainWrites(instruction), CopyTarget(instruction));

    private static UInt128 Before(UInt128 after, UInt128 generated, UInt128 killed, UInt128 copied) =>
        (after & ~killed) | (copied != 0 && (after & copied) == 0 ? 0 : generated);

    /// <summary>The SGPR or M0 a plain copy writes; none for a write of EXEC or VCC, which others read unnamed.</summary>
    private static UInt128 CopyTarget(Gen5ShaderInstruction instruction) =>
        instruction is { Opcode: "SMovB32", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister, Value: < 106 or M0 } target] }
            ? UInt128.One << (int)target.Value : 0;
}
