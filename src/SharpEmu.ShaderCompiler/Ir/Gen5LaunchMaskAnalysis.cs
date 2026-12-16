// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

// Whether a wave64 program's EXEC can only ever hold lanes that were active at launch: no EXEC write can turn on a lane
// the launch left off. A lane mask is "within the launch" when it is a subset of the launch EXEC. EXEC is within the
// launch at entry and, by induction, before every instruction while every EXEC write so far kept it there. Masks within
// the launch: EXEC; the constant 0; what a V_CMP wrote (inactive lanes write 0); what a saveexec saved; the AND of one
// within-launch mask with anything, a & ~b of a within-launch a, the OR, XOR or select of two within-launch masks, and
// moves of them. EXEC stays within the launch through V_CMPX, S_AND_SAVEEXEC and S_ANDN1_SAVEEXEC/WREXEC, S_OR/S_XOR/
// S_ANDN2 _SAVEEXEC/WREXEC of a within-launch source, and S_MOV/S_AND/S_ANDN2/S_OR/S_XOR/S_CSELECT writes of EXEC by
// the rules above: the ordinary if/else (s_and_saveexec, s_xor, s_or_saveexec), loop masks (s_andn2 exec, exec, vcc)
// and the restore of a saved EXEC. Anything else that writes EXEC (a constant or loaded mask, S_WQM, a 32-bit half,
// a lane read, a relative move, code this cannot follow) may widen it.
public static class Gen5LaunchMaskAnalysis
{
    private const uint ExecLow = 126;
    private const uint ZeroConstant = 128;

    public static bool ExecStaysWithinLaunch(Gen5ShaderProgram program)
    {
        var instructions = program.Instructions;
        if (instructions.Count == 0)
        {
            return true;
        }

        var indexByPc = new Dictionary<uint, int>(instructions.Count);
        for (var index = 0; index < instructions.Count; index++)
        {
            indexByPc[instructions[index].Pc] = index;
        }

        // Per instruction: reached, and the SGPRs (0..127) that hold a within-launch mask as it starts.
        var reached = new bool[instructions.Count];
        var within = new UInt128[instructions.Count];
        var queued = new bool[instructions.Count];
        var pending = new Queue<int>();
        reached[0] = true;
        pending.Enqueue(0);
        queued[0] = true;
        while (pending.TryDequeue(out var index))
        {
            queued[index] = false;
            var instruction = instructions[index];
            if (!TryTransfer(instruction, within[index], out var output))
            {
                return false;
            }

            if (Gen5IrBranchResolver.IsTerminator(instruction))
            {
                continue;
            }

            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(instruction, out var targetPc))
            {
                if (!indexByPc.TryGetValue(targetPc, out var target))
                {
                    return false;
                }

                Flow(target, output);
                if (Gen5IrBranchResolver.IsUnconditionalBranch(instruction))
                {
                    continue;
                }
            }

            if (index + 1 < instructions.Count)
            {
                Flow(index + 1, output);
            }
        }

        return true;

        void Flow(int successor, UInt128 output)
        {
            var merged = reached[successor] ? within[successor] & output : output;
            if (reached[successor] && merged == within[successor])
            {
                return;
            }

            reached[successor] = true;
            within[successor] = merged;
            if (!queued[successor])
            {
                queued[successor] = true;
                pending.Enqueue(successor);
            }
        }
    }

    // False when the instruction may write lanes outside the launch into EXEC.
    private static bool TryTransfer(Gen5ShaderInstruction instruction, UInt128 input, out UInt128 output)
    {
        output = 0;
        var opcode = instruction.Opcode;
        // Relative moves (S_MOVRELD_*, S_MOVRELSD_2_B32, as Gen5ExecFullAnalysis) write a register picked at run time, EXEC
        // included; the destination they list is only the base.
        if (opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64" || opcode.StartsWith("SMovrel", StringComparison.Ordinal))
        {
            return false;
        }

        var wide = Gen5ExecFullAnalysis.IsWide(opcode);
        var written = Gen5ExecFullAnalysis.WrittenScalars(instruction, wide, out var scalarDestination);
        var sources = instruction.Sources;
        bool Within(int source) => source < sources.Count && IsWithin(sources[source], input);
        var next = input & ~written;
        var writesExec = (written & (Gen5ExecFullAnalysis.Bit(ExecLow) | Gen5ExecFullAnalysis.Bit(ExecLow + 1))) != 0;
        if (opcode.StartsWith("VCmp", StringComparison.Ordinal))
        {
            // V_CMPX keeps only active lanes of EXEC; a V_CMP writes 0 for the inactive lanes of its mask.
            if (!opcode.StartsWith("VCmpx", StringComparison.Ordinal))
            {
                next |= written;
            }

            output = next & ~Pair(ExecLow);
            return true;
        }

        if (opcode.Contains("Saveexec", StringComparison.Ordinal) || opcode.Contains("Wrexec", StringComparison.Ordinal))
        {
            var keeps = opcode switch
            {
                "SAndSaveexecB64" or "SAndn1SaveexecB64" or "SAndn1WrexecB64" => true,
                "SOrSaveexecB64" or "SXorSaveexecB64" or "SAndn2SaveexecB64" or "SAndn2WrexecB64" => Within(0),
                _ => false,
            };
            if (!keeps)
            {
                return false;
            }

            // The destination receives EXEC from before a saveexec, the new EXEC after a wrexec: both within.
            if (instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister } saved, ..] && saved.Value + 1 < ExecLow)
            {
                next |= Pair(saved.Value);
            }

            output = next & ~Pair(ExecLow);
            return true;
        }

        var maskWrite = wide && scalarDestination is null && opcode switch
        {
            "SMovB64" when sources.Count == 1 => Within(0),
            "SAndB64" when sources.Count == 2 => Within(0) || Within(1),
            "SAndn2B64" when sources.Count == 2 => Within(0),
            "SOrB64" or "SXorB64" or "SCselectB64" when sources.Count == 2 => Within(0) && Within(1),
            _ => false,
        };
        if (writesExec)
        {
            if (!maskWrite || instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }])
            {
                return false;
            }
        }
        else if (maskWrite && instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister } destination] &&
                 destination.Value + 1 < ExecLow)
        {
            next |= Pair(destination.Value);
        }

        output = next & ~Pair(ExecLow);
        return true;
    }

    private static bool IsWithin(Gen5Operand operand, UInt128 within) =>
        operand.Kind switch
        {
            Gen5OperandKind.ScalarRegister when operand.Value == ExecLow => true,
            Gen5OperandKind.ScalarRegister when operand.Value + 1 < ExecLow => (within & Pair(operand.Value)) == Pair(operand.Value),
            Gen5OperandKind.EncodedConstant => operand.Value == ZeroConstant,
            Gen5OperandKind.LiteralConstant => operand.Value == 0,
            _ => false,
        };

    private static UInt128 Pair(uint register) => Gen5ExecFullAnalysis.Bit(register) | Gen5ExecFullAnalysis.Bit(register + 1);
}
