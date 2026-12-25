// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// The instructions of a 32-lane wave that start with at least one lane on. V_READFIRSTLANE_B32 reads the first lane EXEC
/// has on, so there it reads nothing a lane that is off holds; with EXEC zero it reads lane 0 all the same.
///
/// A forward must-analysis. EXEC is not zero after S_CBRANCH_EXECZ falls through and where S_CBRANCH_EXECNZ goes, after a
/// saved mask that was not zero is moved or ORed back, and in a whole-wave section. A waterfall loop goes round while
/// S_ANDN2 leaves lanes to do, so SCC is followed as well: the scalar mask operations set it when their result is not
/// zero, and the branch on it then tells about that mask and its copies, EXEC among them. The entry says nothing.
/// A compare is taken to write the one SGPR of its mask (Gen5ExecFullAnalysis singleMasks).
/// </summary>
internal static class Gen5ExecNonZeroAnalysis
{
    private const uint ExecLow = 126;

    // NonZero: the masks (an SGPR, EXEC as 126) that are not zero. Told: those that are not zero if SCC is 1.
    private readonly record struct State(bool Reached, UInt128 NonZero, UInt128 Told)
    {
        public static State Meet(State left, State right) =>
            !left.Reached ? right : !right.Reached ? left : new State(true, left.NonZero & right.NonZero, left.Told & right.Told);
    }

    /// <summary>One flag an instruction; null when the program has a branch that is not understood.</summary>
    public static bool[]? Analyze(IReadOnlyList<Gen5ShaderInstruction> instructions)
    {
        if (instructions.Count == 0)
        {
            return null;
        }

        var indexByPc = new Dictionary<uint, int>(instructions.Count);
        for (var index = 0; index < instructions.Count; index++)
        {
            if (instructions[index].Opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64")
            {
                return null;
            }

            indexByPc[instructions[index].Pc] = index;
        }

        var states = new State[instructions.Count];
        states[0] = new State(true, 0, 0);
        var pending = new Queue<int>();
        var queued = new bool[instructions.Count];
        pending.Enqueue(0);
        queued[0] = true;
        while (pending.TryDequeue(out var index))
        {
            queued[index] = false;
            var instruction = instructions[index];
            var output = Transfer(instruction, states[index]);
            if (Gen5IrBranchResolver.IsTerminator(instruction))
            {
                continue;
            }

            var next = output;
            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(instruction, out var targetPc))
            {
                if (!indexByPc.TryGetValue(targetPc, out var target))
                {
                    return null;
                }

                var taken = output;
                switch (instruction.Opcode)
                {
                    case "SCbranchExecz": next = With(output, Bit(ExecLow)); break;
                    case "SCbranchExecnz": taken = With(output, Bit(ExecLow)); break;
                    case "SCbranchScc1": taken = With(output, output.Told); break;
                    case "SCbranchScc0": next = With(output, output.Told); break;
                }

                Flow(target, taken);
                if (Gen5IrBranchResolver.IsUnconditionalBranch(instruction))
                {
                    continue;
                }
            }

            if (index + 1 < instructions.Count)
            {
                Flow(index + 1, next);
            }
        }

        return Array.ConvertAll(states, static state => state.Reached && (state.NonZero & Bit(ExecLow)) != 0);

        void Flow(int successor, State output)
        {
            var merged = State.Meet(states[successor], output);
            if (merged != states[successor])
            {
                states[successor] = merged;
                if (!queued[successor])
                {
                    queued[successor] = true;
                    pending.Enqueue(successor);
                }
            }
        }
    }

    private static State Transfer(Gen5ShaderInstruction instruction, State input)
    {
        var opcode = instruction.Opcode;
        if (opcode.StartsWith("SMovrel", StringComparison.Ordinal))
        {
            // Writes registers chosen at run time.
            return new State(true, 0, 0);
        }

        var written = Gen5ExecFullAnalysis.WrittenScalars(instruction, Gen5ExecFullAnalysis.IsWide(opcode), out _, singleMasks: true);
        var nonZero = input.NonZero & ~written;
        var told = input.Told & ~written;
        if (!opcode.StartsWith('S'))
        {
            return new State(true, nonZero, told);
        }

        if (!KeepsScc(opcode))
        {
            told = 0;
        }

        var sources = instruction.Sources;
        UInt128 destination = instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: <= ExecLow } single] ? Bit(single.Value) : 0;
        bool Holds(int source) => (input.NonZero & Of(sources[source])) != 0;
        switch (opcode)
        {
            case "SMovB32" when sources.Count == 1:
                nonZero |= Holds(0) || IsAllOnes(sources[0]) ? destination : 0;
                told |= (input.Told & Of(sources[0])) != 0 ? destination : 0;
                break;
            case "SOrB32" when sources.Count == 2:
                nonZero |= Holds(0) || Holds(1) ? destination : 0;
                told = destination;
                break;
            case "SAndB32" or "SAndn2B32" or "SXorB32" when sources.Count == 2:
                told = destination;
                break;
            case "SAndSaveexecB32" or "SAndn2SaveexecB32" or "SAndn1SaveexecB32" or "SXorSaveexecB32":
                // The destination takes EXEC from before; SCC tells whether the new EXEC is zero.
                nonZero |= (input.NonZero & Bit(ExecLow)) != 0 ? destination : 0;
                told = Bit(ExecLow);
                break;
            case "SOrSaveexecB32" or "SOrn2SaveexecB32" when sources.Count == 1:
                nonZero |= (input.NonZero & Bit(ExecLow)) != 0 ? destination | (opcode == "SOrSaveexecB32" ? Bit(ExecLow) : 0) : 0;
                nonZero |= Gen5ExecFullAnalysis.EntersWholeWave(instruction, wave32: true) || (opcode == "SOrSaveexecB32" && Holds(0)) ? Bit(ExecLow) : 0;
                told = Bit(ExecLow);
                break;
        }

        return new State(true, nonZero, told);
    }

    // The scalar opcodes a loop or an if has between a mask operation and the branch on its result that leave SCC alone.
    // Every other one counts as writing it.
    private static bool KeepsScc(string opcode) =>
        opcode is "SMovB32" or "SMovB64" or "SMovkI32" or "SWaitcnt" or "SNop" or "SInstPrefetch" or "SCselectB32" or "SCselectB64" or
            "SFF1I32B32" or "SMulI32" ||
        opcode.StartsWith("SCbranch", StringComparison.Ordinal) || opcode == "SBranch" ||
        opcode.StartsWith("SLoad", StringComparison.Ordinal) || opcode.StartsWith("SBufferLoad", StringComparison.Ordinal);

    private static State With(State state, UInt128 nonZero) => state with { NonZero = state.NonZero | nonZero };

    private static UInt128 Of(Gen5Operand operand) =>
        operand is { Kind: Gen5OperandKind.ScalarRegister, Value: <= ExecLow } ? Bit(operand.Value) : 0;

    // Inline constant 193 is -1.
    private static bool IsAllOnes(Gen5Operand operand) => operand is { Kind: Gen5OperandKind.EncodedConstant, Value: 193 };

    private static UInt128 Bit(uint register) => UInt128.One << (int)register;
}
