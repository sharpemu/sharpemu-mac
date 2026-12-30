// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

public enum Gen5WaveScanOperation : byte
{
    MaxU32,
    MinU32,
    MaxI32,
    MinI32,
    MaxF32,
    MinF32,
    Or,
    And,
    Xor,
    Add,
}

/// <summary>A reduction of a register over each half of a wave64, written as a scan of its rows.</summary>
/// <param name="StartPc">The first step (row_shr:1). The register holds every lane's operand before it.</param>
/// <param name="Vector">The scanned register.</param>
/// <param name="OwnOperandLast">Whether the rows of a half are combined with the reading lane's own row as the second
/// operand, the one a float minimum or maximum of two NaNs answers.</param>
/// <param name="RemovedPcs">The steps, the row exchange and the combine: nothing but <paramref name="Reads"/> sees what
/// they write.</param>
/// <param name="Reads">The V_READLANE_B32s of the result by PC: the half (0 or 1) each reads.</param>
public sealed record Gen5WaveScan(uint StartPc, uint Vector, Gen5WaveScanOperation Operation, bool OwnOperandLast,
    IReadOnlyList<uint> RemovedPcs, IReadOnlyDictionary<uint, uint> Reads);

/// <summary>
/// The wave reductions of a wave64 compute program. The guest has no instruction for the minimum of a register over the
/// wave, so its compiler scans the rows and reads the last lane of each half:
///     S_ORN2_SAVEEXEC_B64 vcc, exec          every lane on
///     V_CNDMASK_B32 v, identity, value       the lanes that were off take the identity
///     V_MIN_F32 v, v, v                      DPP row_shr:1, then 2, 4 and 8
///     V_PERMLANEX16_B32 t, v, -1, -1         lane 15 of the other row of the half
///     V_MIN_F32 v, v, t
///     S_MOV_B64 exec, vcc
///     V_READLANE_B32 s8, v, 31               the operation over lanes 0-31
///     V_READLANE_B32 s9, v, 63               and over lanes 32-63
/// with loads, other scans and whatever else the scheduler found between them.
///
/// Every lane is on from the first step to the combine, so lane 31 (63) holds the operation over whatever the register held
/// in lanes 0-31 (32-63) before the first step. Nothing has to be known about the V_CNDMASK: its mask and its identity
/// only decide what those lanes hold. A backend can compute the two values another way and leave the scan out, if
///   - the operation gives the same bits in any order (no float sum);
///   - nothing between the first step and the combine touches the two registers;
///   - no lane reads the scanned register or the exchanged one after the combine, on any path, before it is written again,
///     apart from the two lane reads themselves (<see cref="Gen5LaneObservationAnalysis.ReadLater"/>). A lane that was off
///     before the scan got the scan's value too, so it counts like any other.
/// All 64 lanes have to exist: the caller asks only for a wave that runs whole.
/// </summary>
public static class Gen5WaveScanAnalysis
{
    private const uint ExecLow = 126;
    private const int CompleteSteps = 4;

    private sealed class Chain(uint vector, Gen5WaveScanOperation operation, int start)
    {
        public readonly uint Vector = vector;
        public readonly Gen5WaveScanOperation Operation = operation;
        public readonly List<int> Steps = [start];
        public int Exchange = -1;
        public uint Exchanged;
        public int Combine = -1;
        public bool OwnOperandLast;
        public readonly Dictionary<int, uint> Reads = [];
    }

    /// <summary>The reductions of a wave64 program, in program order.</summary>
    /// <param name="blockStarts">The PCs a block of the backend starts at: a scan and its reads lie in one block.</param>
    /// <param name="entryFull">Whether the wave starts with every lane in EXEC.</param>
    /// <param name="exactLanes">Whether the backend reads no register an instruction does not name
    /// (<see cref="Gen5VectorObservationAnalysis.TryDescribeExact"/>).</param>
    /// <param name="refused">Told of each scan left as it is, by the PC of its first step, and why.</param>
    public static IReadOnlyList<Gen5WaveScan> Analyze(Gen5ShaderProgram program, IReadOnlySet<uint> blockStarts, bool entryFull,
        bool exactLanes, IReadOnlyDictionary<uint, uint[]>? relativeOffsets = null, Action<uint, string>? refused = null)
    {
        var instructions = program.Instructions;
        var reduced = new Gen5ShaderInstruction[instructions.Count];
        for (var index = 0; index < reduced.Length; index++)
        {
            reduced[index] = instructions[index];
        }

        var chains = new List<Chain>();
        for (var index = 0; index < instructions.Count; index++)
        {
            if (!SetsEveryLane(instructions, blockStarts, index, out var savesFromCopy))
            {
                continue;
            }

            if (savesFromCopy)
            {
                // The register holds EXEC, so this is the form the EXEC analyses know as the start of a whole-wave section.
                reduced[index] = instructions[index] with { Sources = [Gen5Operand.Scalar(ExecLow)] };
            }

            FindChains(instructions, blockStarts, index + 1, chains, refused);
        }

        if (chains.Count == 0)
        {
            return [];
        }

        // The program without the scans: what still reads their registers in it sees the scan. A chain that is refused
        // below keeps its instructions, but each of them reads only what the chain itself wrote.
        foreach (var chain in chains)
        {
            foreach (var index in Removed(chain).Skip(1))
            {
                reduced[index] = Nop(instructions[index]);
            }

            foreach (var index in chain.Reads.Keys)
            {
                reduced[index] = instructions[index] with
                {
                    Encoding = Gen5ShaderEncoding.Sop1, Opcode = "SMovB32", Sources = [Gen5Operand.Source(128)], Control = null,
                };
            }
        }

        var later = Gen5LaneObservationAnalysis.ReadLater(program with { Instructions = reduced }, [.. chains.Select(static chain => chain.Combine)],
            wave32: false, trackLaneSpills: true, exactLanes, relativeOffsets, entryFull);
        var scans = new List<Gen5WaveScan>();
        for (var at = 0; at < chains.Count; at++)
        {
            var chain = chains[at];
            var reason = later is null ? "the program's vector registers cannot be followed"
                : later[at].Contains(chain.Vector) ? $"v{chain.Vector} is read after the scan"
                : later[at].Contains(chain.Exchanged) ? $"v{chain.Exchanged} is read after the scan"
                : null;
            if (reason is not null)
            {
                refused?.Invoke(instructions[chain.Steps[0]].Pc, reason);
                continue;
            }

            scans.Add(new Gen5WaveScan(instructions[chain.Steps[0]].Pc, chain.Vector, chain.Operation, chain.OwnOperandLast,
                [.. Removed(chain).Select(index => instructions[index].Pc)],
                chain.Reads.ToDictionary(read => instructions[read.Key].Pc, static read => read.Value)));
        }

        scans.Sort(static (left, right) => left.StartPc.CompareTo(right.StartPc));
        return scans;
    }

    private static IEnumerable<int> Removed(Chain chain) => [.. chain.Steps, chain.Exchange, chain.Combine];

    private static Gen5ShaderInstruction Nop(Gen5ShaderInstruction instruction) =>
        new(instruction.Pc, Gen5ShaderEncoding.Sopp, "SNop", instruction.Words, [], [], null);

    // The complete scans of the whole-wave section that starts at index: it ends with the block or where EXEC is written.
    private static void FindChains(IReadOnlyList<Gen5ShaderInstruction> instructions, IReadOnlySet<uint> blockStarts, int start,
        List<Chain> found, Action<uint, string>? refused)
    {
        var open = new List<Chain>();
        void Drop(Chain chain, string reason)
        {
            open.Remove(chain);
            if (chain.Steps.Count == CompleteSteps)
            {
                refused?.Invoke(instructions[chain.Steps[0]].Pc, reason);
            }
        }

        for (var index = start; index < instructions.Count && !blockStarts.Contains(instructions[index].Pc); index++)
        {
            var instruction = instructions[index];
            if (!Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect) ||
                effect.Exec != Gen5VectorObservationAnalysis.ExecEffect.None || Gen5IrBranchResolver.Instance.IsBranch(instruction) ||
                WritesUnnamedScalars(instruction))
            {
                break;
            }

            var own = Advance(instruction, index, open);
            foreach (var chain in open.ToArray())
            {
                if (chain != own && (Touches(effect, chain.Vector) || (chain.Exchange >= 0 && Touches(effect, chain.Exchanged))))
                {
                    Drop(chain, $"{instruction.Opcode} at 0x{instruction.Pc:X4} touches the scan");
                }
            }

            if (own is not { Combine: >= 0 })
            {
                continue;
            }

            open.Remove(own);
            FindReads(instructions, blockStarts, own);
            if (own.Reads.Count == 0)
            {
                refused?.Invoke(instructions[own.Steps[0]].Pc, "no read of lane 31 or 63 in its block");
                continue;
            }

            found.Add(own);
        }

        foreach (var chain in open.ToArray())
        {
            Drop(chain, "the section ends before the rows of each half are combined");
        }
    }

    // The scan this instruction starts or carries on, or null.
    private static Chain? Advance(Gen5ShaderInstruction instruction, int index, List<Chain> open)
    {
        if (TryGetStep(instruction, out var vector, out var operation, out var shift))
        {
            if (shift == 1)
            {
                var chain = new Chain(vector, operation, index);
                open.Add(chain);
                return chain;
            }

            var carried = open.Find(chain => chain.Vector == vector && chain.Exchange < 0 && chain.Operation == operation &&
                chain.Steps.Count < CompleteSteps && shift == 1u << chain.Steps.Count);
            carried?.Steps.Add(index);
            return carried;
        }

        foreach (var chain in open)
        {
            if (chain.Steps.Count != CompleteSteps)
            {
                continue;
            }

            if (chain.Exchange < 0)
            {
                if (IsRowExchange(instruction, chain.Vector, out var exchanged))
                {
                    chain.Exchange = index;
                    chain.Exchanged = exchanged;
                    return chain;
                }
            }
            else if (IsCombine(instruction, chain, out var ownLast))
            {
                chain.Combine = index;
                chain.OwnOperandLast = ownLast;
                return chain;
            }
        }

        return null;
    }

    // V_READLANE_B32 of lanes 31 and 63 up to the next write of the register. Any other read is one the scan has to stay for.
    private static void FindReads(IReadOnlyList<Gen5ShaderInstruction> instructions, IReadOnlySet<uint> blockStarts, Chain chain)
    {
        for (var index = chain.Combine + 1; index < instructions.Count && !blockStarts.Contains(instructions[index].Pc); index++)
        {
            var instruction = instructions[index];
            if (!Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect) || Gen5IrBranchResolver.Instance.IsBranch(instruction) ||
                effect.Writes.Contains(chain.Vector))
            {
                return;
            }

            if (instruction is { Opcode: "VReadlaneB32", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister }], Sources: [var source, var select, ..] } &&
                source == Gen5Operand.Vector(chain.Vector) && TryGetConstant(select, out var lane) && (lane & 31) == 31)
            {
                chain.Reads.Add(index, (lane & 63) >> 5);
            }
        }
    }

    private static bool Touches(in Gen5VectorObservationAnalysis.Effect effect, uint register) =>
        effect.Reads.Contains(register) || effect.CrossReads.Contains(register) || effect.Writes.Contains(register);

    // <op> v, v, v with DPP row_shr:1, 2, 4 or 8, every row and bank, no modifier: a lane whose source is out of its row, which
    // BOUND_CTRL off leaves alone, keeps its value.
    private static bool TryGetStep(Gen5ShaderInstruction instruction, out uint vector, out Gen5WaveScanOperation operation, out uint shift)
    {
        vector = shift = 0;
        operation = default;
        if (instruction.Control is not Gen5DppControl { BoundControl: false, AbsoluteMask: 0, NegateMask: 0, BankMask: 15, RowMask: 15 } dpp ||
            dpp.Control is not (0x111 or 0x112 or 0x114 or 0x118) ||
            instruction.Encoding != Gen5ShaderEncoding.Vop2 ||
            !TryGetOperation(instruction.Opcode, out operation) ||
            instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } written] ||
            instruction.Sources is not [var left, var right] || left != written || right != written)
        {
            return false;
        }

        vector = written.Value;
        shift = dpp.Control & 15;
        return true;
    }

    // V_PERMLANEX16_B32 t, v, -1, -1. With every lane on neither FI nor BOUND_CTRL (OP_SEL bits 0 and 1) matters.
    private static bool IsRowExchange(Gen5ShaderInstruction instruction, uint vector, out uint exchanged)
    {
        exchanged = 0;
        if (instruction is not
            {
                Opcode: "VPermlanex16B32", Destinations: [{ Kind: Gen5OperandKind.VectorRegister } destination], Sources: [var source, var low, var high],
                Control: Gen5Vop3Control { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: < 4 },
            } ||
            source != Gen5Operand.Vector(vector) || destination == source ||
            !TryGetConstant(low, out var lowSelect) || lowSelect != uint.MaxValue ||
            !TryGetConstant(high, out var highSelect) || highSelect != uint.MaxValue)
        {
            return false;
        }

        exchanged = destination.Value;
        return true;
    }

    private static bool IsCombine(Gen5ShaderInstruction instruction, Chain chain, out bool ownLast)
    {
        var own = Gen5Operand.Vector(chain.Vector);
        var other = Gen5Operand.Vector(chain.Exchanged);
        ownLast = false;
        if (instruction is not { Encoding: Gen5ShaderEncoding.Vop2, Control: null, Destinations: [var destination], Sources: [var left, var right] } ||
            destination != own || !TryGetOperation(instruction.Opcode, out var operation) || operation != chain.Operation)
        {
            return false;
        }

        ownLast = right == own;
        return (left == own && right == other) || (left == other && right == own);
    }

    private static bool TryGetOperation(string opcode, out Gen5WaveScanOperation operation)
    {
        Gen5WaveScanOperation? known = opcode switch
        {
            "VMaxU32" => Gen5WaveScanOperation.MaxU32,
            "VMinU32" => Gen5WaveScanOperation.MinU32,
            "VMaxI32" => Gen5WaveScanOperation.MaxI32,
            "VMinI32" => Gen5WaveScanOperation.MinI32,
            "VMaxF32" => Gen5WaveScanOperation.MaxF32,
            "VMinF32" => Gen5WaveScanOperation.MinF32,
            "VOrB32" => Gen5WaveScanOperation.Or,
            "VAndB32" => Gen5WaveScanOperation.And,
            "VXorB32" => Gen5WaveScanOperation.Xor,
            // The two decoded names of the wrapping add without a carry.
            "VAddU32" or "VAddI32" => Gen5WaveScanOperation.Add,
            _ => null,
        };
        operation = known.GetValueOrDefault();
        return known is not null;
    }

    // Whether every lane of the wave is in EXEC after this instruction, whatever was before.
    private static bool SetsEveryLane(IReadOnlyList<Gen5ShaderInstruction> instructions, IReadOnlySet<uint> blockStarts, int index, out bool savesFromCopy)
    {
        savesFromCopy = false;
        var instruction = instructions[index];
        if (Gen5ExecFullAnalysis.EntersWholeWave(instruction, wave32: false))
        {
            return true;
        }

        if (instruction is { Opcode: "SMovB64", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }], Sources: [{ Kind: Gen5OperandKind.EncodedConstant, Value: 193 }] })
        {
            return true;
        }

        return savesFromCopy = instruction is { Opcode: "SOrn2SaveexecB64", Sources: [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } source] } &&
            HoldsExec(instructions, blockStarts, index, source.Value);
    }

    // Whether the SGPR pair holds EXEC when the instruction at index runs: S_MOV_B64 exec, pair is the last write of
    // EXEC in the block before it, and nothing wrote the pair since.
    private static bool HoldsExec(IReadOnlyList<Gen5ShaderInstruction> instructions, IReadOnlySet<uint> blockStarts, int index, uint pair)
    {
        for (var at = index; at > 0 && !blockStarts.Contains(instructions[at].Pc);)
        {
            var instruction = instructions[--at];
            if (instruction is { Opcode: "SMovB64", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }], Sources: [{ Kind: Gen5OperandKind.ScalarRegister } source] } &&
                source.Value == pair)
            {
                return true;
            }

            if (Gen5IrBranchResolver.Instance.IsBranch(instruction) || !Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect) ||
                effect.Exec != Gen5VectorObservationAnalysis.ExecEffect.None || WritesPair(instruction, pair))
            {
                return false;
            }
        }

        return false;
    }

    private static bool WritesPair(Gen5ShaderInstruction instruction, uint pair) =>
        WritesUnnamedScalars(instruction) || (Gen5LaneObservationAnalysis.ScalarWrites(instruction) & ((UInt128)3 << (int)pair)) != 0;

    // A relative scalar move or a linked call can write any scalar register, EXEC included.
    private static bool WritesUnnamedScalars(Gen5ShaderInstruction instruction) =>
        instruction.Opcode.StartsWith("SMovrel", StringComparison.Ordinal) ||
        instruction.Control is ShaderCallEntryControl or ShaderCallMatchControl or ShaderCallGroupControl or ShaderCallFaultControl;

    private static bool TryGetConstant(Gen5Operand operand, out uint value)
    {
        value = operand.Value;
        return operand.Kind == Gen5OperandKind.LiteralConstant ||
            (operand.Kind == Gen5OperandKind.EncodedConstant && Gen5InlineConstants.TryDecode(operand.Value, out value));
    }
}
