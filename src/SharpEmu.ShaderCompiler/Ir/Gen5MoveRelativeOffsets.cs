// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.ShaderCompiler.Ir;

// The values M0 can hold at each V_MOVREL* instruction, when they follow from
// straight-line scalar code (bit-field extracts, masks, shifts, adds and multiplies by
// constants), or from V_READFIRSTLANE of a vector register that such code wrote in every
// lane the read sees (the waterfall loops compilers emit for a per-lane index). A backend that knows the
// few registers a relative move can reach selects among them with constant register
// numbers; a register file indexed at run time keeps the whole file out of hardware
// registers.
public static class Gen5MoveRelativeOffsets
{
    private const uint M0Register = 124;
    // A register number wraps at this many (Gen5MslTranslator.TryEmitMoveRelative).
    internal const uint VectorRegisterCount = 512;
    private const int MaxValues = 64;
    private const int MaxDepth = 8;

    // The deepest chain of the cascade idiom below: a compare picks one of two masks three times over.
    private const int MaxSelectDepth = 16;
    private const int MaxScanSteps = 4096;

    // What the search across joins may visit in one program: a pathological one stays unbounded instead of slow.
    private const int MaxSelectSteps = 1 << 22;

    // The SDWA selection of all 32 bits, for which sign extension and the unused-bits rule mean nothing.
    private const uint WholeDword = 6;

    // The program, the branches into each target pc, and whether a vector write at a pc reached every lane active at a
    // later pc (null: no vector register is resolved).
    private sealed record Flow(
        IReadOnlyList<Gen5ShaderInstruction> Instructions,
        Dictionary<uint, int> Targets,
        Dictionary<uint, List<int>> Branches,
        Func<uint, uint, bool>? WriteCoversRead,
        bool Selects,
        bool Compares)
    {
        public int MaxDepth => Selects ? MaxSelectDepth : Gen5MoveRelativeOffsets.MaxDepth;

        // The loops (head index, register) being checked; see IsLoopKeeping.
        public readonly HashSet<(int Head, uint Register)> Assumed = [];

        // The relative moves already analyzed in program order: their M0 values, or null when unbounded.
        public readonly Dictionary<int, uint[]?> Analyzed = [];

        // With Selects, the values of a vector register at an instruction, null when unbounded and while they are being
        // looked up (a register that depends on itself through a loop); and the instructions left to visit.
        public readonly Dictionary<(int Index, uint Register), uint[]?> Resolved = [];
        public int Budget = MaxSelectSteps;
    }

    // Maps the pc of every resolved relative move to its sorted M0 values; a move that
    // is missing from the map could not be bounded. writeCoversRead(write pc, read pc) tells
    // whether every lane active at the read was active at the write, so a vector write set
    // the register in each lane the read sees; without it, V_READFIRSTLANE stays unresolved.
    // selects also follows an index that vector code picks among constants. Compilers choose one of a few
    // records (a shadow cascade, say) by setting one bit per candidate that passes its test with V_CNDMASK and V_OR,
    // taking the lowest with V_FFBL and scaling it with V_LSHL_ADD: whatever the tests say, that is one of a few values.
    // compares also takes the bound of an index the program tested on the way: past S_CMP_LT_U32 s, 4 and a branch on SCC,
    // s is one of 0 to 3 where the comparison held, whatever it was loaded from.
    public static IReadOnlyDictionary<uint, uint[]> Analyze(
        Gen5ShaderProgram program,
        Func<uint, uint, bool>? writeCoversRead = null,
        bool selects = false,
        bool compares = false)
    {
        var result = new Dictionary<uint, uint[]>();
        var instructions = program.Instructions;
        var hasRelativeMove = false;
        foreach (var instruction in instructions)
        {
            if (IsBoundedRelativeMove(instruction.Opcode))
            {
                hasRelativeMove = true;
            }

            // A computed jump can land anywhere; no straight-line reasoning holds.
            if (instruction.Opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64")
            {
                return result;
            }
        }

        if (!hasRelativeMove)
        {
            return result;
        }

        // Branch target pc -> index of the single branch reaching it, or -1 when several
        // branches do.
        var targets = new Dictionary<uint, int>();
        var branches = new Dictionary<uint, List<int>>();
        for (var index = 0; index < instructions.Count; index++)
        {
            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(instructions[index], out var target))
            {
                targets[target] = targets.ContainsKey(target) ? -1 : index;
                if (!branches.TryGetValue(target, out var sources))
                {
                    branches[target] = sources = [];
                }

                sources.Add(index);
            }
        }

        var flow = new Flow(instructions, targets, branches, writeCoversRead, selects, compares);

        for (var index = 0; index < instructions.Count; index++)
        {
            if (!IsBoundedRelativeMove(instructions[index].Opcode))
            {
                continue;
            }

            var values = new HashSet<uint>();
            var bounded = TryResolveRegister(flow, index, M0Register, 0, values);
            flow.Analyzed[index] = bounded ? [.. values] : null;
            if (bounded)
            {
                var sorted = values.ToArray();
                Array.Sort(sorted);
                result[instructions[index].Pc] = sorted;
            }
        }

        return result;
    }

    private static bool IsBoundedRelativeMove(string opcode) =>
        opcode is "VMovrelsB32" or "VMovreldB32" or "VMovrelsdB32" or "VMovrelsd2B32";

    // The values the scalar register holds when the instruction at index executes.
    private static bool TryResolveRegister(
        Flow flow,
        int index,
        uint register,
        int depth,
        HashSet<uint> values)
    {
        if (depth > flow.MaxDepth)
        {
            return false;
        }

        var instructions = flow.Instructions;
        var targets = flow.Targets;
        var steps = 0;
        for (var at = index - 1; at >= 0; at--)
        {
            if (++steps > MaxScanSteps)
            {
                return false;
            }

            // A join: follow its one predecessor, or give up when two paths meet.
            if (targets.TryGetValue(instructions[at + 1].Pc, out var branch))
            {
                var fallsThrough = !Gen5IrBranchResolver.IsUnconditionalBranch(instructions[at]) &&
                    !Gen5IrBranchResolver.IsTerminator(instructions[at]);
                if (branch < 0 || fallsThrough)
                {
                    return false;
                }

                at = branch;
                if (TryBoundByCompare(flow, at, taken: true, register, values))
                {
                    return true;
                }

                continue;
            }

            var instruction = instructions[at];
            if (!Writes(instruction, register, out var exact))
            {
                if (TryBoundByCompare(flow, at, taken: false, register, values))
                {
                    return true;
                }

                continue;
            }

            return exact && TryEvaluate(flow, at, instruction, depth, values);
        }

        return false;
    }

    // The values below the bound an unsigned comparison with a constant gives the register, past the branch on SCC at index.
    // The comparison is in the same straight line, and nothing between them writes SCC or the register.
    private static bool TryBoundByCompare(Flow flow, int index, bool taken, uint register, HashSet<uint> values)
    {
        var instructions = flow.Instructions;
        if (!flow.Compares || instructions[index].Opcode is not ("SCbranchScc0" or "SCbranchScc1"))
        {
            return false;
        }

        var at = index;
        do
        {
            if (flow.Targets.ContainsKey(instructions[at].Pc) || at-- == 0 ||
                Gen5IrBranchResolver.Instance.TryGetBranchTarget(instructions[at], out _) || Writes(instructions[at], register, out _))
            {
                return false;
            }
        }
        while (!Gen5ReadOrderAnalysis.WritesScc(instructions[at]));

        if (instructions[at].Sources is not [var left, var right])
        {
            return false;
        }

        var tested = Gen5Operand.Scalar(register);
        var first = left == tested;
        if (!first && right != tested || !TryConstant(first ? right : left, out var constant))
        {
            return false;
        }

        var bound = (instructions[at].Opcode, first, holds: instructions[index].Opcode == "SCbranchScc1" == taken) switch
        {
            ("SCmpLtU32", true, true) or ("SCmpGeU32", true, false) or ("SCmpGtU32", false, true) or ("SCmpLeU32", false, false) => constant,
            ("SCmpLeU32", true, true) or ("SCmpGtU32", true, false) or ("SCmpGeU32", false, true) or ("SCmpLtU32", false, false) => constant + 1ul,
            _ => 0ul,
        };
        for (var value = 0u; value < bound && bound <= MaxValues; value++)
        {
            values.Add(value);
        }

        return bound is > 0 and <= MaxValues;
    }

    // exact: the instruction's only effect on the register is its listed destination.
    private static bool Writes(Gen5ShaderInstruction instruction, uint register, out bool exact)
    {
        exact = false;
        var wide = instruction.Opcode.StartsWith('S') &&
            (instruction.Opcode.EndsWith("B64", StringComparison.Ordinal) ||
             instruction.Opcode.EndsWith("U64", StringComparison.Ordinal) ||
             instruction.Opcode.EndsWith("I64", StringComparison.Ordinal));
        foreach (var destination in instruction.Destinations)
        {
            if (destination.Kind != Gen5OperandKind.ScalarRegister)
            {
                continue;
            }

            if (destination.Value == register)
            {
                exact = !wide && instruction.Destinations.Count == 1;
                return true;
            }

            if (wide && destination.Value + 1 == register)
            {
                return true;
            }
        }

        var scalarDestination = instruction.Control switch
        {
            Gen5Vop3Control control => control.ScalarDestination,
            Gen5SdwaControl control => control.ScalarDestination,
            _ => null,
        };
        if (scalarDestination is { } written && (written == register || written + 1 == register))
        {
            return true;
        }

        // Vector compares and carries write VCC or EXEC without listing them; on gfx10 a
        // V_CMPX writes EXEC only.
        if (instruction.Opcode.StartsWith("VCmpx", StringComparison.Ordinal))
        {
            return register is 126 or 127;
        }

        if (register is 106 or 107 &&
            instruction.Opcode.StartsWith('V') &&
            (instruction.Opcode.StartsWith("VCmp", StringComparison.Ordinal) ||
             instruction.Opcode.Contains("Co", StringComparison.Ordinal) ||
             instruction.Opcode.Contains("Div", StringComparison.Ordinal)))
        {
            return true;
        }

        // Relative scalar moves and loads write registers picked at run time.
        return instruction.Opcode.StartsWith("SMovrel", StringComparison.Ordinal);
    }

    private static bool TryEvaluate(
        Flow flow,
        int index,
        Gen5ShaderInstruction instruction,
        int depth,
        HashSet<uint> values)
    {
        var sources = instruction.Sources;
        switch (instruction.Opcode)
        {
            case "SMovB32" when sources.Count == 1:
                return TryResolveOperand(flow, index, sources[0], depth, values);
            case "VReadfirstlaneB32" when sources.Count == 1 && sources[0].Kind == Gen5OperandKind.VectorRegister:
                // Whichever lane is first, its value is one the register holds in every lane.
                return TryResolveVector(flow, index, sources[0].Value, depth + 1, values);
            case "SBfeU32" when sources.Count == 2 && TryConstant(sources[1], out var field):
            {
                var width = (int)((field >> 16) & 0x7F);
                if (width > 6)
                {
                    return false;
                }

                for (var value = 0u; value < 1u << width; value++)
                {
                    values.Add(value);
                }

                return true;
            }
            case "SAndB32" when sources.Count == 2:
            {
                if (!TryConstant(sources[1], out var mask) && !TryConstant(sources[0], out mask))
                {
                    return false;
                }

                if (mask >= MaxValues)
                {
                    return false;
                }

                for (var value = 0u; value <= mask; value++)
                {
                    if ((value & ~mask) == 0)
                    {
                        values.Add(value);
                    }
                }

                return true;
            }
            case "SLshlB32" when sources.Count == 2 && TryConstant(sources[1], out var shift):
                return TryCombine(flow, index, sources[0], depth, values, value => value << (int)(shift & 31));
            case "SMulI32" or "SAddU32" or "SAddI32" when sources.Count == 2:
            {
                var multiply = instruction.Opcode == "SMulI32";
                if (TryConstant(sources[1], out var right))
                {
                    return TryCombine(flow, index, sources[0], depth, values,
                        value => multiply ? value * right : value + right);
                }

                if (TryConstant(sources[0], out var left))
                {
                    return TryCombine(flow, index, sources[1], depth, values,
                        value => multiply ? value * left : value + left);
                }

                return false;
            }
            default:
                return false;
        }
    }

    // The values a vector register holds, in every lane that can run, when the instruction at index executes. The
    // nearest write must set every such lane (WriteCoversRead); a lane it skipped could keep an older value.
    private static bool TryResolveVector(Flow flow, int index, uint register, int depth, HashSet<uint> values)
    {
        // An answer found while a loop is assumed to keep a register (IsLoopKeeping) holds only under that assumption.
        if (!flow.Selects || flow.Assumed.Count != 0)
        {
            return TryResolveVectorCore(flow, index, register, depth, values);
        }

        if (!flow.Resolved.TryGetValue((index, register), out var known))
        {
            flow.Resolved[(index, register)] = null;
            var found = new HashSet<uint>();
            known = TryResolveVectorCore(flow, index, register, depth, found) ? [.. found] : null;
            flow.Resolved[(index, register)] = known;
        }

        values.UnionWith(known ?? []);
        return known is not null;
    }

    private static bool TryResolveVectorCore(Flow flow, int index, uint register, int depth, HashSet<uint> values)
    {
        if (flow.WriteCoversRead is not { } writeCoversRead || depth > flow.MaxDepth)
        {
            return false;
        }

        var instructions = flow.Instructions;
        var steps = 0;
        for (var at = index - 1; at >= 0; at--)
        {
            if (++steps > MaxScanSteps)
            {
                return false;
            }

            if (flow.Targets.TryGetValue(instructions[at + 1].Pc, out var branch))
            {
                var fallsThrough = !Gen5IrBranchResolver.IsUnconditionalBranch(instructions[at]) &&
                    !Gen5IrBranchResolver.IsTerminator(instructions[at]);
                if (branch >= 0 && !fallsThrough)
                {
                    at = branch;
                    continue;
                }

                if (!fallsThrough || !IsLoopKeeping(flow, at + 1, register, depth))
                {
                    return flow.Selects && TryResolveVectorAcrossJoin(flow, at + 1, index, register, depth, values);
                }
            }

            var instruction = instructions[at];
            if (!MayWriteVector(flow, at, register, depth))
            {
                continue;
            }

            return WritesVectorExactly(instruction, register, flow.Selects) && writeCoversRead(instruction.Pc, instructions[index].Pc) &&
                TryEvaluateVector(flow, at, instruction, depth, values);
        }

        return false;
    }

    // The same where paths meet at join: the register holds what the last write on one of them left, so its values are
    // those of every write some path reaches back to, each of which must set every lane the read sees. A path that
    // reaches the start of the program brings a value nothing bounds.
    private static bool TryResolveVectorAcrossJoin(Flow flow, int join, int index, uint register, int depth, HashSet<uint> values)
    {
        var instructions = flow.Instructions;
        var visited = new HashSet<int>();
        var pending = new Stack<int>();
        pending.Push(join);
        while (pending.TryPop(out var at))
        {
            // The register's value as the instruction at 'at' starts.
            while (visited.Add(at))
            {
                if (at == 0 || --flow.Budget < 0)
                {
                    return false;
                }

                if (flow.Branches.TryGetValue(instructions[at].Pc, out var sources))
                {
                    foreach (var source in sources)
                    {
                        pending.Push(source);
                    }
                }

                var previous = instructions[at - 1];
                if (Gen5IrBranchResolver.IsUnconditionalBranch(previous) || Gen5IrBranchResolver.IsTerminator(previous))
                {
                    break;
                }

                if (MayWriteVector(flow, at - 1, register, depth))
                {
                    if (!WritesVectorExactly(previous, register, flow.Selects) ||
                        !flow.WriteCoversRead!(previous.Pc, instructions[index].Pc) ||
                        !TryEvaluateVector(flow, at - 1, previous, depth, values))
                    {
                        return false;
                    }

                    break;
                }

                at--;
            }
        }

        return values.Count is > 0 and <= MaxValues;
    }

    // Whether the join at head is a loop that leaves the register alone: every branch into it comes back from a body
    // that does not write the register and that no branch from outside enters past the head. Its back edges then bring
    // the value the register had on entry, which the fall-through into the head carries.
    // While a loop is checked it is assumed to keep the register, so a relative write in its body whose M0 comes from
    // that register is bounded by the register's entry values. By induction over the iterations this holds: if the
    // register has an entry value at the head, the write misses it and the next iteration starts with the same value.
    private static bool IsLoopKeeping(Flow flow, int head, uint register, int depth)
    {
        if (!flow.Assumed.Add((head, register)))
        {
            return true;
        }

        try
        {
            return IsLoopKeepingCore(flow, head, register, depth);
        }
        finally
        {
            flow.Assumed.Remove((head, register));
        }
    }

    private static bool IsLoopKeepingCore(Flow flow, int head, uint register, int depth)
    {
        var instructions = flow.Instructions;
        var end = head;
        foreach (var source in flow.Branches[instructions[head].Pc])
        {
            if (source < head)
            {
                return false;
            }

            end = Math.Max(end, source);
        }

        for (var at = head; at <= end; at++)
        {
            if (MayWriteVector(flow, at, register, depth))
            {
                return false;
            }

            if (at > head && flow.Branches.TryGetValue(instructions[at].Pc, out var sources) &&
                sources.Any(source => source < head || source > end))
            {
                return false;
            }
        }

        return true;
    }

    // Conservative: any listed or data register that could start a write of up to 16 dwords covering the register,
    // and every relative move whose destination is picked at run time, unless its M0 values are known.
    private static bool MayWriteVector(Flow flow, int index, uint register, int depth)
    {
        var instruction = flow.Instructions[index];
        var opcode = instruction.Opcode;
        if (opcode is "VMovreldB32" or "VMovrelsdB32" && instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister } relative])
        {
            // A move analyzed earlier keeps its own answer; one not reached yet is resolved here.
            IEnumerable<uint>? offsets;
            if (flow.Analyzed.TryGetValue(index, out var analyzed))
            {
                offsets = analyzed;
            }
            else
            {
                var resolved = new HashSet<uint>();
                offsets = TryResolveRegister(flow, index, M0Register, depth + 1, resolved) ? resolved : null;
            }

            return offsets is null || offsets.Any(offset => ((relative.Value + offset) & (VectorRegisterCount - 1)) == register);
        }

        if (opcode.StartsWith("VMovrel", StringComparison.Ordinal) && opcode != "VMovrelsB32" ||
            opcode.Contains("Raw", StringComparison.Ordinal))
        {
            return true;
        }

        // An ALU result is one register, two for a 64-bit one and up to four for the multi-SAD ops; a memory result can
        // be up to 16.
        var width = instruction.Encoding is Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 or
            Gen5ShaderEncoding.Vop3p or Gen5ShaderEncoding.Vopc or Gen5ShaderEncoding.Vintrp
            ? opcode.Contains("sad", StringComparison.Ordinal) ? 4u : opcode.Contains("64", StringComparison.Ordinal) ? 2u : 1u
            : 16u;
        bool Covers(uint first) => register >= first && register - first < width;
        foreach (var destination in instruction.Destinations)
        {
            if (destination.Kind == Gen5OperandKind.VectorRegister && Covers(destination.Value))
            {
                return true;
            }
        }

        return instruction.Control switch
        {
            Gen5ImageControl image => Covers(image.VectorData),
            Gen5RayIntersectControl ray => Covers(ray.VectorData),
            Gen5BufferMemoryControl buffer => Covers(buffer.VectorData),
            _ => false,
        };
    }

    // A 32-bit write of the whole register and nothing else: no modifier, lane selection or partial update. An SDWA form
    // that selects whole dwords is one too (compilers use it to name a VOP2's mask register).
    private static bool WritesVectorExactly(Gen5ShaderInstruction instruction, uint register, bool wholeDwordSdwa)
    {
        var opcode = instruction.Opcode;
        return instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister } destination] &&
            destination.Value == register &&
            instruction.Encoding is Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 &&
            (instruction.Control is null or Gen5Vop3Control
            {
                AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0,
            } ||
             wholeDwordSdwa && instruction.Control is Gen5SdwaControl
            {
                DestinationSelect: WholeDword, Source0Select: WholeDword, Source1Select: WholeDword,
                AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false,
            }) &&
            !opcode.Contains("64", StringComparison.Ordinal) &&
            !opcode.Contains("16", StringComparison.Ordinal);
    }

    private static bool TryEvaluateVector(Flow flow, int index, Gen5ShaderInstruction instruction, int depth, HashSet<uint> values)
    {
        var sources = instruction.Sources;
        switch (instruction.Opcode)
        {
            case "VMovB32" when sources.Count == 1:
                return TryResolveLaneOperand(flow, index, sources[0], depth, values);
            case "VBfeU32" when sources.Count == 3 && TryConstant(sources[2], out var width):
            {
                // The field width is src2[4:0]; the result has no more bits than that.
                width &= 31;
                if (width > 6)
                {
                    return false;
                }

                for (var value = 0u; value < 1u << (int)width; value++)
                {
                    values.Add(value);
                }

                return true;
            }
            case "VAndB32" when sources.Count == 2:
            {
                if (!TryConstant(sources[0], out var mask) && !TryConstant(sources[1], out mask) || mask >= MaxValues)
                {
                    return false;
                }

                for (var value = 0u; value <= mask; value++)
                {
                    if ((value & ~mask) == 0)
                    {
                        values.Add(value);
                    }
                }

                return true;
            }
            case "VLshlrevB32" or "VLshrrevB32" when sources.Count == 2 && TryConstant(sources[0], out var shift):
            {
                var left = instruction.Opcode == "VLshlrevB32";
                return TryCombineLanes(flow, index, sources[1], depth, values,
                    value => left ? value << (int)(shift & 31) : value >> (int)(shift & 31));
            }
            case "VMulU32U24" or "VMulLoU32" or "VAddU32" when sources.Count == 2:
            {
                Func<uint, uint, uint> apply = instruction.Opcode switch
                {
                    "VMulU32U24" => static (a, b) => (a & 0xFFFFFF) * (b & 0xFFFFFF),
                    "VMulLoU32" => static (a, b) => a * b,
                    _ => static (a, b) => a + b,
                };
                if (TryConstant(sources[0], out var left))
                {
                    return TryCombineLanes(flow, index, sources[1], depth, values, value => apply(left, value));
                }

                if (TryConstant(sources[1], out var right))
                {
                    return TryCombineLanes(flow, index, sources[0], depth, values, value => apply(value, right));
                }

                return false;
            }
            case "VCndmaskB32" when flow.Selects && sources.Count is 2 or 3:
                // Either source, whichever way the lane's mask bit (VCC, or the third source) goes.
                return TryResolveLaneOperand(flow, index, sources[0], depth, values) &&
                    TryResolveLaneOperand(flow, index, sources[1], depth, values);
            case "VFfblB32" when flow.Selects && sources.Count == 1:
                return TryCombineLanes(flow, index, sources[0], depth, values,
                    static value => value == 0 ? uint.MaxValue : (uint)BitOperations.TrailingZeroCount(value));
            case "VOrB32" when flow.Selects && sources.Count == 2:
                return TryCombineLanes(flow, index, sources[0], sources[1], depth, values, static (a, b) => a | b);
            case "VLshlAddU32" when flow.Selects && sources.Count == 3 && TryConstant(sources[1], out var scale):
                return TryCombineLanes(flow, index, sources[0], sources[2], depth, values,
                    (a, b) => (a << (int)(scale & 31)) + b);
            default:
                return false;
        }
    }

    // Two operands: one register read twice has one value a lane, so its values pair up only with themselves.
    private static bool TryCombineLanes(
        Flow flow,
        int index,
        Gen5Operand first,
        Gen5Operand second,
        int depth,
        HashSet<uint> values,
        Func<uint, uint, uint> apply)
    {
        if (first == second)
        {
            return TryCombineLanes(flow, index, first, depth, values, value => apply(value, value));
        }

        var left = new HashSet<uint>();
        var right = new HashSet<uint>();
        if (!TryResolveLaneOperand(flow, index, first, depth, left) ||
            !TryResolveLaneOperand(flow, index, second, depth, right))
        {
            return false;
        }

        foreach (var a in left)
        {
            foreach (var b in right)
            {
                values.Add(unchecked(apply(a, b)));
            }
        }

        return values.Count <= MaxValues;
    }

    private static bool TryCombineLanes(Flow flow, int index, Gen5Operand operand, int depth, HashSet<uint> values, Func<uint, uint> apply)
    {
        var inputs = new HashSet<uint>();
        if (!TryResolveLaneOperand(flow, index, operand, depth, inputs))
        {
            return false;
        }

        foreach (var input in inputs)
        {
            values.Add(unchecked(apply(input)));
        }

        return values.Count <= MaxValues;
    }

    // A vector instruction's operand: a constant, a scalar register (the same in every lane) or a vector register.
    private static bool TryResolveLaneOperand(Flow flow, int index, Gen5Operand operand, int depth, HashSet<uint> values) =>
        operand.Kind == Gen5OperandKind.VectorRegister
            ? TryResolveVector(flow, index, operand.Value, depth + 1, values) && values.Count <= MaxValues
            : TryResolveOperand(flow, index, operand, depth, values);

    private static bool TryCombine(
        Flow flow,
        int index,
        Gen5Operand operand,
        int depth,
        HashSet<uint> values,
        Func<uint, uint> apply)
    {
        var inputs = new HashSet<uint>();
        if (!TryResolveOperand(flow, index, operand, depth, inputs))
        {
            return false;
        }

        foreach (var input in inputs)
        {
            values.Add(unchecked(apply(input)));
        }

        return values.Count <= MaxValues;
    }

    private static bool TryResolveOperand(
        Flow flow,
        int index,
        Gen5Operand operand,
        int depth,
        HashSet<uint> values)
    {
        if (TryConstant(operand, out var constant))
        {
            values.Add(constant);
            return true;
        }

        return operand.Kind == Gen5OperandKind.ScalarRegister &&
            TryResolveRegister(flow, index, operand.Value, depth + 1, values) &&
            values.Count <= MaxValues;
    }

    private static bool TryConstant(Gen5Operand operand, out uint value)
    {
        value = 0;
        return operand.Kind switch
        {
            Gen5OperandKind.LiteralConstant => (value = operand.Value) == operand.Value,
            Gen5OperandKind.EncodedConstant => Gen5InlineConstants.TryDecode(operand.Value, out value),
            _ => false,
        };
    }
}
