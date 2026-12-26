// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// Which saved lane masks are provably subsets of EXEC before each instruction: every lane such a mask holds
/// is running there. <see cref="Gen5LaneObservationAnalysis"/> bounds the lanes that may read a register's old
/// value by the mask whose restore wakes them; where that mask is covered by EXEC, no such lane is off.
///
/// Forward over the program it keeps the subset relation between the masks EXEC is restored from and EXEC
/// itself: a copy has its source's relations, an AND lies in both operands and holds what lies in both, an OR
/// holds what lies in either, a narrowing of EXEC keeps EXEC inside whatever held it but holds nothing it held.
/// Paths meet by intersection. So after "s14 = EXEC; ...narrow...; EXEC = s14" at the head of a loop, s14 is
/// covered until the next narrowing, whatever the loop does below it.
/// </summary>
internal sealed class Gen5ExecCoverAnalysis
{
    private const uint ExecLow = 126;
    private const int MaxMasks = 62;

    // state[i] has bit j set when mask i is a subset of mask j; EXEC is index _exec. Null: not reached.
    private readonly ulong[]?[] _states;
    private readonly Dictionary<uint, int> _masks;
    private readonly int _exec;

    // A mask is one SGPR (a 32-lane wave), so a write of the next one leaves it alone.
    private readonly bool _singleMasks;

    // A compare writes no more than that one either (Gen5ExecFullAnalysis singleMasks).
    private readonly bool _singleWrites;

    private Gen5ExecCoverAnalysis(ulong[]?[] states, Dictionary<uint, int> masks, bool singleMasks, bool singleWrites)
    {
        _singleMasks = singleMasks;
        _singleWrites = singleWrites;
        _states = states;
        _masks = masks;
        _exec = masks.Count;
    }

    /// <summary>Whether every lane set in the mask at <paramref name="sgpr"/> is set in EXEC before the
    /// instruction at <paramref name="index"/>.</summary>
    public bool Covers(int index, uint sgpr) =>
        _states[index] is { } state && _masks.TryGetValue(sgpr, out var mask) && ((state[mask] >> _exec) & 1) != 0;

    /// <summary>Null when the program restores EXEC from no mask, or from more than the relation holds.</summary>
    public static Gen5ExecCoverAnalysis? Analyze(IReadOnlyList<Gen5ShaderInstruction> instructions, int[][] successors, bool wave32,
        bool singleMasks = false, bool singleWrites = false)
    {
        var masks = RestoredMasks(instructions, wave32, singleMasks);
        if (masks.Count is 0 or > MaxMasks)
        {
            return null;
        }

        var analysis = new Gen5ExecCoverAnalysis(new ulong[instructions.Count][], masks, singleMasks, singleWrites);
        var entry = new ulong[masks.Count + 1];
        for (var index = 0; index < entry.Length; index++)
        {
            entry[index] = 1ul << index;
        }

        analysis._states[0] = entry;
        var work = new Queue<int>();
        var queued = new bool[instructions.Count];
        work.Enqueue(0);
        queued[0] = true;
        while (work.TryDequeue(out var index))
        {
            queued[index] = false;
            var after = analysis.Step(instructions[index], analysis._states[index]!, wave32);
            foreach (var successor in successors[index])
            {
                var known = analysis._states[successor];
                var met = known is null ? after : Meet(known, after);
                if (ReferenceEquals(met, known))
                {
                    continue;
                }

                analysis._states[successor] = met;
                if (!queued[successor])
                {
                    queued[successor] = true;
                    work.Enqueue(successor);
                }
            }
        }

        return analysis;
    }

    // The masks EXEC is written from, and those their values are made of.
    private static Dictionary<uint, int> RestoredMasks(IReadOnlyList<Gen5ShaderInstruction> instructions, bool wave32, bool singleMasks)
    {
        var masks = new Dictionary<uint, int>();
        bool Add(Gen5MaskOperand operand) =>
            operand.Kind == Gen5MaskOperandKind.Sgpr && masks.TryAdd(operand.Sgpr, masks.Count);

        bool grown;
        do
        {
            grown = false;
            foreach (var instruction in instructions)
            {
                if (instruction.Opcode.Contains("Saveexec", StringComparison.Ordinal))
                {
                    grown |= instruction.Sources.Count > 0 && Add(Gen5MaskOp.Operand(instruction.Sources[0], singleMasks));
                }
                else if (Gen5MaskOp.TryDecode(instruction, wave32, out var operation, singleMasks) &&
                    (operation.Destination.Kind == Gen5MaskOperandKind.Exec ||
                        (operation.Destination.Kind == Gen5MaskOperandKind.Sgpr && masks.ContainsKey(operation.Destination.Sgpr))))
                {
                    grown |= Add(operation.A) | Add(operation.B);
                }
            }
        }
        while (grown && masks.Count <= MaxMasks);
        return masks;
    }

    private static ulong[] Meet(ulong[] known, ulong[] other)
    {
        ulong[]? met = null;
        for (var index = 0; index < known.Length; index++)
        {
            var both = known[index] & other[index];
            if (both != known[index])
            {
                met ??= (ulong[])known.Clone();
                met[index] = both;
            }
        }

        return met ?? known;
    }

    private ulong[] Step(Gen5ShaderInstruction instruction, ulong[] state, bool wave32)
    {
        var opcode = instruction.Opcode;
        var written = Gen5LaneObservationAnalysis.ScalarWrites(instruction, _singleWrites);
        if (opcode.Contains("Saveexec", StringComparison.Ordinal) || opcode.Contains("Wrexec", StringComparison.Ordinal))
        {
            return StepSaveExec(instruction, state, written, wave32);
        }

        if (Gen5MaskOp.TryDecode(instruction, wave32, out var operation, _singleMasks) && operation.Destination.Kind != Gen5MaskOperandKind.Unknown)
        {
            var next = Forget(state, written, except: operation.Destination.Kind == Gen5MaskOperandKind.Sgpr ? operation.Destination.Sgpr : null);
            var target = IndexOf(operation.Destination);
            return target < 0 ? next : Assign(next, target, operation.Kind, Of(state, operation.A), Of(state, operation.B));
        }

        var changed = Forget(state, written, except: null);
        return WritesExec(instruction) ? Assign(changed, _exec, Gen5MaskOpKind.Copy, default, default) : changed;
    }

    // D = EXEC, then EXEC = S0 op EXEC, both from the values before the instruction.
    private ulong[] StepSaveExec(Gen5ShaderInstruction instruction, ulong[] state, UInt128 written, bool wave32)
    {
        var opcode = instruction.Opcode;
        var fullWidth = opcode.EndsWith(wave32 ? "B32" : "B64", StringComparison.Ordinal);
        var source = instruction.Sources.Count > 0 ? Of(state, Gen5MaskOp.Operand(instruction.Sources[0], _singleMasks)) : default;
        var exec = Of(state, new Gen5MaskOperand(Gen5MaskOperandKind.Exec));
        var saved = fullWidth && opcode.Contains("Saveexec", StringComparison.Ordinal) && instruction.Destinations.Count > 0
            ? Gen5MaskOp.Operand(instruction.Destinations[0], _singleMasks)
            : default;
        var next = Forget(state, written, except: saved.Kind == Gen5MaskOperandKind.Sgpr ? saved.Sgpr : null);
        var savedIndex = IndexOf(saved);
        if (savedIndex >= 0)
        {
            next = Assign(next, savedIndex, Gen5MaskOpKind.Copy, exec, default);

            // EXEC's old value, and S0 where the destination overwrote it, are now also below the saved copy.
            exec = new Relation(exec.Above | (1ul << savedIndex), exec.Below | (1ul << savedIndex));
            var reused = instruction.Sources.Count > 0 && Gen5MaskOp.Operand(instruction.Sources[0], _singleMasks) == saved;
            source = reused
                ? new Relation(source.Above & ~(1ul << savedIndex), source.Below & ~(1ul << savedIndex))
                : new Relation(
                    ((source.Above >> _exec) & 1) != 0 ? source.Above | (1ul << savedIndex) : source.Above & ~(1ul << savedIndex),
                    ((source.Below >> _exec) & 1) != 0 ? source.Below | (1ul << savedIndex) : source.Below & ~(1ul << savedIndex));
        }

        return !fullWidth ? Assign(next, _exec, Gen5MaskOpKind.Copy, default, default) : opcode[..^3] switch
        {
            "SAndSaveexec" => Assign(next, _exec, Gen5MaskOpKind.And, source, exec),
            "SAndn1Saveexec" => Assign(next, _exec, Gen5MaskOpKind.Subset, exec, default),
            "SAndn2Saveexec" => Assign(next, _exec, Gen5MaskOpKind.Subset, source, default),
            "SOrSaveexec" => Assign(next, _exec, Gen5MaskOpKind.Or, source, exec),
            "SXorSaveexec" => Assign(next, _exec, Gen5MaskOpKind.WithinEither, source, exec),
            _ => Assign(next, _exec, Gen5MaskOpKind.Copy, default, default),
        };
    }

    // What a value lies in (Above) and what lies in it (Below), itself included, before an instruction.
    private readonly record struct Relation(ulong Above, ulong Below);

    private Relation Of(ulong[] state, Gen5MaskOperand operand)
    {
        if (operand.Kind == Gen5MaskOperandKind.Zero)
        {
            return new Relation(ulong.MaxValue, 0);
        }

        var index = IndexOf(operand);
        if (index < 0)
        {
            return default;
        }

        var below = 0ul;
        for (var other = 0; other < state.Length; other++)
        {
            below |= ((state[other] >> index) & 1) << other;
        }

        return new Relation(state[index], below);
    }

    private int IndexOf(Gen5MaskOperand operand) => operand.Kind switch
    {
        Gen5MaskOperandKind.Exec => _exec,
        Gen5MaskOperandKind.Sgpr when _masks.TryGetValue(operand.Sgpr, out var index) => index,
        _ => -1,
    };

    private static ulong[] Assign(ulong[] state, int target, Gen5MaskOpKind kind, Relation a, Relation b)
    {
        var result = kind switch
        {
            Gen5MaskOpKind.Copy => a,
            Gen5MaskOpKind.Subset => a with { Below = 0 },
            Gen5MaskOpKind.And => new Relation(a.Above | b.Above, a.Below & b.Below),
            Gen5MaskOpKind.Or => new Relation(a.Above & b.Above, a.Below | b.Below),
            Gen5MaskOpKind.WithinEither => new Relation(a.Above & b.Above, 0),
            Gen5MaskOpKind.Select => new Relation(a.Above & b.Above, a.Below & b.Below),
            _ => default,
        };
        var self = 1ul << target;
        var next = (ulong[])state.Clone();
        for (var index = 0; index < next.Length; index++)
        {
            next[index] = ((result.Below >> index) & 1) != 0 ? next[index] | self : next[index] & ~self;
        }

        next[target] = result.Above & (ulong.MaxValue >> (63 - (next.Length - 1))) | self;
        return next;
    }

    // Masks another write overlaps, whole or in part, relate to nothing any more.
    private ulong[] Forget(ulong[] state, UInt128 written, uint? except)
    {
        if (written == UInt128.Zero)
        {
            return state;
        }

        foreach (var (sgpr, index) in _masks)
        {
            if (sgpr != except && (written & (UInt128.One << (int)sgpr | (_singleMasks ? UInt128.Zero : UInt128.One << (int)(sgpr + 1)))) != UInt128.Zero)
            {
                state = Assign(state, index, Gen5MaskOpKind.Copy, default, default);
            }
        }

        return state;
    }

    private static bool WritesExec(Gen5ShaderInstruction instruction) =>
        Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect)
            ? effect.Exec != Gen5VectorObservationAnalysis.ExecEffect.None
            : true;
}
