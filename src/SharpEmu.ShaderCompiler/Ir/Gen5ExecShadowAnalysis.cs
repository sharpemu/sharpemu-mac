// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// EXEC shadows: merging the lanes EXEC has off once where EXEC changes, instead of guarding
/// every write.
///
/// A vector write under a narrowed EXEC must leave the masked-off lanes' value alone, so the
/// translators guard it ("if (exec) v = ..."). Where a masked-off lane reads that old value
/// later (<see cref="Gen5LaneObservationAnalysis"/> says which), the guard cannot simply go.
/// A shadowed register X instead gets a second variable, its shadow S. Per lane, with "valid"
/// meaning "holds the guest value", and only lanes that may still read X counting:
///   every active lane's X is valid, and every inactive lane's S is valid.
/// A guarded write keeps that. An unguarded write keeps it too - an inactive lane's X may become
/// anything, its S keeps the value - so the writes the plan picks drop their guard. Where EXEC
/// may change, the lanes it turns on need a valid X and the lanes it turns off a valid S: right
/// before it the plan merges, "X = exec ? X : S; S = X" (a select), after which X and S both
/// hold every lane's value. A copy "S = X" is enough where every lane's X is still valid: no
/// unguarded write since the last merge, or no lane inactive here reads X later. Between two
/// writes of EXEC the active lanes do not change, which is what lets one merge stand in for the
/// guards of every write before it. An instruction that reads X in other lanes (DPP, lane reads,
/// permutes, swizzles, derivative image addresses) needs every lane's X valid as well and gets
/// the select before it.
///
/// Per register the analysis tracks, forward, whether X was written at all since its last merge
/// (S may be stale: the next EXEC change needs at least the copy) and whether it was written
/// unguarded (X may be stale in masked-off lanes: the select). At the entry X is written by the
/// launch, S never: every lane is active there, so the first EXEC change takes a copy. A merge is
/// left out where no lane reads X later (<see cref="Gen5LaneObservationAnalysis.MayReadBefore"/>);
/// X stays dirty then.
///
/// Which writes drop their guard: a select costs about what a guard does, a copy is a register
/// move the compiler mostly renames away. So per register the writes that would carry a guard
/// are grouped with the selects they would make necessary - the EXEC changes and cross-lane reads
/// reachable from the write before the register's next merge, where a masked-off lane reads it -
/// and a group drops its guards only when it has more writes than selects. A write that reaches
/// no such select drops its guard for free.
///
/// A register is left unshadowed where a write may reach a masked-off lane (V_WRITELANE), and
/// the program is left alone where registers are addressed by M0 (no register is known to be
/// the one written), or where the observation analysis does not cover it.
/// </summary>
public static class Gen5ExecShadowAnalysis
{
    private const uint ExecLow = 126;
    private const uint ExecHigh = 127;

    /// <param name="Shadowed">Registers with a shadow: written unguarded somewhere.</param>
    /// <param name="Unguarded">Pcs of the instructions whose vector writes drop their guard.</param>
    /// <param name="Selects">By pc, the shadowed registers merged by a select right before that instruction.</param>
    /// <param name="Copies">By pc, the shadowed registers copied into their shadow right before that
    /// instruction.</param>
    /// <param name="GuardedWritesRemoved">Writes emitted unguarded, counted per register.</param>
    public sealed record Plan(VectorRegisterSet Shadowed, IReadOnlySet<uint> Unguarded,
        IReadOnlyDictionary<uint, VectorRegisterSet> Selects, IReadOnlyDictionary<uint, VectorRegisterSet> Copies,
        int GuardedWritesRemoved)
    {
        public VectorRegisterSet SelectsBefore(uint pc) => Selects.TryGetValue(pc, out var set) ? set : default;

        public VectorRegisterSet CopiesBefore(uint pc) => Copies.TryGetValue(pc, out var set) ? set : default;

        public int SelectCount => Selects.Values.Sum(static set => set.Count);

        public int CopyCount => Copies.Values.Sum(static set => set.Count);
    }

    /// <summary>
    /// The shadow plan of a program, or null where there is nothing to shadow or the analysis
    /// does not cover the program.
    /// </summary>
    /// <param name="unguardable">Whether the translator emits the instruction's vector writes
    /// without a guard when the plan says so: a lane-local ALU instruction.</param>
    /// <param name="guarded">Whether the instruction's writes carry a guard without a shadow (EXEC
    /// not provably full there, write not already proved unobserved): only those are worth
    /// unguarding.</param>
    public static Plan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave,
        bool nestedMasks, Func<Gen5ShaderInstruction, bool> unguardable, Func<Gen5ShaderInstruction, bool> guarded) =>
        Analyze(program, wave32, trackLaneSpills, trackWholeWave, nestedMasks, unguardable, guarded, everyWrite: false);

    // everyWrite: unguard every candidate write whatever it costs (tests: the merges must stay sound for any choice).
    internal static Plan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave,
        bool nestedMasks, Func<Gen5ShaderInstruction, bool> unguardable, Func<Gen5ShaderInstruction, bool> guarded,
        bool everyWrite)
    {
        var instructions = program.Instructions;
        if (instructions.Count == 0)
        {
            return null;
        }

        foreach (var instruction in instructions)
        {
            if (instruction.Opcode.Contains("Movrel", StringComparison.Ordinal) ||
                instruction.Opcode.Contains("Swaprel", StringComparison.Ordinal))
            {
                return null;
            }
        }

        var count = instructions.Count;
        var effects = new Gen5VectorObservationAnalysis.Effect[count];
        for (var index = 0; index < count; index++)
        {
            if (!Gen5VectorObservationAnalysis.TryDescribe(instructions[index], laneLocalImageAddresses: nestedMasks,
                    out effects[index]))
            {
                return null;
            }
        }

        if (Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors ||
            Gen5LaneObservationAnalysis.MayReadBefore(program, wave32, trackLaneSpills, trackWholeWave, nestedMasks)
                is not var (mayRead, observed))
        {
            return null;
        }

        // Every vector register an instruction may write, at any width it may have.
        var writes = new VectorRegisterSet[count];
        var excluded = default(VectorRegisterSet);
        var candidate = new bool[count];
        for (var index = 0; index < count; index++)
        {
            var instruction = instructions[index];
            var written = effects[index].Writes;
            foreach (var destination in instruction.Destinations)
            {
                if (destination.Kind != Gen5OperandKind.VectorRegister)
                {
                    continue;
                }

                for (var offset = 0u; offset < Math.Max(instruction.DestinationWidth, 1u); offset++)
                {
                    written = written.With(destination.Value + offset);
                }
            }

            writes[index] = written;
            if (instruction.Opcode.StartsWith("VWritelane", StringComparison.Ordinal))
            {
                excluded = excluded.Union(written);
            }

            candidate[index] = !written.IsEmpty && unguardable(instruction) && guarded(instruction);
        }

        var execWriters = new bool[count];
        for (var index = 0; index < count; index++)
        {
            execWriters[index] = MayWriteExec(instructions[index], effects[index]);
        }

        // Per register: which candidate writes drop their guard.
        var chosen = new Dictionary<uint, HashSet<int>>();
        for (var register = 0u; register < 256; register++)
        {
            if (excluded.Contains(register))
            {
                continue;
            }

            var sites = new List<int>();
            for (var index = 0; index < count; index++)
            {
                if (candidate[index] && writes[index].Contains(register))
                {
                    sites.Add(index);
                }
            }

            if (sites.Count > 0 &&
                (everyWrite ? [.. sites] : ChooseWrites(register, sites, successors, effects, execWriters, mayRead, observed)) is
                { Count: > 0 } picked)
            {
                chosen[register] = picked;
            }
        }

        // An instruction drops its guard only when every register it writes chose it.
        var unguardedIndex = new bool[count];
        var shadowed = default(VectorRegisterSet);
        var removed = 0;
        for (var index = 0; index < count; index++)
        {
            if (!candidate[index])
            {
                continue;
            }

            var all = true;
            foreach (var register in Members(writes[index]))
            {
                all &= chosen.TryGetValue(register, out var set) && set.Contains(index);
            }

            if (all)
            {
                unguardedIndex[index] = true;
                shadowed = shadowed.Union(writes[index]);
                removed += writes[index].Count;
            }
        }

        if (shadowed.IsEmpty ||
            SolveMerges(instructions, successors, effects, writes, unguardedIndex, execWriters, mayRead, observed, shadowed)
                is not var (selectSets, copySets))
        {
            return null;
        }

        var unguarded = new HashSet<uint>();
        var selects = new Dictionary<uint, VectorRegisterSet>();
        var copies = new Dictionary<uint, VectorRegisterSet>();
        for (var index = 0; index < count; index++)
        {
            var pc = instructions[index].Pc;
            if (unguardedIndex[index])
            {
                unguarded.Add(pc);
            }

            if (!selectSets[index].IsEmpty)
            {
                selects[pc] = selectSets[index];
            }

            if (!copySets[index].IsEmpty)
            {
                copies[pc] = copySets[index];
            }
        }

        return new Plan(shadowed, unguarded, selects, copies, removed);
    }

    // Whether the register must be merged before the instruction once dirty (an EXEC change or a
    // read of it in other lanes, with some lane reading it later), and whether that merge is a
    // select when the register was written unguarded (a lane inactive here reads it later).
    private static (bool Merge, bool Select) MergeKind(uint register, int index, Gen5VectorObservationAnalysis.Effect[] effects,
        bool[] execWriters, VectorRegisterSet[] mayRead, VectorRegisterSet[] observed)
    {
        if (!mayRead[index].Contains(register))
        {
            return (false, false);
        }

        if (effects[index].CrossReads.Contains(register))
        {
            return (true, true);
        }

        return execWriters[index] ? (true, observed[index].Contains(register)) : (false, false);
    }

    // Groups the register's candidate writes with the selects they reach before the register's
    // next merge (union-find over writes and select points), and keeps the groups with more
    // writes than selects.
    private static HashSet<int>? ChooseWrites(uint register, List<int> sites, int[][] successors,
        Gen5VectorObservationAnalysis.Effect[] effects, bool[] execWriters, VectorRegisterSet[] mayRead,
        VectorRegisterSet[] observed)
    {
        var count = successors.Length;
        // Nodes: 0..count-1 instructions as select points, count + k the k-th write.
        var parent = new int[count + sites.Count];
        for (var node = 0; node < parent.Length; node++)
        {
            parent[node] = node;
        }

        int Find(int node)
        {
            while (parent[node] != node)
            {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }

            return node;
        }

        var isSelect = new bool[count];
        var seen = new int[count];
        Array.Fill(seen, -1);
        var stack = new Stack<int>();
        var budget = (long)count * sites.Count + count;
        for (var site = 0; site < sites.Count; site++)
        {
            stack.Clear();
            foreach (var next in successors[sites[site]])
            {
                stack.Push(next);
            }

            while (stack.TryPop(out var index))
            {
                if (--budget < 0)
                {
                    return null;
                }

                if (seen[index] == site)
                {
                    continue;
                }

                seen[index] = site;
                var (merge, select) = MergeKind(register, index, effects, execWriters, mayRead, observed);
                if (merge)
                {
                    if (select)
                    {
                        isSelect[index] = true;
                        parent[Find(count + site)] = Find(index);
                    }

                    continue;
                }

                foreach (var next in successors[index])
                {
                    stack.Push(next);
                }
            }
        }

        var writesByRoot = new Dictionary<int, int>();
        var selectsByRoot = new Dictionary<int, int>();
        for (var site = 0; site < sites.Count; site++)
        {
            var root = Find(count + site);
            writesByRoot[root] = writesByRoot.GetValueOrDefault(root) + 1;
        }

        for (var index = 0; index < count; index++)
        {
            if (isSelect[index])
            {
                var root = Find(index);
                selectsByRoot[root] = selectsByRoot.GetValueOrDefault(root) + 1;
            }
        }

        var picked = new HashSet<int>();
        for (var site = 0; site < sites.Count; site++)
        {
            var root = Find(count + site);
            if (writesByRoot[root] > selectsByRoot.GetValueOrDefault(root))
            {
                picked.Add(sites[site]);
            }
        }

        return picked;
    }

    // Forward over the program, two sets per instruction entry, each the union over the
    // predecessors: Touched, written since the last merge (all shadowed registers at the entry,
    // where the shadow was never set), and Clobbered, written unguarded since then. At a merge
    // point a clobbered register a masked-off lane reads gets a select, any other touched register
    // a copy (none before a cross-lane read: every lane's value is still in the register), and
    // the merged registers are clean after it.
    private static (VectorRegisterSet[] Selects, VectorRegisterSet[] Copies)? SolveMerges(
        IReadOnlyList<Gen5ShaderInstruction> instructions, int[][] successors, Gen5VectorObservationAnalysis.Effect[] effects,
        VectorRegisterSet[] writes, bool[] unguarded, bool[] execWriters, VectorRegisterSet[] mayRead,
        VectorRegisterSet[] observed, VectorRegisterSet shadowed)
    {
        var count = instructions.Count;
        var touchedIn = new VectorRegisterSet[count];
        var clobberedIn = new VectorRegisterSet[count];
        var reached = new bool[count];
        var selects = new VectorRegisterSet[count];
        var copies = new VectorRegisterSet[count];
        touchedIn[0] = shadowed;
        reached[0] = true;
        var queued = new bool[count];
        var work = new Queue<int>();
        work.Enqueue(0);
        queued[0] = true;
        var budget = (long)count * 1024;
        while (work.TryDequeue(out var index))
        {
            if (--budget < 0)
            {
                return null;
            }

            queued[index] = false;
            var touched = touchedIn[index];
            var clobbered = clobberedIn[index];
            var live = Intersect(mayRead[index], shadowed);
            var select = default(VectorRegisterSet);
            var copy = default(VectorRegisterSet);
            if (execWriters[index])
            {
                select = Intersect(Intersect(clobbered, observed[index]), live);
                copy = Intersect(touched.Union(clobbered), live).Except(select);
            }

            select = select.Union(Intersect(Intersect(clobbered, effects[index].CrossReads), live));
            copy = copy.Except(select);
            selects[index] = select;
            copies[index] = copy;
            var merged = select.Union(copy);
            touched = touched.Except(merged);
            clobbered = clobbered.Except(merged);
            var written = Intersect(writes[index], shadowed);
            touched = touched.Union(written);
            if (unguarded[index])
            {
                clobbered = clobbered.Union(written);
            }

            foreach (var successor in successors[index])
            {
                var nextTouched = touchedIn[successor].Union(touched);
                var nextClobbered = clobberedIn[successor].Union(clobbered);
                if (reached[successor] && nextTouched == touchedIn[successor] && nextClobbered == clobberedIn[successor])
                {
                    continue;
                }

                reached[successor] = true;
                touchedIn[successor] = nextTouched;
                clobberedIn[successor] = nextClobbered;
                if (!queued[successor])
                {
                    queued[successor] = true;
                    work.Enqueue(successor);
                }
            }
        }

        return (selects, copies);
    }

    /// <summary>A superset of the instructions that may change EXEC: the observation analysis's
    /// own reading, any opcode that names it (saveexec, wrexec), V_CMPX, and any write of
    /// SGPR 126 or 127 by an operand, a VOP3/SDWA scalar destination or a scalar load.</summary>
    internal static bool MayWriteExec(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect)
    {
        var opcode = instruction.Opcode;
        if (effect.Exec != Gen5VectorObservationAnalysis.ExecEffect.None ||
            opcode.Contains("exec", StringComparison.OrdinalIgnoreCase) ||
            opcode.Contains("Cmpx", StringComparison.Ordinal) ||
            opcode.Contains("Cmpsx", StringComparison.Ordinal))
        {
            return true;
        }

        var width = opcode.StartsWith('V') ? 2u : Math.Max(instruction.DestinationWidth, 1u);
        if (instruction.Control is Gen5ScalarMemoryControl memory)
        {
            width = Math.Max(width, memory.DestinationCount);
        }

        foreach (var destination in instruction.Destinations)
        {
            if (destination.Kind == Gen5OperandKind.ScalarRegister &&
                destination.Value <= ExecHigh && destination.Value + width > ExecLow)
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
        return scalarDestination is { } scalar && scalar <= ExecHigh && scalar + 2 > ExecLow;
    }

    internal static VectorRegisterSet Intersect(VectorRegisterSet left, VectorRegisterSet right) =>
        new(left.Low & right.Low, left.High & right.High);

    public static IEnumerable<uint> Members(VectorRegisterSet set)
    {
        for (var register = 0u; register < 256; register++)
        {
            if (set.Contains(register))
            {
                yield return register;
            }
        }
    }
}
