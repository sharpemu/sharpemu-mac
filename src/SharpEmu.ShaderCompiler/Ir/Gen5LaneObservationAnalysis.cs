// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// Which vector writes may also clobber the lanes EXEC has cleared: those no masked-off lane
/// reads back before writing it again. <see cref="Gen5VectorObservationAnalysis"/> answers
/// the same question but kills a register's liveness only where EXEC is provably full, so in
/// a program that narrows EXEC once at the top - the bounds check of nearly every compute
/// kernel - everything any lane reads later counts as observed, and every write stays guarded.
///
/// This one follows lanes instead. Backwards from the end it keeps:
///   Live: registers some lane active at this point reads before writing; a vector write
///         covers every active lane, so it kills the register here (unless it only merges).
///   Observed: registers some lane inactive here may read later. Each entry carries what is
///         known of those lanes: either nothing (Any), or that they are a subset of the
///         value an SGPR pair holds here - the mask whose restore wakes them up.
/// At a narrowing of EXEC the lanes it turns off are active before it, so what they observe
/// becomes Live there. An S_AND_SAVEEXEC also puts EXEC from before it into its destination,
/// so an entry tagged with that destination is about lanes that were active before it and
/// is dropped from Observed: this is what keeps an inner if's restore from leaking into the
/// writes around the if. A write of EXEC that may turn lanes on makes the registers Live
/// after it Observed before it, tagged with its source mask where it has one (S_MOV, S_OR,
/// S_XOR, S_ANDN2 and their SAVEEXEC forms), untagged otherwise. Any other write of a tag's
/// SGPRs turns the tag into Any. Cross-lane reads are observed in every lane. Where EXEC is
/// provably full (<see cref="Gen5ExecFullAnalysis"/>) no lane is inactive and Observed is
/// empty. A write is unobserved when its registers are not Observed right after it.
///
/// With exactLanes the register sets are exact (<see cref="Gen5VectorObservationAnalysis.TryDescribeExact"/>) and
/// two facts bound the lanes further. A tag whose mask EXEC covers (<see cref="Gen5ExecCoverAnalysis"/>) is about
/// lanes that are all running, so it says nothing about a lane that is off and is dropped; and a tag whose mask a
/// lane mask operation writes moves to that operation's operands (<see cref="Gen5MaskOp"/>) instead of becoming Any:
/// the lanes of S &amp; T or S &amp; ~T are lanes of S, those of S | T are lanes of S or of T.
///
/// With spilledMasks a mask of a 32-lane wave is followed through a VGPR lane as well (see SpilledMasks).
/// </summary>
public static class Gen5LaneObservationAnalysis
{
    private const uint ExecLow = 126;
    private const uint ExecHigh = 127;
    private const uint Vcc = 106;

    // SpilledMasks. A program with more live masks than SGPRs parks them in the lanes of a VGPR (V_WRITELANE_B32 v[n], s, lane)
    // and reloads each into the same few SGPRs just before EXEC is restored from it. The reload is a write of the tag's
    // SGPR like any other, so without this every register live after the restore becomes Any, and a large shader keeps the
    // guard on nearly every write (one title's hit lighting: 11622 of them). A 32-lane mask is one dword, so
    // one lane holds all of it: the tag moves to the lane at the reload and back to the parked SGPR at the write (backwards),
    // as it does through an S_MOV; a lane that takes EXEC itself holds the lanes active there, which ends the tag like
    // the other saves of EXEC (NestedMasks). Any other write that reaches the VGPR turns the tag into Any. A tag's
    // register number from here on names such a lane: vector * 64 + lane above it. A 64-lane mask takes two lanes and
    // is not followed.
    private const uint SpillSlots = 128;

    private readonly record struct Tag(uint Sgpr, VectorRegisterSet Registers);

    // Wwm and WwmExit, under trackWholeWave, inside a whole-wave-mode section (EXEC provably
    // full, see Gen5ExecFullAnalysis.EntersWholeWave): Wwm holds what the lanes the section
    // woke may read from here on - in the section, where every lane runs, and once it hands
    // EXEC back, where they are off again and read only what is Observed there. WwmExit is the
    // SGPR pair that hand-back restores, plus one; 0 is no hand-back on any path (yet), -1 is
    // unknown: a path that leaves the section some other way, or writes the pair first.
    // WwmTags, with spilledMasks: the part of Wwm that the lanes off after the hand-back read only if a saved mask turns
    // them on again. Taken into Wwm, one reduction over the wave made every register live after it Any for the whole
    // program before it, which is most of a shader that sorts its lights that way (one title's hit lighting
    // enters 8 such sections).
    private readonly record struct State(VectorRegisterSet Live, VectorRegisterSet Any, Tag[]? Tags,
        VectorRegisterSet Wwm = default, int WwmExit = 0, Tag[]? WwmTags = null)
    {
        public Tag[] TagList => Tags ?? [];

        public VectorRegisterSet Observed()
        {
            var observed = Any;
            foreach (var tag in TagList)
            {
                observed = observed.Union(tag.Registers);
            }

            return observed;
        }

        public bool SameAs(State other) =>
            Live == other.Live && Any == other.Any && TagList.AsSpan().SequenceEqual(other.TagList) &&
            Wwm == other.Wwm && WwmExit == other.WwmExit && WwmTags.AsSpan().SequenceEqual(other.WwmTags);

        public static State Union(State left, State right) =>
            new(left.Live.Union(right.Live), left.Any.Union(right.Any), UnionTags(left.TagList, right.TagList),
                left.Wwm.Union(right.Wwm),
                left.WwmExit == 0 ? right.WwmExit : right.WwmExit == 0 || right.WwmExit == left.WwmExit ? left.WwmExit : -1,
                left.WwmTags is null ? right.WwmTags : right.WwmTags is null ? left.WwmTags : UnionTags(left.WwmTags, right.WwmTags));
    }

    private enum ExecKind : byte
    {
        None,
        // EXEC after is a subset of EXEC before.
        Narrow,
        // EXEC after may hold lanes that were off before.
        Reactivate,
    }

    public static Gen5VectorObservationPlan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills) =>
        Analyze(program, wave32, trackLaneSpills, trackWholeWave: false);

    // trackWholeWave: a whole-wave-mode section wakes the masked-off lanes only for what it
    // reads itself and what they read after it hands EXEC back, not for every register live
    // after its entry (see State).
    public static Gen5VectorObservationPlan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave) =>
        Analyze(program, wave32, trackLaneSpills, trackWholeWave, nestedMasks: false);

    // nestedMasks: the rules for EXEC nested below a narrowed EXEC (see NestedMasks).
    public static Gen5VectorObservationPlan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave,
        bool nestedMasks) =>
        Analyze(program, wave32, trackLaneSpills, trackWholeWave, nestedMasks, exactLanes: false);

    // exactLanes: exact register sets, masks EXEC covers and masks followed through mask operations (see the
    // class). Implies nestedMasks.
    public static Gen5VectorObservationPlan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave,
        bool nestedMasks, bool exactLanes) =>
        Analyze(program, wave32, trackLaneSpills, trackWholeWave, nestedMasks, exactLanes, spilledMasks: false);

    // spilledMasks: masks followed through VGPR lanes, and a 32-lane mask taken as the one SGPR it is instead of a pair
    // (see SpilledMasks; only a 32-lane wave has either), and a program with V_MOVRELS_B32 analysed rather than refused.
    // relativeOffsets: the M0 values of the relative moves the backend resolved (Gen5MoveRelativeOffsets), which it then
    // reads no other register for; a move that is missing reads any register.
    // singleWrites, with spilledMasks: the backend writes a mask of a 32-lane wave as that one SGPR too, so a compare leaves
    // the next SGPR alone. Compilers save EXEC in VCC_HI and compare into VCC_LO inside the block; taken as a write of
    // both, each such block ends its own saved mask.
    public static Gen5VectorObservationPlan? Analyze(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave,
        bool nestedMasks, bool exactLanes, bool spilledMasks, IReadOnlyDictionary<uint, uint[]>? relativeOffsets = null, bool singleWrites = false)
    {
        singleWrites &= spilledMasks && wave32 && exactLanes;
        if (Solve(program, wave32, trackLaneSpills, trackWholeWave, nestedMasks, exactLanes, spilledMasks, relativeOffsets, singleWrites,
                entryFull: true) is not { } solution)
        {
            return null;
        }

        var (effects, successors, states, execFull, cover) = solution;
        var instructions = program.Instructions;
        spilledMasks &= wave32 && exactLanes;
        var unobserved = new Dictionary<uint, VectorRegisterSet>();
        for (var index = 0; index < instructions.Count; index++)
        {
            var writes = effects[index].Writes;
            if (writes.IsEmpty)
            {
                continue;
            }

            var after = Out(index, successors, states);
            if (cover is not null && effects[index].Exec == Gen5VectorObservationAnalysis.ExecEffect.None)
            {
                // The write itself leaves EXEC alone, so what EXEC covers before it is covered at it.
                after = after with { Tags = DropCovered(after.Tags, cover, index, ScalarWrites(instructions[index], singleWrites), spilledMasks) };
            }

            var dead = execFull.Contains(instructions[index].Pc) ? writes : writes.Except(after.Observed());
            if (!dead.IsEmpty)
            {
                unobserved[instructions[index].Pc] = dead;
            }
        }

        return new Gen5VectorObservationPlan(unobserved);
    }

    /// <summary>
    /// The registers that hold a value some lane, running or not, may still read after each of the instructions at
    /// <paramref name="indices"/>, on any path: a register not among them can be left with anything in it there.
    /// Null when the program cannot be followed. entryFull: whether the wave starts with every lane in EXEC.
    /// </summary>
    internal static VectorRegisterSet[]? ReadLater(Gen5ShaderProgram program, IReadOnlyList<int> indices, bool wave32, bool trackLaneSpills,
        bool exactLanes, IReadOnlyDictionary<uint, uint[]>? relativeOffsets, bool entryFull)
    {
        if (Solve(program, wave32, trackLaneSpills, trackWholeWave: true, nestedMasks: true, exactLanes, spilledMasks: exactLanes, relativeOffsets,
                singleWrites: false, entryFull) is not { } solution)
        {
            return null;
        }

        var result = new VectorRegisterSet[indices.Count];
        for (var at = 0; at < result.Length; at++)
        {
            var after = Out(indices[at], solution.Successors, solution.States);
            result[at] = after.Observed().Union(after.Live).Union(after.Wwm);
            foreach (var tag in after.WwmTags ?? [])
            {
                result[at] = result[at].Union(tag.Registers);
            }
        }

        return result;
    }

    private readonly record struct Solution(Gen5VectorObservationAnalysis.Effect[] Effects, int[][] Successors, State[] States,
        IReadOnlySet<uint> ExecFull, Gen5ExecCoverAnalysis? Cover);

    // The state before each instruction.
    private static Solution? Solve(Gen5ShaderProgram program, bool wave32, bool trackLaneSpills, bool trackWholeWave, bool nestedMasks,
        bool exactLanes, bool spilledMasks, IReadOnlyDictionary<uint, uint[]>? relativeOffsets, bool singleWrites, bool entryFull)
    {
        // The rules of spilledMasks that hold in every wave size: relative reads, tags kept through a whole-wave section
        // and EXEC made of two saved masks.
        var boundedLanes = spilledMasks && exactLanes;
        nestedMasks |= exactLanes;
        spilledMasks &= wave32 && exactLanes;
        singleWrites &= spilledMasks;
        var instructions = program.Instructions;
        if (instructions.Count == 0)
        {
            return null;
        }

        var effects = new Gen5VectorObservationAnalysis.Effect[instructions.Count];
        for (var index = 0; index < instructions.Count; index++)
        {
            if (!(exactLanes
                ? Gen5VectorObservationAnalysis.TryDescribeExact(instructions[index], out effects[index]) ||
                    (boundedLanes && Gen5VectorObservationAnalysis.TryDescribeRelativeRead(
                        instructions[index], relativeOffsets?.GetValueOrDefault(instructions[index].Pc), out effects[index]))
                : Gen5VectorObservationAnalysis.TryDescribe(instructions[index], laneLocalImageAddresses: nestedMasks, out effects[index])))
            {
                return null;
            }
        }

        if (Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return null;
        }

        if (singleWrites && Gen5ExecNonZeroAnalysis.Analyze(instructions) is { } someLane)
        {
            // A first-lane read with a lane on reads that lane.
            for (var index = 0; index < effects.Length; index++)
            {
                if (instructions[index].Opcode == "VReadfirstlaneB32" && someLane[index])
                {
                    effects[index] = effects[index] with { Reads = effects[index].Reads.Union(effects[index].CrossReads), CrossReads = default };
                }
            }
        }

        var execFull = Gen5ExecFullAnalysis.Analyze(program, wave32, trackLaneSpills, trackWholeWave, singleWrites, entryFull);
        var cover = exactLanes ? Gen5ExecCoverAnalysis.Analyze(instructions, successors, wave32, singleMasks: spilledMasks, singleWrites) : null;
        var predecessors = new List<int>[instructions.Count];
        for (var index = 0; index < instructions.Count; index++)
        {
            predecessors[index] = [];
        }

        for (var index = 0; index < instructions.Count; index++)
        {
            foreach (var successor in successors[index])
            {
                predecessors[successor].Add(index);
            }
        }

        // Of S & T either mask bounds the lanes; the one a compare's result went into says little further up.
        var secondMask = boundedLanes ? SecondMaskTells(instructions, wave32, spilledMasks) : null;
        var states = new State[instructions.Count];
        var queued = new bool[instructions.Count];
        var work = new Queue<int>();
        for (var index = instructions.Count - 1; index >= 0; index--)
        {
            work.Enqueue(index);
            queued[index] = true;
        }

        // Every transfer is monotone over finite sets, so this settles; the budget only
        // guards against a mistake turning that into a hang.
        var budget = (long)instructions.Count * 512;
        while (work.TryDequeue(out var index))
        {
            if (--budget < 0)
            {
                return null;
            }

            queued[index] = false;
            var output = Out(index, successors, states);
            var input = Transfer(instructions[index], effects[index], execFull.Contains(instructions[index].Pc), wave32, trackWholeWave, nestedMasks, exactLanes, spilledMasks, singleWrites, boundedLanes, secondMask?.Contains(index) ?? false, output);
            if (cover is not null)
            {
                input = input with { Tags = DropCovered(input.Tags, cover, index, default, spilledMasks) };
            }

            if (input.SameAs(states[index]))
            {
                continue;
            }

            states[index] = input;
            foreach (var predecessor in predecessors[index])
            {
                if (!queued[predecessor])
                {
                    queued[predecessor] = true;
                    work.Enqueue(predecessor);
                }
            }
        }

        return new Solution(effects, successors, states, execFull, cover);
    }

    // The tags about lanes that may be off: a tag names its mask's value after the instruction, so one the
    // instruction writes is kept.
    private static Tag[]? DropCovered(Tag[]? tags, Gen5ExecCoverAnalysis cover, int index, UInt128 written, bool single)
    {
        if (tags is null || !tags.Any(tag => (written & TagBits(tag.Sgpr, single)) == UInt128.Zero && cover.Covers(index, tag.Sgpr)))
        {
            return tags;
        }

        var kept = tags.Where(tag => (written & TagBits(tag.Sgpr, single)) != UInt128.Zero || !cover.Covers(index, tag.Sgpr)).ToArray();
        return kept.Length == 0 ? null : kept;
    }

    private static State Out(int index, int[][] successors, State[] states)
    {
        var output = default(State);
        foreach (var successor in successors[index])
        {
            output = State.Union(output, states[successor]);
        }

        return output;
    }

    private static State Transfer(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect,
        bool execFull, bool wave32, bool trackWholeWave, bool nestedMasks, bool exactLanes, bool spilledMasks, bool singleWrites, bool boundedLanes, bool secondMask, State output)
    {
        var live = output.Live;
        var any = output.Any;
        var tags = output.TagList;
        var written = ScalarWrites(instruction, singleWrites);
        var (kind, source, saved) = ClassifyExec(instruction, effect, wave32, boundedLanes, secondMask);

        if (kind != ExecKind.None)
        {
            // Lanes this turns off are active before it: what they read later is Live here.
            live = live.Union(output.Observed());
        }

        // A mask operation makes its destination of its operands: what a tag on the destination says after it is
        // about lanes of those operands before it. An operand that is EXEC or 0 holds no lane that is off.
        List<(Gen5MaskOperand Operand, VectorRegisterSet Registers)>? remade = null;
        if (exactLanes && kind == ExecKind.None && Gen5MaskOp.TryDecode(instruction, wave32, out var operation, spilledMasks) &&
            operation.Destination.Kind == Gen5MaskOperandKind.Sgpr && TryRemoveTag(ref tags, operation.Destination.Sgpr, out var bounded))
        {
            remade = [];
            if (operation.Kind is Gen5MaskOpKind.Copy or Gen5MaskOpKind.Subset)
            {
                remade.Add((operation.A, bounded));
            }
            else if (operation.Kind == Gen5MaskOpKind.And)
            {
                // Within both: the more telling operand is enough.
                remade.Add((IsBounded(operation.B) && !IsBounded(operation.A) || operation.A.Kind == Gen5MaskOperandKind.Unknown || secondMask
                    ? operation.B : operation.A, bounded));
            }
            else
            {
                remade.Add((operation.A, bounded));
                remade.Add((operation.B, bounded));
            }
        }

        // A move between masks: lanes bounded by the destination after it are bounded by
        // the source before it.
        Tag? moved = null;
        if (kind == ExecKind.None && MaskMove(instruction, wave32) is var (moveDestination, moveSource) &&
            TryRemoveTag(ref tags, moveDestination, out var carried))
        {
            moved = new Tag(moveSource, carried);
        }

        if (spilledMasks && tags.Length != 0)
        {
            moved ??= FollowSpill(instruction, effect, ref tags, ref any);
        }

        // The saved destination holds EXEC from before this instruction: lanes bounded by it
        // are active before it, and already in Live.
        if (saved is { } savedRegister)
        {
            TryRemoveTag(ref tags, savedRegister, out _);
        }

        // The same for any other write of a subset of EXEC into a pair (S_MOV of EXEC, S_AND or
        // S_ANDN2 with EXEC, S_CSELECT of EXEC and 0): see NestedMasks.
        if (nestedMasks && SubsetOfExecDestination(instruction, wave32) is { } subsetRegister)
        {
            TryRemoveTag(ref tags, subsetRegister, out _);
        }

        // An ELSE (EXEC = S & ~EXEC, or S ^ EXEC): a lane of S that is off after it was on before it
        // (S & ~(S & ~EXEC) = S & EXEC, and the same for S ^ EXEC), so what a tag on S says after it is
        // about lanes active here and already in Live; the lanes it turns on are tagged with S below.
        if (nestedMasks && kind == ExecKind.Reactivate && source is { } elseSource && IsElse(instruction))
        {
            TryRemoveTag(ref tags, elseSource, out _);
        }

        // A tag names the value its SGPRs hold after this instruction; one this overwrites
        // says nothing about the lanes before it.
        if (written != UInt128.Zero && tags.Length != 0)
        {
            var kept = new List<Tag>(tags.Length);
            foreach (var tag in tags)
            {
                if ((written & TagBits(tag.Sgpr, spilledMasks)) != UInt128.Zero)
                {
                    any = any.Union(tag.Registers);
                }
                else
                {
                    kept.Add(tag);
                }
            }

            tags = [.. kept];
        }

        if (remade is not null)
        {
            // The operands' values before this instruction, so its own write of one does not matter.
            foreach (var (operand, registers) in remade)
            {
                if (operand.Kind == Gen5MaskOperandKind.Sgpr)
                {
                    tags = WithTag(tags, operand.Sgpr, registers);
                }
                else if (operand.Kind == Gen5MaskOperandKind.Unknown)
                {
                    any = any.Union(registers);
                }
            }
        }

        if (moved is { } move)
        {
            if (!spilledMasks && (written & TagBits(move.Sgpr)) != UInt128.Zero)
            {
                any = any.Union(move.Registers);
            }
            else
            {
                tags = WithTag(tags, move.Sgpr, move.Registers);
            }
        }

        if (kind == ExecKind.Reactivate && trackWholeWave && !execFull && saved is { } entrySaved &&
            (output.WwmExit == 0 || output.WwmExit == (int)entrySaved + 1))
        {
            // The entry of a whole-wave section that hands EXEC back from the pair this saved it
            // in: the lanes it wakes read what the section reads and, once off again, what is
            // Observed after it, all of it in Wwm and WwmTags. A tag on the saved pair names the lanes the hand-back
            // turns on, so none that is off after it.
            any = any.Union(output.Wwm);
            foreach (var tag in output.WwmTags ?? [])
            {
                if (tag.Sgpr == entrySaved)
                {
                    continue;
                }

                if ((written & TagBits(tag.Sgpr, spilledMasks)) != UInt128.Zero)
                {
                    any = any.Union(tag.Registers);
                }
                else
                {
                    tags = WithTag(tags, tag.Sgpr, tag.Registers);
                }
            }
        }
        else if (kind == ExecKind.Reactivate)
        {
            // Lanes this turns on read what is Live after it.
            if (source is { } mask && (written & TagBits(mask, spilledMasks)) == UInt128.Zero)
            {
                tags = WithTag(tags, mask, output.Live);
            }
            else
            {
                any = any.Union(output.Live);
            }
        }

        live = live.Except(effect.FullWrites).Union(effect.Reads).Union(effect.CrossReads);
        any = any.Union(effect.CrossReads);
        if (execFull)
        {
            // No lane is off before this instruction.
            if (!trackWholeWave)
            {
                return new State(live, default, null);
            }

            VectorRegisterSet wwm;
            Tag[]? wwmTags = null;
            int exit;
            if (kind != ExecKind.None)
            {
                // Where EXEC stops being full. A move of a whole SGPR pair back into EXEC turns
                // off the lanes outside that pair, which then read only what is Observed after it.
                var restore = (instruction.Opcode == "SMovB64" || (wave32 && instruction.Opcode == "SMovB32")) &&
                    instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }] &&
                    instruction.Sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } restored]
                        ? restored.Value
                        : (uint?)null;
                exit = restore is { } pair ? (int)pair + 1 : -1;
                wwm = output.Observed().Union(effect.Reads).Union(effect.CrossReads);
                if (boundedLanes && restore is not null && output.TagList.Length != 0)
                {
                    wwm = output.Any.Union(effect.Reads).Union(effect.CrossReads);
                    wwmTags = output.Tags;
                }
            }
            else
            {
                wwm = output.Wwm.Except(effect.FullWrites).Union(boundedLanes ? ReadsOfWokenLanes(instruction, effect, output.WwmExit) : effect.Reads)
                    .Union(effect.CrossReads);
                exit = output.WwmExit > 0 && (written & TagBits((uint)output.WwmExit - 1)) != UInt128.Zero
                    ? -1
                    : output.WwmExit;
                if (output.WwmTags is { } carriedTags)
                {
                    wwmTags = CarryWwmTags(carriedTags, instruction, effect, written, spilledMasks, ref wwm);
                }
            }

            return new State(live, default, null, wwm, exit, wwmTags);
        }

        if (trackWholeWave)
        {
            // Not in a whole-wave section: a section entered here would not be recognised.
            return new State(live, any, tags.Length == 0 ? null : tags, default, -1);
        }

        return new State(live, any, tags.Length == 0 ? null : tags);
    }

    // What the lanes a whole-wave section woke read of an instruction in it. A reduction starts by giving them its identity,
    // V_CNDMASK v, identity, value, saved: with the mask the section hands EXEC back from, the value goes to the lanes
    // that were on before it and what the others hold does not matter.
    private static VectorRegisterSet ReadsOfWokenLanes(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect, int exit)
    {
        var sources = instruction.Sources;
        if (exit > 0 && instruction.Opcode == "VCndmaskB32" && instruction.Control is null or Gen5Vop3Control && !effect.FullWrites.IsEmpty &&
            sources.Count is 2 or 3 && sources[1].Kind == Gen5OperandKind.VectorRegister && sources[0] != sources[1] &&
            (sources.Count == 2 ? Vcc : sources[2].Kind == Gen5OperandKind.ScalarRegister ? sources[2].Value : uint.MaxValue) == (uint)exit - 1)
        {
            return effect.Reads.Except(default(VectorRegisterSet).With(sources[1].Value));
        }

        return effect.Reads;
    }

    // The WwmTags before an instruction of a whole-wave section, where every lane runs: a register it replaces is read no
    // more, and a tag whose mask (an SGPR or the VGPR lane it is parked in) it writes goes to Wwm.
    private static Tag[]? CarryWwmTags(Tag[] tags, Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect,
        UInt128 written, bool spilledMasks, ref VectorRegisterSet wwm)
    {
        var parks = instruction.Opcode == "VWritelaneB32" && Gen5LaneSpillAnalysis.TryGetSpillSlot(instruction, out var vector, out var lane)
            ? SpillSlots + (vector * 64) + (lane & 31) : (uint?)null;
        var replaced = ReplacedVectors(instruction, effect);
        List<Tag>? kept = null;
        foreach (var tag in tags)
        {
            var registers = tag.Registers.Except(effect.FullWrites);
            if (registers.IsEmpty)
            {
                continue;
            }

            var lost = tag.Sgpr < SpillSlots ? (written & TagBits(tag.Sgpr, spilledMasks)) != UInt128.Zero
                : parks is { } slot ? slot == tag.Sgpr
                : replaced.Contains((tag.Sgpr - SpillSlots) / 64);
            if (lost)
            {
                wwm = wwm.Union(registers);
            }
            else
            {
                (kept ??= []).Add(tag with { Registers = registers });
            }
        }

        return kept?.ToArray();
    }

    // The VGPRs an instruction writes, with the second one of a V_SWAP.
    private static VectorRegisterSet ReplacedVectors(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect) =>
        instruction.Opcode == "VSwapB32" && instruction.Sources is [{ Kind: Gen5OperandKind.VectorRegister } swapped, ..]
            ? effect.Writes.With(swapped.Value) : effect.Writes;

    private static bool IsBounded(Gen5MaskOperand operand) => operand.Kind is Gen5MaskOperandKind.Exec or Gen5MaskOperandKind.Zero;

    // The S_AND of two SGPR masks whose second one is the better bound: the last write of it above is a mask the analysis
    // follows (a saved EXEC, a copy, a reload), and that of the first is not. Only a choice between two bounds that both
    // hold, so the nearest write in program order is good enough.
    private static HashSet<int> SecondMaskTells(IReadOnlyList<Gen5ShaderInstruction> instructions, bool wave32, bool singleMasks)
    {
        const int Reach = 1024;
        var result = new HashSet<int>();
        for (var index = 0; index < instructions.Count; index++)
        {
            if (instructions[index].Opcode == (wave32 ? "SAndB32" : "SAndB64") && instructions[index].Sources is
                    [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } first, { Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } second] &&
                !Followed(index, first.Value) && Followed(index, second.Value))
            {
                result.Add(index);
            }
        }

        return result;

        bool Followed(int from, uint mask)
        {
            for (var at = from - 1; at >= Math.Max(from - Reach, 0); at--)
            {
                var instruction = instructions[at];
                if ((ScalarWrites(instruction, singleMasks) & Bit(mask)) == UInt128.Zero)
                {
                    continue;
                }

                return instruction.Opcode is "VReadlaneB32" || instruction.Opcode.Contains("Saveexec", StringComparison.Ordinal) ||
                    (Gen5MaskOp.TryDecode(instruction, wave32, out var operation, singleMasks) && !instruction.Opcode.StartsWith("VCmp", StringComparison.Ordinal) &&
                        operation.A.Kind != Gen5MaskOperandKind.Unknown);
            }

            return false;
        }
    }

    // How a write of EXEC changes the active lanes, the SGPR pair bounding any lane it turns
    // on, and the destination of a SAVEEXEC. boundedLanes: also for EXEC made of two saved masks, S & T or S & ~T: a lane
    // it turns on is set in S. The waterfall loops of a per-lane resource end with one (S_AND_SAVEEXEC S, T; body;
    // S_ANDN2 EXEC, S, T; S_CBRANCH_EXECNZ), and without a bound each made every register live in it Any.
    private static (ExecKind Kind, uint? Source, uint? Saved) ClassifyExec(
        Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect, bool wave32, bool boundedLanes, bool secondMask)
    {
        if (effect.Exec == Gen5VectorObservationAnalysis.ExecEffect.None)
        {
            return (ExecKind.None, null, null);
        }

        var opcode = instruction.Opcode;
        uint? saved = opcode.Contains("Saveexec", StringComparison.Ordinal) &&
            instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } destination, ..] &&
            (opcode.EndsWith("B32", StringComparison.Ordinal) ? wave32 : !wave32 || opcode.EndsWith("B64", StringComparison.Ordinal))
            ? destination.Value
            : null;
        if (opcode.StartsWith("SAndn1Saveexec", StringComparison.Ordinal) ||
            effect.Exec == Gen5VectorObservationAnalysis.ExecEffect.Narrowing)
        {
            // ~S0 & EXEC, S0 & EXEC, a compare or V_CMPX: a subset of EXEC.
            return (ExecKind.Narrow, null, saved);
        }

        // A full-width mask only: a 32-bit write in a wave64 keeps EXEC_HI.
        var fullWidth = wave32 || opcode.EndsWith("B64", StringComparison.Ordinal);
        var sources = instruction.Sources;
        uint? source = null;
        if (fullWidth)
        {
            if (opcode is "SOrSaveexecB64" or "SOrSaveexecB32" or "SXorSaveexecB64" or "SXorSaveexecB32" or
                    "SAndn2SaveexecB64" or "SAndn2SaveexecB32" &&
                sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } maskSource])
            {
                // S0 | EXEC, S0 ^ EXEC, S0 & ~EXEC: a lane turned on is set in S0.
                source = maskSource.Value;
            }
            else if (instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }])
            {
                source = opcode switch
                {
                    "SMovB64" or "SMovB32" when sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } moved] => moved.Value,
                    "SOrB64" or "SOrB32" or "SXorB64" or "SXorB32" when sources.Count == 2 => OtherThanExec(sources),
                    "SAndn2B64" or "SAndn2B32" when sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } kept, { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }] => kept.Value,
                    "SAndB64" or "SAndB32" when secondMask && sources is [_, { Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } other] => other.Value,
                    "SAndn2B64" or "SAndn2B32" or "SAndB64" or "SAndB32" when boundedLanes &&
                        sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } combined, _] => combined.Value,
                    _ => null,
                };
            }
        }

        return (ExecKind.Reactivate, source, saved);
    }

    private static uint? OtherThanExec(IReadOnlyList<Gen5Operand> sources) =>
        sources switch
        {
            [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }, { Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } other] => other.Value,
            [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } other, { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }] => other.Value,
            _ => null,
        };

    // NestedMasks. A guard on a write under a narrowed EXEC keeps the register's old value for
    // the lanes EXEC has off; it may go only when none of those lanes reads that old value on
    // any path before writing the register again. Observed is that set of registers, and a tag
    // bounds the lanes it is about by a saved mask. Guest compilers nest a save/narrow/restore
    // per condition inside the outer bounds check:
    //     S_MOV_B64 s[8:9], EXEC      ; save
    //     V_CMPX ...                  ; narrow (the inner region)
    //     ...                         ; writes here
    //     S_MOV_B64 EXEC, s[8:9]      ; restore: the lanes turned on are bounded by s[8:9]
    // Backwards, the restore tags what is Live after it with s[8:9]; the narrowing puts every
    // Observed register into Live (the lanes it turns off are active before it); and at the save
    // the lanes the tag bounds are exactly the lanes active there, so nothing they read is
    // observed by a lane inactive there: their reads are in Live, which a later write that
    // covers them kills (a write under EXEC covers every lane active there, the lanes bounded by
    // the tag among them). Without this rule the save is just a write of s[8:9], which turns the
    // tag into Any (lanes unknown), and Any is never killed: every register live after any inner
    // region stays observed up to the top of the program, and every write in the outer region
    // keeps its guard. S_AND_SAVEEXEC already ended its tag this way; the rule extends it to the
    // other writes whose value is a subset of EXEC at that point. Proof: a tag on a pair after an
    // instruction bounds the lanes inactive after it that may read its registers by the pair's
    // value; the instruction leaves EXEC alone and puts a subset of EXEC in the pair, so those
    // lanes are inactive and active at once: there are none. A lane bounded by the pair that reads
    // the registers later is active here, and its read is in Live (a narrowing on the way moved
    // Observed into Live; a write that kills them in Live covers it, since it is active there).
    // An ELSE ends its source's tag the same way (IsElse): the lanes of the source that it turns
    // off were on before it. The lanes the ELSE turns on are tagged with what is Live after it, so
    // a value the THEN side writes stays guarded when the ELSE side reads it before writing it.
    //
    // What still keeps a guard: a register Live where EXEC may turn lanes on (a restore, an
    // ELSE's S_ANDN2/S_XOR, a loop's back edge into a wider EXEC, a whole-wave entry) becomes
    // Observed above it, tagged or Any; a cross-lane read (DPP, V_READLANE, permlanes, LDS
    // swizzles and permutes, an image instruction with implicit derivatives) reads every lane;
    // a loop-carried register reaches the back edge's Observed through the loop head's union;
    // memory and export instructions and mask writes are never elided (only pure ALU writes are
    // planned); and an SGPR pair overwritten by anything else still turns its tag into Any.
    private static uint? SubsetOfExecDestination(Gen5ShaderInstruction instruction, bool wave32)
    {
        var opcode = instruction.Opcode;
        if (!(wave32 ? opcode.EndsWith("B32", StringComparison.Ordinal) : opcode.EndsWith("B64", StringComparison.Ordinal)) ||
            instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } destination])
        {
            return null;
        }

        var sources = instruction.Sources;
        var subset = opcode switch
        {
            "SMovB64" or "SMovB32" => sources is [var moved] && IsExec(moved),
            "SAndB64" or "SAndB32" => sources.Count == 2 && (IsExec(sources[0]) || IsExec(sources[1])),
            "SAndn2B64" or "SAndn2B32" => sources.Count == 2 && IsExec(sources[0]),
            "SCselectB64" or "SCselectB32" => sources.Count == 2 &&
                ((IsExec(sources[0]) && IsZero(sources[1])) || (IsZero(sources[0]) && IsExec(sources[1])) ||
                 (IsExec(sources[0]) && IsExec(sources[1]))),
            _ => false,
        };
        return subset ? destination.Value : null;
    }

    // The EXEC writes ClassifyExec takes a source from that set EXEC to the source with the lanes of
    // EXEC cleared or flipped (S_ANDN2 S, EXEC; S_XOR; S_ANDN2_SAVEEXEC; S_XOR_SAVEEXEC).
    private static bool IsElse(Gen5ShaderInstruction instruction) =>
        instruction.Opcode is "SAndn2B64" or "SAndn2B32" ? instruction.Sources is [_, var cleared] && IsExec(cleared) :
        instruction.Opcode is "SXorB64" or "SXorB32" or "SAndn2SaveexecB64" or "SAndn2SaveexecB32" or "SXorSaveexecB64" or "SXorSaveexecB32";

    private static bool IsExec(Gen5Operand operand) => operand is { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow };

    // Inline constant 128 is 0.
    private static bool IsZero(Gen5Operand operand) => operand is { Kind: Gen5OperandKind.EncodedConstant, Value: 128 };

    // S_MOV of a whole mask into another SGPR pair (not EXEC).
    private static (uint Destination, uint Source)? MaskMove(Gen5ShaderInstruction instruction, bool wave32) =>
        (instruction.Opcode == "SMovB64" || (wave32 && instruction.Opcode == "SMovB32")) &&
        instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } destination] &&
        instruction.Sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } source]
            ? (destination.Value, source.Value)
            : null;

    // The SGPRs this instruction writes, EXEC aside; all of them when the decoder does not
    // name its destination.
    public static UInt128 ScalarWrites(Gen5ShaderInstruction instruction) => ScalarWrites(instruction, singleWrites: false);

    // singleWrites: a mask a vector instruction writes is one SGPR (a 32-lane wave whose backend leaves the next alone).
    public static UInt128 ScalarWrites(Gen5ShaderInstruction instruction, bool singleWrites)
    {
        var opcode = instruction.Opcode;
        if (opcode.StartsWith("SMovrel", StringComparison.Ordinal))
        {
            return UInt128.MaxValue;
        }

        var wide = opcode.StartsWith('S') &&
            (opcode.EndsWith("B64", StringComparison.Ordinal) ||
             opcode.EndsWith("U64", StringComparison.Ordinal) ||
             opcode.EndsWith("I64", StringComparison.Ordinal));
        UInt128 written = 0;
        foreach (var destination in instruction.Destinations)
        {
            if (destination.Kind == Gen5OperandKind.ScalarRegister)
            {
                written |= Bit(destination.Value) | (wide ? Bit(destination.Value + 1) : 0);
            }
        }

        if (opcode.StartsWith('V'))
        {
            var scalarDestination = opcode.StartsWith("VCmpx", StringComparison.Ordinal) ? null : instruction.Control switch
            {
                Gen5Vop3Control control => control.ScalarDestination,
                Gen5SdwaControl control => control.ScalarDestination,
                _ => null,
            };
            if (scalarDestination is { } sdst)
            {
                written |= TagBits(sdst, singleWrites);
            }
            else if (Gen5SourceOperands.WritesVccUnnamed(instruction))
            {
                // VOPC compares and VOP2 carries write VCC without naming it.
                written |= TagBits(Vcc, singleWrites);
            }
        }

        return written & ~(Bit(ExecLow) | Bit(ExecHigh));
    }

    private static UInt128 TagBits(uint sgpr) => Bit(sgpr) | Bit(sgpr + 1);

    // single: a mask is one SGPR (a 32-lane wave), and what the next one holds has nothing to do with it.
    private static UInt128 TagBits(uint sgpr, bool single) => single ? Bit(sgpr) : TagBits(sgpr);

    // Moves the tag of the SGPR a V_READLANE loads to the lane it loads from, and the tag of a lane a V_WRITELANE writes to
    // the SGPR it takes: the value each names before the instruction (see SpilledMasks). Null when there is none to move.
    private static Tag? FollowSpill(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect,
        ref Tag[] tags, ref VectorRegisterSet any)
    {
        var parked = Gen5LaneSpillAnalysis.TryGetSpillSlot(instruction, out var vector, out var lane);
        var slot = SpillSlots + (vector * 64) + (lane & 31);
        if (instruction.Opcode == "VReadlaneB32")
        {
            return parked && instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } loaded, ..] &&
                TryRemoveTag(ref tags, loaded.Value, out var reloaded)
                ? new Tag(slot, reloaded) : null;
        }

        if (instruction.Opcode == "VWritelaneB32" && parked)
        {
            if (!TryRemoveTag(ref tags, slot, out var written))
            {
                return null;
            }

            switch (instruction.Sources[0])
            {
                case { Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow } source:
                    return new Tag(source.Value, written);
                case var source when IsExec(source) || IsZero(source):
                    // The lanes active here, or none.
                    return null;
                default:
                    any = any.Union(written);
                    return null;
            }
        }

        // Every other write of the VGPR, a V_WRITELANE to a lane chosen at run time among them.
        var replaced = ReplacedVectors(instruction, effect);
        if (!replaced.IsEmpty)
        {
            foreach (var tag in tags)
            {
                if (tag.Sgpr >= SpillSlots && replaced.Contains((tag.Sgpr - SpillSlots) / 64))
                {
                    any = any.Union(tag.Registers);
                    TryRemoveTag(ref tags, tag.Sgpr, out _);
                }
            }
        }

        return null;
    }

    private static UInt128 Bit(uint register) => register < 128 ? UInt128.One << (int)register : 0;

    private static bool TryRemoveTag(ref Tag[] tags, uint sgpr, out VectorRegisterSet registers)
    {
        for (var index = 0; index < tags.Length; index++)
        {
            if (tags[index].Sgpr == sgpr)
            {
                registers = tags[index].Registers;
                tags = [.. tags[..index], .. tags[(index + 1)..]];
                return true;
            }
        }

        registers = default;
        return false;
    }

    private static Tag[] WithTag(Tag[] tags, uint sgpr, VectorRegisterSet registers)
    {
        if (registers.IsEmpty)
        {
            return tags;
        }

        for (var index = 0; index < tags.Length; index++)
        {
            if (tags[index].Sgpr == sgpr)
            {
                var copy = (Tag[])tags.Clone();
                copy[index] = new Tag(sgpr, tags[index].Registers.Union(registers));
                return copy;
            }

            if (tags[index].Sgpr > sgpr)
            {
                return [.. tags[..index], new Tag(sgpr, registers), .. tags[index..]];
            }
        }

        return [.. tags, new Tag(sgpr, registers)];
    }

    private static Tag[] UnionTags(Tag[] left, Tag[] right)
    {
        if (left.Length == 0)
        {
            return right;
        }

        var result = left;
        foreach (var tag in right)
        {
            result = WithTag(result, tag.Sgpr, tag.Registers);
        }

        return result;
    }
}
