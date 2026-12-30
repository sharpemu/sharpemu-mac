// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>What the analysis may take as given when the program starts.</summary>
/// <param name="GroupSize">The threads of a compute group on each axis: v0, v1 and v2 hold the thread's place in it. Null
/// when these registers hold something else.</param>
/// <param name="Wave32">A lane mask is one SGPR, and V_MBCNT_HI counts nothing.</param>
/// <param name="AllLanesLaunch">Every lane that has a thread starts with its EXEC bit set.</param>
public readonly record struct Gen5UnsignedRangeEntry((uint X, uint Y, uint Z)? GroupSize, bool Wave32, bool AllLanesLaunch);

/// <summary>
/// Upper and lower bounds of registers read as unsigned numbers, where the program itself proves them: constants, masks,
/// shifts, sums that cannot wrap, bit fields, the thread's place in its group, minima, and comparisons that dominate the
/// read through a branch or through EXEC. A bound is about the lanes EXEC has on at the instruction, and only about those:
/// a backend may leave anything in a register of a lane that is off and does not read it back.
///
/// It runs forward over the program until nothing changes. A register that keeps growing round a loop is given up after a few
/// rounds and comes back only to what the loop's own test leaves of it, so an induction variable without a proven bound
/// has none.
/// Only registers a wanted operand can depend on are followed; a program without one costs a scan.
/// </summary>
public static partial class Gen5UnsignedRangeAnalysis
{
    private const uint ExecLow = 126;
    private const uint ExecHigh = 127;
    private const uint Vcc = 106;
    private const int ScalarCount = 128;
    private const int RegisterCount = ScalarCount + 256;

    // How often a block's entry may grow before its moving bounds are given up, and how often the bounds are then tried again.
    private const int GrowthsBeforeWidening = 3;
    private const int NarrowingPasses = 4;

    // Past this many registers times blocks the program is left without bounds rather than translated slowly.
    private const int MaxCells = 1 << 22;

    /// <summary>
    /// The bounds of the operands <paramref name="wanted"/> names (an instruction and one of its register operands), by the
    /// instruction's pc and the operand. An operand of which nothing is known is left out.
    /// </summary>
    public static IReadOnlyDictionary<(uint Pc, Gen5Operand Operand), Gen5UnsignedRange> Analyze(
        Gen5ShaderProgram program, Gen5UnsignedRangeEntry entry, Func<Gen5ShaderInstruction, Gen5Operand?> wanted)
    {
        var found = new Dictionary<(uint, Gen5Operand), Gen5UnsignedRange>();
        var instructions = program.Instructions;
        var requests = new Dictionary<int, Gen5Operand>();
        for (var index = 0; index < instructions.Count; index++)
        {
            // A computed jump can land anywhere.
            if (instructions[index].Opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64" or "SCbranchJoin" or "SCbranchGFork" or "SCbranchIFork")
            {
                return found;
            }

            if (wanted(instructions[index]) is { } operand && KeyOf(operand) >= 0)
            {
                requests.Add(index, operand);
            }
        }

        if (requests.Count == 0 || Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return found;
        }

        var flow = new Flow(program, entry, successors, requests);
        if (flow.Run())
        {
            foreach (var (index, operand) in requests)
            {
                if (flow.Found.TryGetValue(index, out var range) && !range.IsAny)
                {
                    found[(instructions[index].Pc, operand)] = range;
                }
            }
        }

        return found;
    }

    // A register's number in one space: the SGPRs, then the VGPRs. -1 for a constant and for EXEC.
    private static int KeyOf(Gen5Operand operand) => operand.Kind switch
    {
        Gen5OperandKind.ScalarRegister when operand.Value < ExecLow => (int)operand.Value,
        Gen5OperandKind.VectorRegister when operand.Value < 256 => ScalarCount + (int)operand.Value,
        _ => -1,
    };

    /// <summary>One side of a comparison: the value it had then, and the register that still holds it (-1: none does).</summary>
    private readonly record struct Side(int Register, Gen5UnsignedRange Value);

    /// <summary>A comparison that held. Of a lane mask it held in every lane the mask has on; <see cref="Exact"/> says that
    /// it failed in every running lane the mask has off, which ends when a lane that was off comes back.</summary>
    private readonly record struct Fact(uint Mask, Gen5Relation Relation, bool Signed, Side Left, Side Right, bool Exact);

    private sealed class State(int registers)
    {
        public readonly Gen5UnsignedRange[] Active = new Gen5UnsignedRange[registers];

        /// <summary>The lanes that are off and may come back, while there are any (<see cref="HasIdle"/>).</summary>
        public readonly Gen5UnsignedRange[] Idle = new Gen5UnsignedRange[registers];
        public bool HasIdle;

        /// <summary>What a set SCC says; a clear one says the opposite.</summary>
        public Fact? Scc;
        public Fact[] Masks = [];

        public void CopyFrom(State other)
        {
            (HasIdle, Scc, Masks) = (other.HasIdle, other.Scc, other.Masks);
            other.Active.CopyTo(Active, 0);
            if (HasIdle)
            {
                other.Idle.CopyTo(Idle, 0);
            }
        }

        public bool SameAs(State other) =>
            HasIdle == other.HasIdle && Scc == other.Scc && Masks.AsSpan().SequenceEqual(other.Masks) &&
            Active.AsSpan().SequenceEqual(other.Active) && (!HasIdle || Idle.AsSpan().SequenceEqual(other.Idle));

        /// <summary>Keeps what holds on the other path too; with widen a bound that moved is given up. Whether anything changed.</summary>
        public bool Join(State other, bool widen)
        {
            var changed = Join(Active, other.Active, widen);
            if (other.HasIdle)
            {
                if (HasIdle)
                {
                    changed |= Join(Idle, other.Idle, widen);
                }
                else
                {
                    other.Idle.CopyTo(Idle, 0);
                    HasIdle = changed = true;
                }
            }

            if (Scc is not null && Scc != other.Scc)
            {
                Scc = null;
                changed = true;
            }

            if (Masks.Length != 0 && !Masks.AsSpan().SequenceEqual(other.Masks))
            {
                var kept = Masks.Intersect(other.Masks).ToArray();
                changed |= kept.Length != Masks.Length;
                Masks = kept;
            }

            return changed;
        }

        private static bool Join(Gen5UnsignedRange[] known, Gen5UnsignedRange[] other, bool widen)
        {
            var changed = false;
            for (var slot = 0; slot < known.Length; slot++)
            {
                if (known[slot] == other[slot])
                {
                    continue;
                }

                var joined = widen ? Gen5UnsignedRange.Widen(known[slot], other[slot]) : Gen5UnsignedRange.Union(known[slot], other[slot]);
                changed |= joined != known[slot];
                known[slot] = joined;
            }

            return changed;
        }
    }

    private sealed partial class Flow
    {
        private readonly IReadOnlyList<Gen5ShaderInstruction> _instructions;
        private readonly Gen5UnsignedRangeEntry _entry;
        private readonly int[][] _successors;
        private readonly Dictionary<int, Gen5Operand> _requests;

        // The instructions every launched lane runs.
        private readonly bool[] _execFull;

        // The slot of a followed register, or -1; and the registers in slot order.
        private readonly int[] _slots = new int[RegisterCount];
        private readonly List<int> _registers = [];

        // The first instruction of each block, ascending, and the block that starts at an instruction (-1: none).
        private readonly List<int> _starts = [];
        private readonly int[] _blockAt;
        private State?[] _entries = [];

        // States no block holds any more.
        private readonly Stack<State> _spare = new();

        // What each instruction does to the followed registers, once an instruction has been reached.
        private readonly Transfer?[] _transfers;

        public Flow(Gen5ShaderProgram program, Gen5UnsignedRangeEntry entry, int[][] successors, Dictionary<int, Gen5Operand> requests)
        {
            _instructions = program.Instructions;
            _entry = entry;
            _successors = successors;
            _requests = requests;
            // Where every launched lane runs, none is left behind with an older value.
            _execFull = new bool[_instructions.Count];
            if (entry.AllLanesLaunch)
            {
                var full = Gen5ExecFullAnalysis.Analyze(program, entry.Wave32, trackLaneSpills: true, trackWholeWave: true);
                for (var index = 0; index < _execFull.Length; index++)
                {
                    _execFull[index] = full.Contains(_instructions[index].Pc);
                }
            }

            _transfers = new Transfer?[_instructions.Count];
            _blockAt = new int[_instructions.Count];
            Array.Fill(_blockAt, -1);
            Array.Fill(_slots, -1);
        }

        public Dictionary<int, Gen5UnsignedRange> Found { get; } = [];

        public bool Run()
        {
            FollowRegisters();
            FindBlocks();
            if ((long)_starts.Count * _registers.Count > MaxCells)
            {
                return false;
            }

            _entries = new State?[_starts.Count];
            _entries[0] = EntryState();
            // Where no block ran twice nothing was widened, and every entry is what its paths make of it.
            if (Grow())
            {
                for (var pass = 0; pass < NarrowingPasses && Narrow(); pass++)
                {
                }
            }

            for (var block = 0; block < _starts.Count; block++)
            {
                if (_entries[block] is { } state)
                {
                    foreach (var (_, left) in RunBlock(block, Copy(state), record: true))
                    {
                        _spare.Push(left);
                    }
                }
            }

            return true;
        }

        // The registers a wanted operand can be made of, whatever the order the program writes them in, and those a
        // comparison sets against one of them.
        private void FollowRegisters()
        {
            void Follow(Gen5Operand operand)
            {
                var key = KeyOf(operand);
                if (key >= 0 && _slots[key] < 0)
                {
                    _slots[key] = _registers.Count;
                    _registers.Add(key);
                }
            }

            foreach (var operand in _requests.Values)
            {
                Follow(operand);
            }

            var compares = new List<(Gen5Operand Left, Gen5Operand Right)>();
            var computed = new List<Gen5ShaderInstruction>();
            foreach (var instruction in _instructions)
            {
                if (TryDecodeCompare(instruction, out _, out _, out var left, out var right))
                {
                    compares.Add((left, right));
                }
                else if (instruction.Destinations is [var destination] && KeyOf(destination) >= 0 && IsComputed(instruction))
                {
                    computed.Add(instruction);
                }
            }

            for (var known = -1; known != _registers.Count;)
            {
                known = _registers.Count;
                foreach (var (left, right) in compares)
                {
                    if (SlotOf(left) >= 0 || SlotOf(right) >= 0)
                    {
                        Follow(left);
                        Follow(right);
                    }
                }

                foreach (var instruction in computed)
                {
                    if (SlotOf(instruction.Destinations[0]) >= 0)
                    {
                        foreach (var source in instruction.Sources)
                        {
                            Follow(source);
                        }
                    }
                }
            }
        }

        private State Copy(State state)
        {
            if (!_spare.TryPop(out var copy))
            {
                copy = new State(_registers.Count);
            }

            copy.CopyFrom(state);
            return copy;
        }

        private int SlotOf(Gen5Operand operand) => KeyOf(operand) is >= 0 and var key ? _slots[key] : -1;

        private void FindBlocks()
        {
            var starts = new bool[_instructions.Count];
            starts[0] = true;
            for (var index = 0; index < _instructions.Count; index++)
            {
                if (_successors[index] is [var next] && next == index + 1)
                {
                    continue;
                }

                foreach (var successor in _successors[index])
                {
                    starts[successor] = true;
                }

                if (index + 1 < starts.Length)
                {
                    starts[index + 1] = true;
                }
            }

            for (var index = 0; index < starts.Length; index++)
            {
                if (starts[index])
                {
                    _blockAt[index] = _starts.Count;
                    _starts.Add(index);
                }
            }
        }

        private State EntryState()
        {
            var state = new State(_registers.Count) { HasIdle = !_entry.AllLanesLaunch };
            for (var slot = 0; slot < _registers.Count; slot++)
            {
                var range = Gen5UnsignedRange.Any;
                if (_entry.GroupSize is { } size && _registers[slot] is >= ScalarCount and < ScalarCount + 3)
                {
                    var threads = (_registers[slot] - ScalarCount) switch { 0 => size.X, 1 => size.Y, _ => size.Z };
                    range = Gen5UnsignedRange.Between(0, Math.Max(threads, 1) - 1);
                }

                state.Active[slot] = state.Idle[slot] = range;
            }

            return state;
        }

        // Up from nothing to a state every path agrees with. Whether a block had to run again.
        private bool Grow()
        {
            var growths = new int[_starts.Count];
            var ran = new bool[_starts.Count];
            var again = false;
            var pending = new SortedSet<int> { 0 };
            while (pending.Count != 0)
            {
                var block = pending.Min;
                pending.Remove(block);
                again |= ran[block];
                ran[block] = true;
                foreach (var (successor, state) in RunBlock(block, Copy(_entries[block]!), record: false))
                {
                    if (_entries[successor] is not { } known)
                    {
                        _entries[successor] = state;
                        pending.Add(successor);
                        continue;
                    }

                    // Only what comes round a loop: every loop has an edge back, and past its head the loop's test has
                    // bounded the counter, which widening would undo.
                    if (known.Join(state, widen: successor <= block && growths[successor] >= GrowthsBeforeWidening))
                    {
                        growths[successor]++;
                        pending.Add(successor);
                    }

                    _spare.Push(state);
                }
            }

            return again;
        }

        // Down again: every entry holds all states that can reach it, so what its predecessors make of theirs does too.
        // That brings back the bounds widening gave up although a test in the loop keeps them.
        private bool Narrow()
        {
            var next = new State?[_starts.Count];
            next[0] = EntryState();
            for (var block = 0; block < _starts.Count; block++)
            {
                if (_entries[block] is not { } entry)
                {
                    continue;
                }

                foreach (var (successor, state) in RunBlock(block, Copy(entry), record: false))
                {
                    if (next[successor] is { } known)
                    {
                        known.Join(state, widen: false);
                        _spare.Push(state);
                    }
                    else
                    {
                        next[successor] = state;
                    }
                }
            }

            var changed = false;
            for (var block = 0; block < _starts.Count; block++)
            {
                if (_entries[block] is { } entry)
                {
                    changed |= next[block] is { } narrowed && !narrowed.SameAs(entry);
                    _spare.Push(entry);
                }
            }

            _entries = next;
            return changed;
        }

        // The states this block hands to the blocks after it. With record, notes the wanted operands on the way.
        private List<(int Successor, State State)> RunBlock(int block, State state, bool record)
        {
            var index = _starts[block];
            for (; ; index++)
            {
                if (_execFull[index])
                {
                    state.HasIdle = false;
                }

                if (record && _requests.TryGetValue(index, out var operand))
                {
                    Found[index] = Read(state, operand);
                }

                var successors = _successors[index];
                if (successors is not [var next] || next != index + 1 || _blockAt[next] >= 0)
                {
                    var branch = _instructions[index];
                    Step(state, index);
                    if (successors.Length < 2)
                    {
                        if (successors.Length == 0)
                        {
                            _spare.Push(state);
                            return [];
                        }

                        return [(_blockAt[successors[0]], state)];
                    }

                    // The successors list the branch's target first.
                    var fallen = Copy(state);
                    AssumeBranch(state, branch, taken: true);
                    AssumeBranch(fallen, branch, taken: false);
                    return [(_blockAt[successors[0]], state), (_blockAt[successors[1]], fallen)];
                }

                Step(state, index);
            }
        }

        private Gen5UnsignedRange Read(State state, Gen5Operand operand)
        {
            if (TryConstant(operand, out var constant))
            {
                return Gen5UnsignedRange.Constant(constant);
            }

            var slot = SlotOf(operand);
            return slot >= 0 ? state.Active[slot] : Gen5UnsignedRange.Any;
        }

        private void AssumeBranch(State state, Gen5ShaderInstruction branch, bool taken)
        {
            switch (branch.Opcode)
            {
                case "SCbranchScc0" or "SCbranchScc1" when state.Scc is { } fact:
                    Assume(state, fact, holds: branch.Opcode == "SCbranchScc1" == taken, perLane: false);
                    break;
                // No lane of the mask: the comparison failed in every lane that runs.
                case "SCbranchVccz" or "SCbranchVccnz" when branch.Opcode == "SCbranchVccz" == taken &&
                        SingleFact(state, Vcc) is { Exact: true } fact:
                    Assume(state, fact, holds: false, perLane: true);
                    break;
            }
        }

        // A mask's one comparison, or null when it stands for several or none: only of one does "off" say "failed".
        private static Fact? SingleFact(State state, uint mask)
        {
            Fact? single = null;
            foreach (var fact in state.Masks)
            {
                if (fact.Mask == mask)
                {
                    if (single is not null)
                    {
                        return null;
                    }

                    single = fact;
                }
            }

            return single;
        }

        // What holds in every running lane bounds a VGPR there. It says nothing of an SGPR: there may be no such lane.
        private void Assume(State state, in Fact fact, bool holds, bool perLane)
        {
            var relation = holds ? fact.Relation : Opposite(fact.Relation);
            Bound(state, fact.Left, relation, fact.Right.Value, fact.Signed, perLane);
            Bound(state, fact.Right, Mirrored(relation), fact.Left.Value, fact.Signed, perLane);
        }

        private void Bound(State state, Side side, Gen5Relation relation, Gen5UnsignedRange other, bool signed, bool perLane)
        {
            if (side.Register >= (perLane ? ScalarCount : 0) && _slots[side.Register] is >= 0 and var slot)
            {
                state.Active[slot] = state.Active[slot].Where(relation, other, signed);
            }
        }

        /// <summary>What an instruction does, apart from the values it does it with. A program's blocks run many times.</summary>
        private sealed class Transfer
        {
            /// <summary>The register whose value Compute may know, or -1.</summary>
            public int Target = -1;

            /// <summary>The followed VGPRs it may write: in the running lanes, or in any lane with <see cref="AllLanes"/>.</summary>
            public int[] Vectors = [];
            public bool AllLanes;

            public int[] Scalars = [];
            public UInt128 Written;
            public bool WritesScc;
            public Gen5VectorObservationAnalysis.ExecEffect Exec;
            public bool Compares;
            public Gen5Relation Relation;
            public bool Signed;
            public Gen5Operand Left;
            public Gen5Operand Right;
            public uint Mask;

            /// <summary>Whether it writes a lane mask made of others.</summary>
            public bool MovesMask;

            public bool Nothing;
        }

        private Transfer Describe(Gen5ShaderInstruction instruction)
        {
            var transfer = new Transfer
            {
                Written = WrittenScalars(instruction),
                WritesScc = Gen5ReadOrderAnalysis.WritesScc(instruction),
                Compares = TryDecodeCompare(instruction, out var relation, out var signed, out var left, out var right) &&
                    (SlotOf(left) >= 0 || SlotOf(right) >= 0),
                Relation = relation,
                Signed = signed,
                Left = left,
                Right = right,
                MovesMask = instruction.Opcode.StartsWith('S') &&
                    instruction.Opcode.EndsWith(_entry.Wave32 ? "B32" : "B64", StringComparison.Ordinal),
            };
            transfer.Mask = transfer.Compares ? CompareMask(instruction) : 0;
            var scalars = new List<int>();
            var vectors = new List<int>();
            var known = Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect);
            transfer.Exec = known ? effect.Exec : Gen5VectorObservationAnalysis.ExecEffect.None;
            // Without a description: a register chosen at run time, or more of them than the operands name. V_WRITELANE and
            // V_SWAP reach past the running lanes, or write what they read.
            transfer.AllLanes = !known || instruction.Opcode is "VWritelaneB32" or "VSwapB32";
            if (!transfer.AllLanes && instruction.Destinations is [var destination] && SlotOf(destination) >= 0 && IsComputed(instruction))
            {
                transfer.Target = KeyOf(destination);
            }

            var (first, width) = WrittenRun(instruction);
            foreach (var key in _registers)
            {
                if (key < ScalarCount)
                {
                    if ((transfer.Written & Gen5ExecFullAnalysis.Bit((uint)key)) != UInt128.Zero)
                    {
                        scalars.Add(key);
                    }

                    continue;
                }

                var register = (uint)(key - ScalarCount);
                if (!known || key == transfer.Target || effect.Writes.Contains(register) ||
                    (register >= first && register - first < width) ||
                    (transfer.AllLanes && instruction.Sources.Contains(Gen5Operand.Vector(register))))
                {
                    vectors.Add(key);
                }
            }

            transfer.Scalars = scalars.ToArray();
            transfer.Vectors = vectors.ToArray();
            // Any SGPR written counts, followed or not: it may be a lane mask that facts name.
            transfer.Nothing = vectors.Count == 0 && transfer.Written == UInt128.Zero && !transfer.WritesScc && !transfer.Compares &&
                !transfer.MovesMask && transfer.Exec == Gen5VectorObservationAnalysis.ExecEffect.None;
            return transfer;
        }

        private void Step(State state, int index)
        {
            var instruction = _instructions[index];
            var transfer = _transfers[index] ??= Describe(instruction);
            if (transfer.Nothing)
            {
                return;
            }

            var opcode = instruction.Opcode;
            var target = transfer.Target;
            var written = transfer.Written;

            // What the instruction makes, from the state before it.
            Gen5UnsignedRange? result = target >= 0 ? Compute(state, instruction) : null;
            Fact? compared = transfer.Compares
                ? new Fact(transfer.Mask, transfer.Relation, transfer.Signed, new Side(KeyOf(transfer.Left), Read(state, transfer.Left)),
                    new Side(KeyOf(transfer.Right), Read(state, transfer.Right)), Exact: true)
                : null;
            var maskTarget = ExecLow;
            var maskFacts = transfer.MovesMask ? MaskFacts(state, instruction, out maskTarget) : [];

            foreach (var key in transfer.Vectors)
            {
                // A lane that is off keeps its value: only the running ones change.
                var slot = _slots[key];
                state.Active[slot] = key == target && result is { } value ? value : Gen5UnsignedRange.Any;
                if (transfer.AllLanes)
                {
                    state.Idle[slot] = Gen5UnsignedRange.Any;
                }

                Forget(state, key);
            }

            WriteScalars(state, transfer, result);
            if (transfer.WritesScc)
            {
                state.Scc = null;
            }

            if (compared is { } sides && opcode.StartsWith('S'))
            {
                state.Scc = Surviving(sides, written);
            }

            if (transfer.Exec != Gen5VectorObservationAnalysis.ExecEffect.None)
            {
                ChangeExec(state, transfer.Exec);
            }

            if (compared is { } fact && opcode.StartsWith("VCmp", StringComparison.Ordinal))
            {
                if (fact.Mask == ExecLow)
                {
                    Assume(state, fact, holds: true, perLane: true);
                }
                else if (Surviving(fact, written) is { } kept)
                {
                    state.Masks = [.. state.Masks, kept];
                }
            }
            else if (maskTarget == ExecLow)
            {
                foreach (var known in maskFacts)
                {
                    Assume(state, known, holds: true, perLane: true);
                }
            }
            else if (maskFacts.Length != 0)
            {
                state.Masks = [.. state.Masks, .. maskFacts.Select(known => Surviving(known with { Mask = maskTarget }, written)).OfType<Fact>()];
            }
        }

        // The lanes a change of EXEC turns off keep what they have; those it turns on bring theirs.
        private void ChangeExec(State state, Gen5VectorObservationAnalysis.ExecEffect effect)
        {
            for (var slot = 0; slot < _registers.Count; slot++)
            {
                if (_registers[slot] < ScalarCount)
                {
                    continue;
                }

                var both = state.HasIdle ? Gen5UnsignedRange.Union(state.Active[slot], state.Idle[slot]) : state.Active[slot];
                state.Idle[slot] = both;
                if (effect == Gen5VectorObservationAnalysis.ExecEffect.Widening)
                {
                    state.Active[slot] = both;
                }
            }

            state.HasIdle = true;
            if (effect == Gen5VectorObservationAnalysis.ExecEffect.Widening && state.Masks.Any(static fact => fact.Exact))
            {
                state.Masks = state.Masks.Select(static fact => fact with { Exact = false }).ToArray();
            }
        }

        // The VGPRs from the first the instruction names to the last it may write.
        private static (uint First, uint Count) WrittenRun(Gen5ShaderInstruction instruction)
        {
            uint first = uint.MaxValue, last = 0;
            foreach (var destination in instruction.Destinations)
            {
                if (destination.Kind == Gen5OperandKind.VectorRegister)
                {
                    first = Math.Min(first, destination.Value);
                    last = Math.Max(last, destination.Value);
                }
            }

            // The width is the whole result's, from the first register: an address right behind it is not overwritten.
            return first == uint.MaxValue ? (0, 0) : (first, Math.Max(last - first + 1, Gen5LaneSpillAnalysis.VectorWriteWidth(instruction)));
        }

        // The SGPRs an instruction may write. S_CMPK names the register it reads as its destination.
        private static UInt128 WrittenScalars(Gen5ShaderInstruction instruction) =>
            instruction.Opcode.StartsWith("SMovrel", StringComparison.Ordinal) ? UInt128.MaxValue
            : instruction.Opcode.StartsWith("SCmpk", StringComparison.Ordinal) ? UInt128.Zero
            : Gen5LaneObservationAnalysis.ScalarWrites(instruction) |
                Gen5ExecFullAnalysis.WrittenScalars(instruction, Gen5ExecFullAnalysis.IsWide(instruction.Opcode), out _);

        private void WriteScalars(State state, Transfer transfer, Gen5UnsignedRange? result)
        {
            foreach (var key in transfer.Scalars)
            {
                state.Active[_slots[key]] = key == transfer.Target && result is { } value ? value : Gen5UnsignedRange.Any;
                Forget(state, key);
            }

            if (transfer.Written != UInt128.Zero)
            {
                foreach (var fact in state.Masks)
                {
                    if ((transfer.Written & MaskBits(fact.Mask)) != UInt128.Zero)
                    {
                        DropMasks(state, transfer.Written);
                        break;
                    }
                }
            }
        }

        private void DropMasks(State state, UInt128 written) =>
            state.Masks = state.Masks.Where(fact => (written & MaskBits(fact.Mask)) == UInt128.Zero).ToArray();

        private UInt128 MaskBits(uint mask) =>
            Gen5ExecFullAnalysis.Bit(mask) | (_entry.Wave32 ? UInt128.Zero : Gen5ExecFullAnalysis.Bit(mask + 1));

        // What is left of a comparison once the same instruction has written these SGPRs.
        private static Fact? Surviving(Fact fact, UInt128 written)
        {
            bool Lost(Side side) => side.Register is >= 0 and < ScalarCount &&
                (written & Gen5ExecFullAnalysis.Bit((uint)side.Register)) != UInt128.Zero;
            Fact? left = fact;
            if (Lost(fact.Left))
            {
                left = Without(fact, fact.Left.Register);
            }

            return left is { } known && Lost(known.Right) ? Without(known, known.Right.Register) : left;
        }

        // A register written since a comparison no longer holds what was compared; the other side's still may.
        private static void Forget(State state, int register)
        {
            if (state.Scc is { } scc && (scc.Left.Register == register || scc.Right.Register == register))
            {
                state.Scc = Without(scc, register);
            }

            foreach (var fact in state.Masks)
            {
                if (fact.Left.Register == register || fact.Right.Register == register)
                {
                    ForgetInMasks(state, register);
                    break;
                }
            }
        }

        private static void ForgetInMasks(State state, int register) =>
            state.Masks = state.Masks.Select(fact => Without(fact, register)).OfType<Fact>().ToArray();

        private static Fact? Without(Fact fact, int register)
        {
            fact = fact with
            {
                Left = fact.Left.Register == register ? fact.Left with { Register = -1 } : fact.Left,
                Right = fact.Right.Register == register ? fact.Right with { Register = -1 } : fact.Right,
            };
            return fact.Left.Register < 0 && fact.Right.Register < 0 ? null : fact;
        }

        // The comparisons that hold in every lane of the mask a scalar operation writes, and where it writes it.
        private Fact[] MaskFacts(State state, Gen5ShaderInstruction instruction, out uint target)
        {
            target = ExecLow;
            if (state.Masks.Length == 0)
            {
                return [];
            }

            var opcode = instruction.Opcode;
            var sources = instruction.Sources;
            switch (opcode[1..^3])
            {
                // EXEC = S0 & EXEC.
                case "AndSaveexec" when sources.Count == 1:
                    return Of(sources[0]);
                // EXEC = S0 & ~EXEC and ~S0 & EXEC.
                case "Andn2Saveexec" when sources.Count == 1:
                    return Of(sources[0]);
                case "Andn1Saveexec" when sources.Count == 1:
                    return Failed(sources[0]);
            }

            if (instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination] || destination.Value == ExecHigh)
            {
                return [];
            }

            target = destination.Value;
            return opcode[1..^3] switch
            {
                "Mov" when sources.Count == 1 => Of(sources[0]),
                "And" when sources.Count == 2 => Inexact(Of(sources[0]).Concat(Of(sources[1])), !IsExec(sources[0]) && !IsExec(sources[1])),
                // Lanes of S0 that S1 does not have: the ones S1's comparison failed in, if they were running then.
                "Andn2" when sources.Count == 2 => Inexact(
                    IsExec(sources[0]) ? Failed(sources[1]) : Of(sources[0]), true),
                _ => [],
            };

            Fact[] Of(Gen5Operand source) => source.Kind != Gen5OperandKind.ScalarRegister ? []
                : state.Masks.Where(fact => fact.Mask == source.Value).ToArray();
            Fact[] Failed(Gen5Operand source) =>
                source.Kind == Gen5OperandKind.ScalarRegister && SingleFact(state, source.Value) is { Exact: true } fact
                    ? [fact with { Relation = Opposite(fact.Relation), Exact = false }]
                    : [];
            static Fact[] Inexact(IEnumerable<Fact> facts, bool drop) =>
                facts.Select(fact => fact with { Exact = fact.Exact && !drop }).ToArray();
        }

        private static bool IsExec(Gen5Operand operand) => operand is { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow };
    }

    private static bool TryConstant(Gen5Operand operand, out uint value)
    {
        value = operand.Value;
        return operand.Kind == Gen5OperandKind.LiteralConstant ||
            operand.Kind == Gen5OperandKind.EncodedConstant && Gen5InlineConstants.TryDecode(operand.Value, out value);
    }

    private static Gen5Relation Opposite(Gen5Relation relation) => relation switch
    {
        Gen5Relation.Less => Gen5Relation.GreaterOrEqual,
        Gen5Relation.LessOrEqual => Gen5Relation.Greater,
        Gen5Relation.Equal => Gen5Relation.NotEqual,
        Gen5Relation.NotEqual => Gen5Relation.Equal,
        Gen5Relation.GreaterOrEqual => Gen5Relation.Less,
        _ => Gen5Relation.LessOrEqual,
    };

    // b relation a, for a relation b.
    private static Gen5Relation Mirrored(Gen5Relation relation) => relation switch
    {
        Gen5Relation.Less => Gen5Relation.Greater,
        Gen5Relation.LessOrEqual => Gen5Relation.GreaterOrEqual,
        Gen5Relation.GreaterOrEqual => Gen5Relation.LessOrEqual,
        Gen5Relation.Greater => Gen5Relation.Less,
        _ => relation,
    };
}
