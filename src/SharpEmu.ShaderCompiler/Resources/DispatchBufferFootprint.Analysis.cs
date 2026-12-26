// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

public static partial class DispatchBufferFootprint
{
    /// <summary>
    /// A program prepared for the evaluation, once: its instructions as steps over the registers that can matter, and which
    /// words of the user data those are.
    /// </summary>
    /// <remarks>
    /// A register matters when an access's address, a branch or EXEC depends on it. The others (what a store writes, a pointer
    /// only scalar loads go through) take no part: states that differ in them alone are one state, and a proof holds whatever
    /// they are. A base address that is only ever copied to the place an access takes it from (<see cref="BaseWords"/>) is
    /// carried as the number of its word, so the proof holds for every base too. A title that allocates its constants
    /// linearly changes both with every dispatch.
    /// </remarks>
    internal sealed partial class Analysis
    {
        private const int VectorBase = 128;
        private const int SccRegister = VectorBase + 256;
        private const int RegisterCount = SccRegister + 1;
        private const int ExecLow = 126, ExecHigh = 127, VccLow = 106, VccHigh = 107;

        private enum StepKind : byte
        {
            // Nothing in it matters.
            Skip,
            End, Refuse, Branch,
            // What it writes becomes unknown (Always, Masked).
            Unknown,
            // SCC from a comparison.
            Compare,
            // VCMPX: EXEC becomes unknown unless no lane is active.
            UnknownExec,
            Access,
            // Scalar operations.
            Move, Not, Select, SetBit, ShiftOneAdd, Scalar,
            // Vector operations.
            ReadFirstLane, VectorMove, Join, Vector, ShiftAdd, ShiftOr, Float,
        }

        private enum BranchKind : byte { Always, Scc0, Scc1, ExecZero, ExecNotZero }

        // A register (a slot of the state once prepared; -1: none) or a constant.
        private struct Source
        {
            public int Slot;
            public Word Value;
            public static Source Constant(Word value) => new() { Slot = -1, Value = value };
            public static Source Register(int register) => new() { Slot = register };
        }

        private struct Step
        {
            public StepKind Kind;
            public BranchKind Branch;
            public WordOperation Operation;
            public WordComparison Comparison;
            public FloatOperation Float;
            public bool InvertRight, InvertResult, SetsScc;
            public uint Pc;
            // Steps, -1 when no instruction is there.
            public int Next, Target;
            // The second word of a 64-bit scalar operation: AHigh, BHigh and DestinationHigh.
            public Source A, B, C, AHigh, BHigh;
            public int Destination, DestinationHigh;
            // Written with unknown values besides the destination: in every lane, and in the active ones.
            public int[] Always, Masked;
            // An access: A and AHigh are the first two words of its buffer, D the last, B the index, C the VGPR offset and BHigh
            // the scalar one. Bytes is what comes on top of them; 0 for a form that is not followed.
            public Source D;
            public uint Bytes;
        }

        private readonly Step[] _steps;
        // The slot of each register in the state, -1 for one that does not matter.
        private readonly int[] _slots = new int[RegisterCount];
        private readonly int _slotCount;
        private readonly uint _userDataBase;

        /// <summary>The words of the user data a proof depends on, in order.</summary>
        public int[] KeyWords { get; }

        /// <summary>The words that are base addresses and nothing else: a proof holds for any value of them.</summary>
        public int[] BaseWords { get; }

        /// <summary>Whether the number of a group matters. If not one group stands for all of them.</summary>
        public bool ReadsGroup(Dispatch dispatch) => dispatch.Registers.WorkGroupXRegister is < 106 and var register && _slots[register] >= 0;

        /// <summary>A bounded access: from the base address on, whose low word is word <paramref name="BaseWord"/> of the user data
        /// (in <paramref name="Base"/> when that is negative).</summary>
        internal readonly record struct Bound(int BaseWord, ulong Base, ulong Size)
        {
            public bool TryResolve(IReadOnlyList<uint> userData, out Span span)
            {
                span = new(BaseWord < 0 ? Base : Base | userData[BaseWord], Size);
                return Size <= 0x1_0000_0000_0000ul - span.Base;
            }
        }

        public static bool Supports(Dispatch dispatch) =>
            dispatch.GroupsX is not (0 or > 256) && dispatch.GroupsY == 1 && dispatch.GroupsZ == 1 &&
            dispatch.ThreadsX is not (0 or > 1024) && dispatch.ThreadsY == 1 && dispatch.ThreadsZ == 1 &&
            dispatch.WaveSize is 32 or 64 && dispatch.ThreadIdCount == 1 && !dispatch.Registers.ThreadGroupSizeRegister.HasValue;

        public static Analysis? TryCreate(Gen5ShaderProgram program, uint userDataBase, int userDataCount, IReadOnlySet<uint> accesses)
        {
            if (program.IsFusedProgram || program.FunctionBufferAccesses.Count != 0 || userDataBase + (ulong)userDataCount > 106 ||
                program.Instructions.Count == 0 || program.Instructions.Count > 2048)
            {
                return null;
            }

            var indices = new Dictionary<uint, int>(program.Instructions.Count);
            for (var index = 0; index < program.Instructions.Count; index++)
            {
                if (!indices.TryAdd(program.Instructions[index].Pc, index))
                {
                    return null;
                }
            }

            var steps = new Step[program.Instructions.Count];
            for (var index = 0; index < steps.Length; index++)
            {
                var instruction = program.Instructions[index];
                ref var step = ref steps[index];
                step.Destination = step.DestinationHigh = -1;
                step.Always = step.Masked = [];
                step.A = step.B = step.C = step.D = step.AHigh = step.BHigh = Source.Constant(Word.Unknown);
                step.Pc = instruction.Pc;
                step.Next = indices.GetValueOrDefault(instruction.Pc + ((uint)instruction.Words.Count * 4), -1);
                step.Target = -1;
                if (!TryPrepare(ref step, instruction, accesses, indices))
                {
                    step = step with { Kind = StepKind.Refuse, Destination = -1, DestinationHigh = -1, Always = [], Masked = [] };
                }
            }

            return new Analysis(steps, userDataBase, userDataCount);
        }

        private Analysis(Step[] steps, uint userDataBase, int userDataCount)
        {
            _steps = steps;
            _userDataBase = userDataBase;
            var matters = FindRegistersThatMatter(steps);
            var bases = FindBases(steps, matters);
            _slots.AsSpan().Fill(-1);
            for (var register = 0; register < RegisterCount; register++)
            {
                if (matters[register])
                {
                    _slots[register] = _slotCount++;
                }
            }

            var keys = new List<int>();
            var baseWords = new List<int>();
            for (var word = 0; word < userDataCount; word++)
            {
                if (matters[userDataBase + word])
                {
                    (bases[userDataBase + word] ? baseWords : keys).Add(word);
                }
            }

            KeyWords = [.. keys];
            BaseWords = [.. baseWords];
            _carriesBases = new bool[_slotCount];
            for (var register = 0; register < RegisterCount; register++)
            {
                if (_slots[register] >= 0)
                {
                    _carriesBases[_slots[register]] = bases[register];
                }
            }

            for (var index = 0; index < steps.Length; index++)
            {
                ref var step = ref steps[index];
                if (IsPure(step.Kind) && !WritesAny(in step, matters))
                {
                    step.Kind = StepKind.Skip;
                }

                Map(ref step.A);
                Map(ref step.B);
                Map(ref step.C);
                Map(ref step.D);
                Map(ref step.AHigh);
                Map(ref step.BHigh);
                step.Destination = step.Destination < 0 ? -1 : _slots[step.Destination];
                step.DestinationHigh = step.DestinationHigh < 0 ? -1 : _slots[step.DestinationHigh];
                step.SetsScc &= _slots[SccRegister] >= 0;
                step.Always = [.. step.Always.Select(register => _slots[register]).Where(static slot => slot >= 0)];
                step.Masked = [.. step.Masked.Select(register => _slots[register]).Where(static slot => slot >= 0)];
            }

            void Map(ref Source source)
            {
                if (source.Slot >= 0)
                {
                    // A source of a step that does not matter may have no slot; it is not read.
                    source.Slot = _slots[source.Slot];
                }
            }
        }

        // Slots that carry the number of a user data word instead of its value.
        private readonly bool[] _carriesBases;

        // Steps with no effect but on what they write.
        private static bool IsPure(StepKind kind) => kind is not (StepKind.End or StepKind.Refuse or StepKind.Branch or StepKind.Access);

        private static bool WritesAny(in Step step, bool[] registers)
        {
            if ((step.Destination >= 0 && registers[step.Destination]) || (step.DestinationHigh >= 0 && registers[step.DestinationHigh]) ||
                (step.SetsScc && registers[SccRegister]))
            {
                return true;
            }

            return Array.Exists(step.Always, register => registers[register]) || Array.Exists(step.Masked, register => registers[register]);
        }

        // What addresses, branches and EXEC are made from. EXEC always matters: it says whether an access happens, and which
        // lanes a vector write reaches.
        private static bool[] FindRegistersThatMatter(Step[] steps)
        {
            var matters = new bool[RegisterCount];
            matters[ExecLow] = matters[ExecHigh] = true;
            foreach (ref readonly var step in steps.AsSpan())
            {
                if (step.Kind == StepKind.Branch && step.Branch is BranchKind.Scc0 or BranchKind.Scc1)
                {
                    matters[SccRegister] = true;
                }
                else if (step.Kind == StepKind.Access)
                {
                    MarkSources(in step, matters);
                }
            }

            for (var changed = true; changed;)
            {
                changed = false;
                for (var index = steps.Length - 1; index >= 0; index--)
                {
                    ref readonly var step = ref steps[index];
                    if (IsPure(step.Kind) && WritesAny(in step, matters))
                    {
                        changed |= MarkSources(in step, matters);
                    }
                }
            }

            return matters;
        }

        private static bool MarkSources(in Step step, bool[] matters)
        {
            var changed = Mark(in step.A) | Mark(in step.B) | Mark(in step.C) | Mark(in step.D) | Mark(in step.AHigh) | Mark(in step.BHigh);
            if (step.Kind == StepKind.Select && !matters[SccRegister])
            {
                matters[SccRegister] = changed = true;
            }

            return changed;

            bool Mark(in Source source)
            {
                if (source.Slot < 0 || matters[source.Slot])
                {
                    return false;
                }

                matters[source.Slot] = true;
                return true;
            }
        }

        // The registers that hold a base address word of the user data or nothing: written by a copy of another of them alone,
        // read by such a copy or as the low word of an access's base alone.
        private static bool[] FindBases(Step[] steps, bool[] matters)
        {
            var bases = new bool[RegisterCount];
            for (var register = 0; register < ExecLow; register++)
            {
                bases[register] = matters[register];
            }

            bool changed;
            do
            {
                changed = false;
                foreach (ref readonly var step in steps.AsSpan())
                {
                    if (step.Kind == StepKind.Move)
                    {
                        Copy(step.A, step.Destination);
                        Copy(step.AHigh, step.DestinationHigh);
                        continue;
                    }

                    if (step.Kind == StepKind.Access)
                    {
                        Drop(step.AHigh.Slot);
                    }
                    else if (IsPure(step.Kind) && !WritesAny(in step, matters))
                    {
                        // Reads nothing that matters, and writes nothing.
                        continue;
                    }
                    else
                    {
                        Drop(step.A.Slot);
                        Drop(step.AHigh.Slot);
                    }

                    Drop(step.B.Slot);
                    Drop(step.C.Slot);
                    Drop(step.D.Slot);
                    Drop(step.BHigh.Slot);
                    Drop(step.Destination);
                    Drop(step.DestinationHigh);
                    Array.ForEach(step.Always, Drop);
                    Array.ForEach(step.Masked, Drop);
                }
            }
            while (changed);

            return bases;

            void Copy(Source from, int to)
            {
                if (to < 0 || !matters[to])
                {
                    return;
                }

                if (from.Slot < 0 || !bases[from.Slot])
                {
                    Drop(to);
                }
                else if (!bases[to])
                {
                    Drop(from.Slot);
                }
            }

            void Drop(int register)
            {
                if (register >= 0 && bases[register])
                {
                    bases[register] = false;
                    changed = true;
                }
            }
        }
    }
}
