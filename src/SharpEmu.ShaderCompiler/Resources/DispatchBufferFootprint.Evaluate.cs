// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.ShaderCompiler.Resources;

public static partial class DispatchBufferFootprint
{
    internal sealed partial class Analysis
    {
        /// <summary>The instructions one evaluation may take, over all groups. Each group has a limit of its own too.</summary>
        internal const int MaxSteps = 1_048_576;
        private const int MaxGroupSteps = 256_000;
        private const int MaxStates = 4096;

        // The states of one group: each is a step and the registers it is reached with. Kept per thread, so an evaluation
        // allocates nothing once the arrays are large enough.
        private sealed class States
        {
            private const int KeptWords = 1 << 18;
            private Word[] _words = [];
            private int[] _steps = new int[64];
            private int[] _hashes = new int[64];
            private int[] _links = new int[64];
            private int[] _buckets = new int[128];
            private readonly Stack<int> _pending = new();
            private int _width;

            public int Count { get; private set; }
            public Word[] Current { get; private set; } = [];

            public void Begin(int width)
            {
                if (_words.Length > KeptWords)
                {
                    _words = [];
                }

                _width = width;
                Count = 0;
                _pending.Clear();
                _buckets.AsSpan().Clear();
                if (Current.Length < width)
                {
                    Current = new Word[width];
                }

                Current.AsSpan(0, width).Fill(Word.Unknown);
            }

            // Keeps the current registers as reached at a step, unless they were before.
            public void Queue(int step)
            {
                var current = Current.AsSpan(0, _width);
                var hash = Hash(current, step);
                ref var bucket = ref _buckets[hash & (_buckets.Length - 1)];
                for (var state = bucket - 1; state >= 0; state = _links[state] - 1)
                {
                    if (_hashes[state] == hash && _steps[state] == step && Bytes(current).SequenceEqual(Bytes(At(state))))
                    {
                        return;
                    }
                }

                if (Count == _steps.Length)
                {
                    Array.Resize(ref _steps, Count * 2);
                    Array.Resize(ref _hashes, Count * 2);
                    Array.Resize(ref _links, Count * 2);
                    _buckets = new int[Count * 4];
                    for (var state = 0; state < Count; state++)
                    {
                        Link(state);
                    }
                }

                if ((Count + 1) * _width > _words.Length)
                {
                    Array.Resize(ref _words, Math.Max((Count + 1) * _width, _words.Length * 2));
                }

                _steps[Count] = step;
                _hashes[Count] = hash;
                Link(Count);
                current.CopyTo(_words.AsSpan(Count * _width));
                _pending.Push(Count++);
            }

            // Makes the state queued last the current one.
            public bool TryTake(out int step)
            {
                step = -1;
                if (!_pending.TryPop(out var state))
                {
                    return false;
                }

                step = _steps[state];
                At(state).CopyTo(Current);
                return true;
            }

            private void Link(int state)
            {
                ref var bucket = ref _buckets[_hashes[state] & (_buckets.Length - 1)];
                _links[state] = bucket;
                bucket = state + 1;
            }

            private Span<Word> At(int state) => _words.AsSpan(state * _width, _width);

            private static Span<byte> Bytes(Span<Word> words) => MemoryMarshal.AsBytes(words);

            private static int Hash(Span<Word> words, int step)
            {
                var hash = (ulong)(uint)step * 0x9E3779B97F4A7C15ul;
                foreach (var word in MemoryMarshal.Cast<Word, ulong>(words))
                {
                    hash = (System.Numerics.BitOperations.RotateLeft(hash, 23) ^ word) * 0x9E3779B97F4A7C15ul;
                }

                return (int)(hash >> 32);
            }
        }

        [ThreadStatic] private static States? t_states;

        /// <summary>
        /// Bounds each access over every path and lane of a dispatch, whatever memory holds. False: not bounded, or not within
        /// <paramref name="maxSteps"/> (<paramref name="exhausted"/>).
        /// </summary>
        public bool TryEvaluate(IReadOnlyList<uint> userData, Dispatch dispatch, bool refinedReciprocal, int maxSteps,
            Dictionary<uint, Bound> bounds, out bool exhausted)
        {
            exhausted = false;
            bounds.Clear();
            if (!Supports(dispatch))
            {
                return false;
            }

            var states = t_states ??= new States();
            var steps = 0;
            var groups = ReadsGroup(dispatch) ? dispatch.GroupsX : 1;
            var inFullWaves = dispatch.ThreadsX - (dispatch.ThreadsX % dispatch.WaveSize);
            for (uint group = 0; group < groups; group++)
            {
                // The full waves of a group start alike but for their threads, and stand for each other. The rest of its threads
                // are a wave that starts with fewer lanes, which a program can tell by its EXEC.
                if ((inFullWaves != 0 && !TryEvaluateWave(states, userData, dispatch, group, new Wave(dispatch, 0, inFullWaves), refinedReciprocal,
                        maxSteps, ref steps, bounds, out exhausted)) ||
                    (inFullWaves != dispatch.ThreadsX && !TryEvaluateWave(states, userData, dispatch, group,
                        new Wave(dispatch, inFullWaves, dispatch.ThreadsX), refinedReciprocal, maxSteps, ref steps, bounds, out exhausted)))
                {
                    return false;
                }
            }

            // A selected access can be unreachable for these inputs; its empty span needs no residency.
            return true;
        }

        // The threads a wave may hold, from First to before End, and the lanes it starts with.
        private readonly struct Wave
        {
            public readonly uint First, End, Low, High;
            // Some lanes never started. Nothing is known of the registers they have.
            public readonly bool Partial;
            private readonly bool _narrow;

            public Wave(Dispatch dispatch, uint first, uint end)
            {
                (First, End) = (first, end);
                var lanes = Math.Min(end - first, dispatch.WaveSize);
                Partial = lanes < dispatch.WaveSize;
                _narrow = dispatch.WaveSize == 32;
                Low = lanes >= 32 ? uint.MaxValue : (1u << (int)lanes) - 1;
                High = lanes >= 64 ? uint.MaxValue : lanes > 32 ? (1u << (int)(lanes - 32)) - 1 : 0;
            }

            // Whether an EXEC may name a lane that never started. The lanes are the lowest bits, so a mask that names no other
            // is no larger than theirs. In a wave32 EXEC_HI is a register like any other.
            public bool MayExceed(Word low, Word high) => Partial && (low.Max > Low || (!_narrow && high.Max > High));
        }

        private bool TryEvaluateWave(States states, IReadOnlyList<uint> userData, Dispatch dispatch, uint group, Wave wave, bool refinedReciprocal,
            int maxSteps, ref int steps, Dictionary<uint, Bound> bounds, out bool exhausted)
        {
            exhausted = false;
            states.Begin(_slotCount);
            if (!TryBegin(states.Current, userData, dispatch, group, wave))
            {
                return false;
            }

            states.Queue(0);
            var waveSteps = 0;
            while (states.TryTake(out var index))
            {
                while (true)
                {
                    // Groups have independent state. Bound each of their waves and the entire job separately.
                    if (++steps > maxSteps || ++waveSteps > MaxGroupSteps || states.Count > MaxStates)
                    {
                        exhausted = steps > maxSteps && maxSteps < MaxSteps;
                        return false;
                    }

                    if (index < 0)
                    {
                        return false;
                    }

                    ref readonly var step = ref _steps[index];
                    if (step.Kind == StepKind.End)
                    {
                        break;
                    }

                    if (step.Kind == StepKind.Branch)
                    {
                        // Both successors use the same deduplication: a loop whose paths have converged is followed once.
                        QueueSuccessors(states, in step, wave);
                        break;
                    }

                    if (step.Kind != StepKind.Skip && !TryExecute(states, in step, wave, refinedReciprocal, bounds))
                    {
                        return false;
                    }

                    index = step.Next;
                }
            }

            return true;
        }

        private bool TryBegin(Word[] registers, IReadOnlyList<uint> userData, Dispatch dispatch, uint group, Wave wave)
        {
            foreach (var word in KeyWords)
            {
                registers[_slots[_userDataBase + word]] = Word.Of(userData[word]);
            }

            foreach (var word in BaseWords)
            {
                registers[_slots[_userDataBase + word]] = Word.Of((uint)word);
            }

            if (!TrySetSystem(dispatch.Registers.WorkGroupXRegister, group) || !TrySetSystem(dispatch.Registers.WorkGroupYRegister, 0) ||
                !TrySetSystem(dispatch.Registers.WorkGroupZRegister, 0))
            {
                return false;
            }

            registers[_slots[ExecLow]] = Word.Of(wave.Low);
            registers[_slots[ExecHigh]] = Word.Of(wave.High);
            if (_slots[VectorBase] >= 0)
            {
                registers[_slots[VectorBase]] = new(wave.First, wave.End - 1);
            }

            if (_slots[SccRegister] >= 0)
            {
                registers[_slots[SccRegister]] = new(0, 1);
            }

            return true;

            bool TrySetSystem(uint? register, uint value)
            {
                if (register is not < 106 || _slots[register.Value] is not (>= 0 and var slot))
                {
                    return true;
                }

                registers[slot] = Word.Of(value);
                // It would be taken for the number of a word.
                return !_carriesBases[slot];
            }
        }

        // 0: no lane is active, 1: all that started are, 2: not known.
        private int Active(Word[] registers, Wave wave)
        {
            var low = registers[_slots[ExecLow]];
            var high = registers[_slots[ExecHigh]];
            return low.Max == 0 && high.Max == 0 ? 0 : low == Word.Of(wave.Low) && high == Word.Of(wave.High) ? 1 : 2;
        }

        private void QueueSuccessors(States states, in Step step, Wave wave)
        {
            var registers = states.Current;
            var condition = step.Branch switch
            {
                BranchKind.Always => Word.Of(1),
                BranchKind.Scc0 or BranchKind.Scc1 => registers[_slots[SccRegister]],
                _ => Active(registers, wave) switch { 0 => Word.Of(0), 1 => Word.Of(1), _ => new Word(0, 1) },
            };
            var want = step.Branch is BranchKind.Scc0 or BranchKind.ExecZero ? 0u : 1u;
            if (condition.Min <= want && condition.Max >= want)
            {
                if (step.Branch == BranchKind.ExecZero)
                {
                    ref var low = ref registers[_slots[ExecLow]];
                    ref var high = ref registers[_slots[ExecHigh]];
                    var exec = (low, high);
                    low = high = Word.Of(0);
                    states.Queue(step.Target);
                    (low, high) = exec;
                }
                else
                {
                    states.Queue(step.Target);
                }
            }

            if (!condition.Exact || condition.Min != want)
            {
                states.Queue(step.Next);
            }
        }

        private bool TryExecute(States states, in Step step, Wave wave, bool refinedReciprocal, Dictionary<uint, Bound> bounds)
        {
            var registers = states.Current;
            if (wave.MayExceed(registers[_slots[ExecLow]], registers[_slots[ExecHigh]]))
            {
                return false;
            }

            var active = Active(registers, wave);
            var a = Read(registers, in step.A);
            var b = Read(registers, in step.B);
            Word result;
            switch (step.Kind)
            {
                case StepKind.Unknown:
                    break;
                case StepKind.Access:
                    if (active != 0 && !TryBound(registers, in step, bounds))
                    {
                        return false;
                    }

                    break;
                case StepKind.Compare:
                    registers[_slots[SccRegister]] = Word.Compare(step.Comparison, a, b);
                    return true;
                case StepKind.UnknownExec:
                    // The lanes left are some of those there were.
                    registers[step.Destination] = new(0, registers[step.Destination].Max);
                    registers[step.DestinationHigh] = new(0, registers[step.DestinationHigh].Max);

                    return true;
                case StepKind.Move or StepKind.Not or StepKind.Select or StepKind.SetBit or StepKind.ShiftOneAdd or StepKind.Scalar:
                    // Every source is read before an overlapping pair is written.
                    result = Combine(in step, a, b, registers);
                    var high = step.DestinationHigh < 0 ? default
                        : Combine(in step, Read(registers, in step.AHigh), Read(registers, in step.BHigh), registers);
                    if (step.Destination >= 0)
                    {
                        registers[step.Destination] = result;
                    }

                    if (step.DestinationHigh >= 0)
                    {
                        registers[step.DestinationHigh] = high;
                    }

                    if (step.SetsScc)
                    {
                        registers[_slots[SccRegister]] = new(0, 1);
                    }

                    return true;
                case StepKind.ReadFirstLane:
                    // Undefined when no lane executes. Unknown also covers the implementation's inactive-lane behavior.
                    if (step.Destination >= 0)
                    {
                        registers[step.Destination] = active == 0 ? Word.Unknown : a;
                    }

                    break;
                case StepKind.Float:
                    if (!FloatResults(step.Float, a, b, refinedReciprocal, out var first, out var last))
                    {
                        return false;
                    }

                    // Retain correlation through integer reciprocal/division sequences. An interval here would lose it.
                    var before = step.Destination >= 0 ? registers[step.Destination] : default;
                    WriteUnknown(registers, in step, active);
                    for (var bits = first; bits < last; bits++)
                    {
                        WriteVector(registers, step.Destination, Word.Of(bits), before, active);
                        states.Queue(step.Next);
                    }

                    WriteVector(registers, step.Destination, Word.Of(last), before, active);
                    return true;
                default:
                    result = step.Kind switch
                    {
                        StepKind.VectorMove => a,
                        StepKind.Join => a.Join(b),
                        StepKind.Vector => Word.Binary(step.Operation, a, b),
                        StepKind.ShiftAdd => Word.Binary(WordOperation.Add, Word.Binary(WordOperation.ShiftLeft, a, b), Read(registers, in step.C)),
                        StepKind.ShiftOr => Word.Binary(WordOperation.Or, Word.Binary(WordOperation.ShiftLeft, a, b), Read(registers, in step.C)),
                        _ => Word.Unknown,
                    };
                    if (step.Kind == StepKind.Refuse)
                    {
                        return false;
                    }

                    if (step.Destination >= 0)
                    {
                        WriteVector(registers, step.Destination, result, registers[step.Destination], active);
                    }

                    break;
            }

            WriteUnknown(registers, in step, active);
            return true;
        }

        private static Word Read(Word[] registers, in Source source) => source.Slot >= 0 ? registers[source.Slot] : source.Value;

        private static void WriteUnknown(Word[] registers, in Step step, int active)
        {
            foreach (var slot in step.Always)
            {
                registers[slot] = Word.Unknown;
            }

            if (active != 0)
            {
                foreach (var slot in step.Masked)
                {
                    registers[slot] = Word.Unknown;
                }
            }
        }

        private static void WriteVector(Word[] registers, int slot, Word value, Word before, int active)
        {
            if (slot >= 0)
            {
                registers[slot] = active switch { 0 => before, 1 => value, _ => before.Join(value) };
            }
        }

        // One word of a scalar operation.
        private Word Combine(in Step step, Word a, Word b, Word[] registers)
        {
            switch (step.Kind)
            {
                case StepKind.Move:
                    return a;
                case StepKind.Not:
                    return a.Not();
                case StepKind.Select:
                    var condition = registers[_slots[SccRegister]];
                    return condition.Exact ? (condition.Min == 0 ? b : a) : a.Join(b);
                case StepKind.SetBit:
                    return Word.Binary(WordOperation.Or, Read(registers, in step.C), Word.Binary(WordOperation.ShiftLeft, Word.Of(1), a));
                case StepKind.ShiftOneAdd:
                    return Word.Binary(WordOperation.Add, Word.Binary(WordOperation.ShiftLeft, a, Word.Of(1)), b);
                default:
                    var result = Word.Binary(step.Operation, a, step.InvertRight ? b.Not() : b);
                    return step.InvertResult ? result.Not() : result;
            }
        }

        private bool TryBound(Word[] registers, in Step step, Dictionary<uint, Bound> bounds)
        {
            var low = Read(registers, in step.A);
            var high = Read(registers, in step.AHigh);
            var format = Read(registers, in step.D);
            if (step.Bytes == 0 || !low.Exact || !high.Exact || !format.Exact || (high.Min & 0x80000000) != 0 || (format.Min & (1u << 23)) != 0)
            {
                return false;
            }

            var stride = (high.Min >> 16) & 0x3FFF;
            var size = ((ulong)Read(registers, in step.B).Max * stride) + Read(registers, in step.C).Max + Read(registers, in step.BHigh).Max + step.Bytes;
            var carried = _carriesBases[step.A.Slot];
            var address = (carried ? 0 : low.Min) | ((ulong)(high.Min & 0xFFFF) << 32);
            // No modulo-address inference and no guessed cap: outside the analysis budget the caller reads the true count.
            if (size > DeviceAddressRangePlanner.MaxRangeBytes || size > 0x1_0000_0000_0000ul - address)
            {
                return false;
            }

            ref var bound = ref CollectionsMarshal.GetValueRefOrAddDefault(bounds, step.Pc, out var known);
            var word = carried ? (int)low.Min : -1;
            if (known && (bound.BaseWord != word || bound.Base != address))
            {
                return false;
            }

            bound = new(word, address, known ? Math.Max(size, bound.Size) : size);
            return true;
        }
    }
}
