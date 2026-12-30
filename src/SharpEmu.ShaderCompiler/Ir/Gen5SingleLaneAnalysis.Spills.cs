// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

// Three things a pixel program does that look as if it needed its wave and do not.
//
// FollowsSpills: a compiler out of SGPRs parks scalars in the lanes of a VGPR, saved masks among them. V_WRITELANE and
// V_READLANE with constant lanes are then moves to and from the backend's copy (Gen5LaneSpillAnalysis), and a mask is still one
// when it comes back. What the lanes of such a VGPR hold is another matter in either form: the VGPR counts as different from the
// moment a scalar is parked until an instruction every running lane takes part in replaces it whole, and any other read of it
// in between refuses the program.
//
// SkipsUnread: a value no reader asks for may be anything. An instruction counts as a reader only when something it makes is read
// itself, down to a vector instruction, a memory access, a branch or the end of the program. The last word of a sampler is no
// read: the samplers are resolved from the program's resources, and no backend looks at the registers. Compilers for this GPU
// put a mask of quads there (S_QUADMASK of a compare, shifted to the word's reserved bits).
//
// BallotsNumbers: with real lanes a scalar instruction that needs a mask of the wave gets it from a ballot of the lanes' bits,
// if the mask has no bit of a lane that does not run. The rest of the program keeps the bits. A VCCZ branch of the wave on a mask
// that has such bits (compilers skip a body by `condition | ~exec`) is told about them: they are all alike, and above the lane's
// own bit in its register. Only S_WQM of such a mask gives them bits that the register does not show.
public static partial class Gen5SingleLaneAnalysis
{
    // The border colour's index, reserved bits and the border colour's type are in the fourth.
    private const uint SamplerWordsRead = 3;

    private static bool IsSamplerField(Gen5ShaderInstruction instruction, int index) =>
        instruction.Encoding == Gen5ShaderEncoding.Mimg && instruction.Control is Gen5ImageControl && index >= 1 &&
        index == instruction.Sources.Count - 1 && instruction.Sources[^1].Kind == Gen5OperandKind.ScalarRegister &&
        instruction.Sources[^2].Kind == Gen5OperandKind.ScalarRegister && Gen5ImageOpcodes.UsesSampler(instruction.Opcode);

    private sealed partial class Analysis
    {
        private readonly HashSet<uint> _unread = [];
        private readonly Dictionary<uint, IReadOnlyList<Gen5MaskNumber>> _maskNumbers = [];
        // The VGPRs scalars are parked in: the slot of each says whether its lanes hold the same in both forms.
        private readonly List<uint> _parked = [];
        private readonly Dictionary<uint, (VectorRegisterSet Reads, VectorRegisterSet Replaced)> _vectors = [];
        private readonly HashSet<uint> _absentBranches = [];
        private bool? _losesAbsentLanes;
        private int _firstParked = FirstCopy;
        private int _slotCount = FirstCopy;

        // The copies of parked scalars are followed in either kind of program. What may read the VGPR itself is another question:
        // FollowsSpills for pixel programs, Gen5SingleLaneAnalysis.Compute.cs for compute.
        private bool FollowsCopies => layout.FollowsSpills || layout.Compute;

        // A compute program's masks have no such bits, or its branch is refused: nothing says what a number read as a mask left there.
        private void NoteAbsentLanes(Gen5ShaderInstruction branch)
        {
            if (layout.Compute)
            {
                return;
            }

            _losesAbsentLanes ??= instructions.Any(static instruction =>
                instruction.Encoding is Gen5ShaderEncoding.Sop1 && TryDecode(instruction, out var operation) &&
                operation.Logic == Logic.WholeQuad && instruction.Destinations[0].Value != ExecLo);
            if (layout.CrossLanes && layout.BallotsNumbers && !_losesAbsentLanes.Value)
            {
                _absentBranches.Add(branch.Pc);
            }
        }

        private static bool IsWritelane(Gen5ShaderInstruction instruction) =>
            instruction.Opcode.StartsWith("VWritelane", StringComparison.Ordinal);

        private static bool IsScalarAlu(Gen5ShaderInstruction instruction) => instruction.Encoding is Gen5ShaderEncoding.Sop1 or
            Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopc or Gen5ShaderEncoding.Sopk;

        private void FindParkedRegisters()
        {
            if (!FollowsCopies)
            {
                return;
            }

            _firstParked = _slotCount = FirstCopy + (spills?.CopyCount ?? 0);
            CheckSlotCount();
            if (!layout.FollowsSpills)
            {
                return;
            }

            foreach (var instruction in instructions)
            {
                if (!IsWritelane(instruction))
                {
                    continue;
                }

                if (instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } destination, ..] ||
                    instruction.Sources.Count < 2 || instruction.Sources[0].Kind == Gen5OperandKind.VectorRegister)
                {
                    throw Refuse(instruction, "a write of another lane the analysis does not describe");
                }

                if (!_parked.Contains(destination.Value))
                {
                    _parked.Add(destination.Value);
                }
            }

            _slotCount = _firstParked + _parked.Count;
            CheckSlotCount();

            if (_parked.Count == 0)
            {
                return;
            }

            var all = new VectorRegisterSet(UInt128.MaxValue, UInt128.MaxValue);
            foreach (var instruction in instructions)
            {
                if (!IsScalar(instruction) && !IsWritelane(instruction) && SpillRead(instruction) is null)
                {
                    var isDescribed = instruction.Opcode == "VMovrelsB32"
                        ? Gen5VectorObservationAnalysis.TryDescribeRelativeRead(
                            instruction, relativeOffsets?.Invoke().GetValueOrDefault(instruction.Pc), out var effect)
                        : Gen5VectorObservationAnalysis.TryDescribeExact(instruction, out effect);
                    _vectors[instruction.Pc] = isDescribed
                        ? (effect.Reads.Union(effect.CrossReads), effect.FullWrites)
                        : (all, default);
                }
            }
        }

        private void CheckSlotCount()
        {
            if (_slotCount > SlotSet.Capacity)
            {
                throw new RefusedException($"{_slotCount - FirstCopy} parked scalars");
            }
        }

        /// <summary>The slot of the copy a V_WRITELANE updates.</summary>
        private int? SpillWrite(Gen5ShaderInstruction instruction) =>
            FollowsCopies && spills is not null && spills.CopyWrites.TryGetValue(instruction.Pc, out var copy) ? FirstCopy + copy : null;

        /// <summary>The slot of the copy a V_READLANE reads instead of a lane.</summary>
        private int? SpillRead(Gen5ShaderInstruction instruction) =>
            FollowsCopies && spills is not null && spills.CopyReads.TryGetValue(instruction.Pc, out var copy) &&
            LaneRead(instruction) is not null
                ? FirstCopy + copy
                : null;

        private int ParkedSlot(Gen5ShaderInstruction writelane) => _firstParked + _parked.IndexOf(writelane.Destinations[0].Value);

        private bool TransferSpill(Gen5ShaderInstruction instruction, Holds[] state, bool check)
        {
            if (SpillRead(instruction) is { } copy)
            {
                var value = state[copy];
                var destination = (int)instruction.Destinations[0].Value;
                if (destination == ExecLo)
                {
                    if (check && !IsMask(value))
                    {
                        throw Refuse(instruction, "EXEC set from a number");
                    }

                    // EXEC keeps the bits of the running lanes only.
                    value = value == Holds.Zero || !IsMask(value) || layout.Compute ? value : (Shape.Of(value) with { IsClean = true }).Holds;
                }

                Write(instruction, destination, value, state, check);
                return true;
            }

            if (!FollowsCopies || !IsWritelane(instruction))
            {
                return false;
            }

            if (layout.Compute && check)
            {
                CheckParkedNumber(instruction, state);
            }

            var parked = Operand(instruction.Sources[0], state).Low;
            if (SpillWrite(instruction) is { } slot)
            {
                state[slot] = parked;
            }

            // Real lanes hold the same number after it. On its own a fragment does not know which lane it is.
            if (layout.FollowsSpills && (!layout.CrossLanes || !IsData(parked) || !IsData(Operand(instruction.Sources[1], state).Low)))
            {
                state[ParkedSlot(instruction)] = Holds.Neither;
            }

            return true;
        }

        private void CheckParked(Gen5ShaderInstruction instruction, Holds[] state)
        {
            for (var index = 0; index < _parked.Count; index++)
            {
                if (state[_firstParked + index] == Holds.Neither && _vectors[instruction.Pc].Reads.Contains(_parked[index]))
                {
                    throw Refuse(instruction, "a read of a register scalars are parked in");
                }
            }
        }

        private void ReplaceParked(Gen5ShaderInstruction instruction, Holds[] state)
        {
            for (var index = 0; index < _parked.Count; index++)
            {
                if (Shape.Of(state[ExecLo]).IsFull && _vectors[instruction.Pc].Replaced.Contains(_parked[index]))
                {
                    state[_firstParked + index] = Holds.Data;
                }
            }
        }

        private void ReadParked(Gen5ShaderInstruction instruction, ref SlotSet reads)
        {
            for (var index = 0; index < _parked.Count; index++)
            {
                if (_vectors[instruction.Pc].Reads.Contains(_parked[index]))
                {
                    reads.Add(_firstParked + index);
                }
            }
        }

        private bool AccessSpill(Gen5ShaderInstruction instruction, ref SlotSet reads, ref SlotSet writes)
        {
            if (SpillRead(instruction) is { } copy)
            {
                reads.Add(copy);
                writes.Add((int)instruction.Destinations[0].Value);
                return true;
            }

            if (!FollowsCopies || !IsWritelane(instruction))
            {
                return false;
            }

            for (var source = 0; source < 2; source++)
            {
                if (instruction.Sources[source] is { Kind: Gen5OperandKind.ScalarRegister, Value: < Scc and not Null } register)
                {
                    reads.Add((int)register.Value);
                }
                else if (instruction.Sources[source] is { Kind: Gen5OperandKind.EncodedConstant, Value: 253 })
                {
                    reads.Add(Scc);
                }
            }

            if (SpillWrite(instruction) is { } slot)
            {
                writes.Add(slot);
            }

            return true;
        }

        /// <summary>A lane that is off meets a spill or a reload, which do not ask EXEC.</summary>
        private bool FollowSpillOff(Gen5ShaderInstruction instruction, int[] bits, in SlotSet clean, ref SlotSet writes)
        {
            if (SpillRead(instruction) is { } copy)
            {
                var destination = (int)instruction.Destinations[0].Value;
                var bit = bits[copy];
                // As for any other mask that goes into EXEC.
                var isWhole = !layout.CrossLanes || bit == ClearBit || (bit >= 0 && clean.Contains(bit));
                bits[destination] = destination == ExecHi && !layout.Compute ? ClearBit : destination == ExecLo && !isWhole ? UnknownBit : bit;
                writes.Add(destination);
                return true;
            }

            if (!FollowsCopies || !IsWritelane(instruction))
            {
                return false;
            }

            if (SpillWrite(instruction) is { } slot)
            {
                bits[slot] = Bit(instruction, 0, 0, bits);
                writes.Add(slot);
            }

            if (layout.FollowsSpills)
            {
                bits[ParkedSlot(instruction)] = UnknownBit;
                writes.Add(ParkedSlot(instruction));
            }

            return true;
        }

        private bool TransferUnread(Gen5ShaderInstruction instruction, Holds[] state)
        {
            if (!_unread.Contains(instruction.Pc))
            {
                return false;
            }

            Access(instruction, out _, out var writes);
            if (layout.FollowsSpills && IsWritelane(instruction))
            {
                writes.Add(ParkedSlot(instruction));
            }

            for (var slot = 0; slot < _slotCount; slot++)
            {
                if (writes.Contains(slot))
                {
                    state[slot] = slot is ExecHi or Null ? Holds.Zero : Holds.Neither;
                }
            }

            return true;
        }

        /// <summary>Whether the instruction gets the wave's number for a slot that holds the lane's bit. In a pixel program that is
        /// a scalar instruction, in a compute program any, and SCC stays the number there.</summary>
        private bool BallotsNumber(Gen5ShaderInstruction instruction, int slot, Holds[] state, bool check)
        {
            if (!layout.CrossLanes || !layout.BallotsNumbers || !(layout.Compute || IsScalarAlu(instruction)) || !IsLaneMask(state[slot]) ||
                !Shape.Of(state[slot]).IsClean)
            {
                return false;
            }

            if (check)
            {
                AddNumber(_maskNumbers, instruction, slot);
            }

            if (layout.Compute && slot == Scc)
            {
                state[Scc] = Holds.Data;
            }

            return true;
        }

        private void AddNumber(Dictionary<uint, IReadOnlyList<Gen5MaskNumber>> conversions, Gen5ShaderInstruction instruction, int slot)
        {
            // Both forms of a register cannot stand in it for one instruction.
            var other = ReferenceEquals(conversions, _maskNumbers) ? _numberMasks : _maskNumbers;
            if (other.TryGetValue(instruction.Pc, out var others) && others.Any(number => number.Register == slot))
            {
                throw Refuse(instruction, "one register as a number and as a lane mask");
            }

            var numbers = conversions.TryGetValue(instruction.Pc, out var known) ? (List<Gen5MaskNumber>)known : [];
            conversions[instruction.Pc] = numbers;
            if (!numbers.Exists(number => number.Register == slot))
            {
                Access(instruction, out _, out var writes);
                numbers.Add(new Gen5MaskNumber(slot, writes.Contains(slot) || (layout.Compute && slot == Scc)));
            }
        }

        /// <summary>Whether a bitwise operation of numbers and lane masks is one of numbers, with a ballot for each mask.</summary>
        private bool MixesNumbers(
            Gen5ShaderInstruction instruction, MaskOperation operation, Holds a, Holds b, Holds[] state, bool check)
        {
            if (!layout.CrossLanes || !layout.BallotsNumbers || operation.SavesExec || operation.WritesExecToo ||
                operation.Logic is not (>= Logic.And and <= Logic.Select) || instruction.Sources.Count < 2)
            {
                return false;
            }

            Span<Holds> operands = [a, b];
            for (var index = 0; index < 2; index++)
            {
                if (!IsData(operands[index]) && !(instruction.Sources[index].Kind == Gen5OperandKind.ScalarRegister &&
                    BallotsNumber(instruction, (int)instruction.Sources[index].Value, state, check: false)))
                {
                    return false;
                }
            }

            for (var index = 0; index < 2; index++)
            {
                if (!IsData(operands[index]))
                {
                    BallotsNumber(instruction, (int)instruction.Sources[index].Value, state, check);
                }
            }

            return true;
        }

        /// <summary>Which slots are read behind the start of each block, and with SkipsUnread which instructions make nothing
        /// that is.</summary>
        private void FindLive()
        {
            var accesses = new (SlotSet Reads, SlotSet Writes, SlotSet Makes, bool IsPure)[instructions.Count];
            for (var index = 0; index < instructions.Count; index++)
            {
                var instruction = instructions[index];
                Access(instruction, out var reads, out var writes);
                var makes = writes;
                var isSpill = layout.FollowsSpills && IsWritelane(instruction);
                if (isSpill)
                {
                    // Not a write of the whole register, so what it held before may still be read.
                    makes.Add(ParkedSlot(instruction));
                }

                accesses[index] = (reads, writes, makes,
                    layout.SkipsUnread && (isSpill || SpillRead(instruction) is not null || (IsScalarAlu(instruction) && IsDescribed(instruction))));
            }

            var atExit = LiveAtExit();
            for (var changed = true; changed;)
            {
                changed = false;
                for (var number = _blocks.Count - 1; number >= 0; number--)
                {
                    changed |= _blocks[number].LiveIn.UnionWith(FollowLive(number, atExit, accesses, note: false));
                }
            }

            for (var number = 0; number < _blocks.Count; number++)
            {
                FollowLive(number, atExit, accesses, note: true);
            }
        }

        private SlotSet FollowLive(
            int number, in SlotSet atExit, (SlotSet Reads, SlotSet Writes, SlotSet Makes, bool IsPure)[] accesses, bool note)
        {
            SlotSet live = default;
            foreach (var successor in _blocks[number].Successors)
            {
                live.UnionWith(successor == Exit ? atExit : _blocks[successor].LiveIn);
            }

            for (var index = _blocks[number].End - 1; index >= _blocks[number].Start; index--)
            {
                ref readonly var access = ref accesses[index];
                if (access.IsPure && !live.Overlaps(access.Makes))
                {
                    if (note)
                    {
                        _unread.Add(instructions[index].Pc);
                    }

                    continue;
                }

                live = live.Except(access.Writes);
                live.UnionWith(access.Reads);
            }

            return live;
        }
    }
}
