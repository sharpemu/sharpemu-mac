// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

// What a wave32 compute program adds (MaskLayout.Compute): masks read as numbers, numbers read as masks, and scalars parked in
// VGPR lanes.
public static partial class Gen5SingleLaneAnalysis
{
    private sealed partial class Analysis
    {
        private readonly Dictionary<uint, IReadOnlySet<int>> _maskNumbers = [];
        private readonly Dictionary<uint, IReadOnlySet<int>> _numberMasks = [];
        private readonly HashSet<uint> _sccNumbers = [];
        private readonly HashSet<uint> _copyOnlyWrites = [];
        private readonly HashSet<uint> _parkedMasks = [];

        private static bool IsConverted(Dictionary<uint, IReadOnlySet<int>> conversions, Gen5ShaderInstruction instruction, int slot) =>
            conversions.TryGetValue(instruction.Pc, out var slots) && slots.Contains(slot);

        /// <summary>What is known of a holding beside how it came about.</summary>
        private Holds Known(Holds holds) => !layout.AllLanesRun ? holds : holds switch
        {
            Holds.Mask => Holds.Clean,
            Holds.Agree => Holds.Even,
            Holds.Full => Holds.Running,
            _ => holds,
        };

        // Both forms of a register cannot stand in it for one instruction.
        private void Convert(Dictionary<uint, IReadOnlySet<int>> conversions, Gen5ShaderInstruction instruction, int slot)
        {
            var other = ReferenceEquals(conversions, _maskNumbers) ? _numberMasks : _maskNumbers;
            if (IsConverted(other, instruction, slot))
            {
                throw Refuse(instruction, "one register as a number and as a lane mask");
            }

            if (!conversions.TryGetValue(instruction.Pc, out var slots))
            {
                conversions[instruction.Pc] = slots = new HashSet<int>();
            }

            ((HashSet<int>)slots).Add(slot);
        }

        /// <summary>The masks among the registers an instruction reads as numbers: their ballot is the number the wave has,
        /// unless one has a bit of a lane that does not run.</summary>
        private void ReadNumbers(Gen5ShaderInstruction instruction, List<int> slots, Holds[] state, bool check)
        {
            foreach (var slot in slots)
            {
                if (!IsLaneMask(state[slot]) || !Shape.Of(state[slot]).IsClean)
                {
                    continue;
                }

                if (slot == Scc)
                {
                    // SCC is the number from here on.
                    state[Scc] = Holds.Data;
                    if (check)
                    {
                        _sccNumbers.Add(instruction.Pc);
                    }
                }
                else if (check)
                {
                    Convert(_maskNumbers, instruction, slot);
                }
            }
        }

        /// <summary>A mask operation with a number for one side, or that puts one into EXEC: a register gives the lane its bit
        /// of the number, whatever the number is. With a constant the mask is read as a number instead.</summary>
        private void Reconcile(
            Gen5ShaderInstruction instruction, MaskOperation operation, ref Holds a, ref Holds b, Holds[] state, bool check)
        {
            if (operation.Logic is Logic.Select or Logic.ConditionalMove && IsLaneMask(state[Scc]) && Shape.Of(state[Scc]).IsClean)
            {
                state[Scc] = Holds.Data;
                if (check)
                {
                    _sccNumbers.Add(instruction.Pc);
                }
            }

            var single = operation.Logic is Logic.Move or Logic.Not or Logic.WholeQuad;
            var setsExec = operation.SavesExec || operation.WritesExecToo || instruction.Destinations[0].Value == ExecLo;
            if (operation.Logic is Logic.ConditionalMove or Logic.WholeQuad ||
                !((a == Holds.Data && (setsExec || (!single && IsLaneMask(b)))) ||
                  (!single && b == Holds.Data && (setsExec || IsLaneMask(a)))))
            {
                return;
            }

            var bIsOperand = !single && !operation.SavesExec && !operation.WritesExecToo;
            var aIsRegister = instruction.Sources[0].Kind == Gen5OperandKind.ScalarRegister;
            var bIsRegister = bIsOperand && instruction.Sources[1].Kind == Gen5OperandKind.ScalarRegister;
            var aNeeds = a == Holds.Data;
            var bNeeds = !single && b == Holds.Data;
            if ((!aNeeds || aIsRegister) && (!bNeeds || bIsRegister))
            {
                ToMask(instruction, 0, aNeeds, ref a, check);
                ToMask(instruction, 1, bNeeds, ref b, check);
                return;
            }

            if (setsExec || !bIsOperand)
            {
                return;
            }

            ToNumber(instruction, 0, ref a, check);
            ToNumber(instruction, 1, ref b, check);
        }

        private void ToMask(Gen5ShaderInstruction instruction, int source, bool needed, ref Holds holds, bool check)
        {
            if (!needed)
            {
                return;
            }

            holds = Known(Holds.Mask);
            if (check)
            {
                Convert(_numberMasks, instruction, (int)instruction.Sources[source].Value);
            }
        }

        private void ToNumber(Gen5ShaderInstruction instruction, int source, ref Holds holds, bool check)
        {
            if (!IsLaneMask(holds) || !Shape.Of(holds).IsClean)
            {
                return;
            }

            holds = Holds.Data;
            if (check)
            {
                Convert(_maskNumbers, instruction, (int)instruction.Sources[source].Value);
            }
        }

        // ---- scalars parked in VGPR lanes ----

        private bool IsParked(Gen5ShaderInstruction instruction) =>
            spills is not null && (spills.CopyReads.ContainsKey(instruction.Pc) || spills.CopyWrites.ContainsKey(instruction.Pc));

        /// <summary>The slot of the copy a V_WRITELANE writes or a V_READLANE reads; -1 for a V_WRITELANE without one.</summary>
        private int? ParkedCopy(Gen5ShaderInstruction instruction) =>
            !layout.Compute ? null
            : spills is not null && (spills.CopyReads.TryGetValue(instruction.Pc, out var copy) ||
                spills.CopyWrites.TryGetValue(instruction.Pc, out copy)) ? FirstCopy + copy
            : instruction.Opcode.StartsWith("VWritelane", StringComparison.Ordinal) ? -1
            : null;

        /// <summary>The slots such an instruction copies between, -1 for a constant or for a copy there is none of.</summary>
        private (int From, int To) ParkedMove(Gen5ShaderInstruction instruction, int copy) =>
            LaneRead(instruction) is { } read ? (copy, read)
            : (instruction.Sources[0].Kind == Gen5OperandKind.ScalarRegister ? (int)instruction.Sources[0].Value : -1, copy);

        private bool TransferParked(Gen5ShaderInstruction instruction, Holds[] state, bool check)
        {
            if (ParkedCopy(instruction) is not { } copy)
            {
                return false;
            }

            if (LaneRead(instruction) is { } read)
            {
                Write(instruction, read, state[copy], state, check);
                return true;
            }

            var parked = Operand(instruction.Sources[0], state).Low;
            if (check)
            {
                foreach (var slot in LaneSelect(instruction))
                {
                    if (!IsData(state[slot]))
                    {
                        throw Refuse(instruction, "a lane mask as a number");
                    }
                }

                if (!_copyOnlyWrites.Contains(instruction.Pc) && !IsData(parked))
                {
                    if (!IsLaneMask(parked) || !Shape.Of(parked).IsClean)
                    {
                        throw Refuse(instruction, "a lane mask as a number");
                    }

                    _parkedMasks.Add(instruction.Pc);
                }
            }

            if (copy >= 0)
            {
                state[copy] = parked;
            }

            return true;
        }

        private static List<int> LaneSelect(Gen5ShaderInstruction instruction)
        {
            var slots = new List<int>();
            AddRange(slots, instruction.Sources[1], 1);
            return slots;
        }

        private void AccessParked(Gen5ShaderInstruction instruction, int copy, ref SlotSet reads, ref SlotSet writes)
        {
            var (from, to) = ParkedMove(instruction, copy);
            if (from >= 0)
            {
                reads.Add(from);
            }

            if (LaneRead(instruction) is null)
            {
                foreach (var slot in LaneSelect(instruction))
                {
                    reads.Add(slot);
                }
            }

            if (to >= 0)
            {
                writes.Add(to);
            }
        }

        // ---- uses of the other lanes behind a branch lanes take on their own ----

        private readonly Dictionary<uint, IReadOnlySet<uint>> _regions = [];
        private HashSet<uint>? _region;

        /// <summary>Whether an instruction may run without the lane being followed. What it asks of the lanes that are on, the
        /// first of them or which ones a mask names, it learns without a lane that is off: the bit missing from the ballot is
        /// clear. The same goes for a branch of the wave. Anything else needs every lane, a barrier too.</summary>
        private void CheckAsked(Gen5ShaderInstruction instruction, int[] bits, Gen5ShaderInstruction branch, bool alone, ref SlotSet writes)
        {
            var asks = _waveBranches.Contains(instruction.Pc);
            var known = !asks || bits[instruction.Opcode switch
            {
                "SCbranchExecz" or "SCbranchExecnz" => ExecLo,
                "SCbranchVccz" or "SCbranchVccnz" => VccLo,
                _ => Scc,
            }] == ClearBit;
            if (_maskNumbers.TryGetValue(instruction.Pc, out var masks))
            {
                asks = true;
                known &= masks.All(slot => bits[slot] == ClearBit);
            }

            if (_sccNumbers.Contains(instruction.Pc))
            {
                asks = true;
                known &= bits[Scc] == ClearBit;
                bits[Scc] = UnknownBit;
                writes.Add(Scc);
            }

            // V_READFIRSTLANE needs EXEC clear here, as every vector instruction.
            var first = instruction.Opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal);
            if (!known || (alone && (asks || first)) || (ReadsOtherLane(instruction) && !first) || _quadMasks.Contains(instruction.Pc) ||
                instruction.Opcode == "SBarrier" ||
                (instruction.Opcode.StartsWith("VWritelane", StringComparison.Ordinal) && !_copyOnlyWrites.Contains(instruction.Pc)))
            {
                throw Refuse(branch, $"a use of the other lanes behind a lane branch, {instruction.Opcode}");
            }
        }

        /// <summary>Finds the V_WRITELANE whose VGPR no instruction behind them reads, but for the V_READLANE that take a
        /// copy.</summary>
        private void FindCopyOnlyWrites()
        {
            if (!layout.Compute)
            {
                return;
            }

            var every = new VectorRegisterSet(UInt128.MaxValue, UInt128.MaxValue);
            VectorRegisterSet Reads(Gen5ShaderInstruction instruction)
            {
                if (ParkedCopy(instruction) is not null)
                {
                    return default;
                }

                if (IsScalar(instruction))
                {
                    return default;
                }

                if (!Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect))
                {
                    return every;
                }

                var reads = effect.Reads;
                if (instruction.Encoding is Gen5ShaderEncoding.Flat or Gen5ShaderEncoding.Ds or Gen5ShaderEncoding.Exp)
                {
                    // The description names the first register of a wide operand.
                    foreach (var source in instruction.Sources)
                    {
                        for (var offset = 0u; offset < 16 && source.Kind == Gen5OperandKind.VectorRegister; offset++)
                        {
                            reads = reads.With(source.Value + offset);
                        }
                    }
                }

                return reads;
            }

            var entries = new VectorRegisterSet[_blocks.Count + 1];
            for (var changed = true; changed;)
            {
                changed = false;
                for (var number = _blocks.Count - 1; number >= 0; number--)
                {
                    var read = entries[number];
                    foreach (var successor in _blocks[number].Successors)
                    {
                        read = read.Union(entries[successor]);
                    }

                    for (var index = _blocks[number].Start; index < _blocks[number].End; index++)
                    {
                        read = read.Union(Reads(instructions[index]));
                    }

                    if (!read.Equals(entries[number]))
                    {
                        entries[number] = read;
                        changed = true;
                    }
                }
            }

            for (var number = 0; number < _blocks.Count; number++)
            {
                VectorRegisterSet read = default;
                foreach (var successor in _blocks[number].Successors)
                {
                    read = read.Union(entries[successor]);
                }

                for (var index = _blocks[number].End - 1; index >= _blocks[number].Start; index--)
                {
                    var instruction = instructions[index];
                    if (instruction.Opcode.StartsWith("VWritelane", StringComparison.Ordinal) &&
                        instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister } vector, ..] && !read.Contains(vector.Value))
                    {
                        _copyOnlyWrites.Add(instruction.Pc);
                    }

                    read = read.Union(Reads(instruction));
                }
            }
        }
    }
}
