// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

// What a wave32 compute program adds (MaskLayout.Compute): masks read as numbers, numbers read as masks, and scalars parked in
// VGPR lanes.
public static partial class Gen5SingleLaneAnalysis
{
    private sealed partial class Analysis
    {
        private readonly Dictionary<uint, IReadOnlyList<Gen5MaskNumber>> _numberMasks = [];
        private readonly HashSet<uint> _copyOnlyWrites = [];
        private readonly HashSet<uint> _parkedMasks = [];

        /// <summary>What is known of a holding beside how it came about.</summary>
        private Holds Known(Holds holds) => !layout.AllLanesRun ? holds : holds switch
        {
            Holds.Mask => Holds.Clean,
            Holds.Agree => Holds.Even,
            Holds.Full => Holds.Running,
            _ => holds,
        };

        /// <summary>A mask operation with a number for one side, or that puts one into EXEC: a register gives the lane its bit
        /// of the number, whatever the number is. With a constant the mask is read as a number instead (MixesNumbers).</summary>
        private void Reconcile(
            Gen5ShaderInstruction instruction, MaskOperation operation, ref Holds a, ref Holds b, bool check)
        {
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
            }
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
                AddNumber(_numberMasks, instruction, (int)instruction.Sources[source].Value);
            }
        }

        // SCC first, then the registers in order.
        private Dictionary<uint, IReadOnlyList<Gen5MaskNumber>> OrderedMaskNumbers()
        {
            if (layout.Compute)
            {
                foreach (var numbers in _maskNumbers.Values.Concat(_numberMasks.Values))
                {
                    ((List<Gen5MaskNumber>)numbers).Sort(static (left, right) =>
                        (left.Register == Scc ? -1 : left.Register).CompareTo(right.Register == Scc ? -1 : right.Register));
                }
            }

            return _maskNumbers;
        }

        // ---- scalars parked in VGPR lanes ----

        /// <summary>What a V_WRITELANE leaves in its VGPR is the wave's number, as any lane may read it: a parked mask takes its
        /// ballot, unless only the copy is ever read.</summary>
        private void CheckParkedNumber(Gen5ShaderInstruction instruction, Holds[] state)
        {
            var parked = Operand(instruction.Sources[0], state).Low;
            if (instruction.Sources[1] is { Kind: Gen5OperandKind.ScalarRegister, Value: < Scc } lane && !IsData(state[lane.Value]))
            {
                throw Refuse(instruction, "a lane mask as a number");
            }

            if (_copyOnlyWrites.Contains(instruction.Pc) || IsData(parked))
            {
                return;
            }

            if (!IsLaneMask(parked) || !Shape.Of(parked).IsClean)
            {
                throw Refuse(instruction, "a lane mask as a number");
            }

            _parkedMasks.Add(instruction.Pc);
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
                known &= masks.All(mask => bits[mask.Register] == ClearBit);
                if (masks.Any(static mask => mask.Register == Scc))
                {
                    bits[Scc] = UnknownBit;
                    writes.Add(Scc);
                }
            }

            // V_READFIRSTLANE needs EXEC clear here, as every vector instruction.
            var first = instruction.Opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal);
            if (!known || (alone && (asks || first)) || (ReadsOtherLane(instruction) && !first) || _quadMasks.Contains(instruction.Pc) ||
                instruction.Opcode == "SBarrier" ||
                (IsWritelane(instruction) && !_copyOnlyWrites.Contains(instruction.Pc)))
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
                if (IsScalar(instruction) || IsWritelane(instruction) || SpillRead(instruction) is not null)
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
                    if (IsWritelane(instruction) &&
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
