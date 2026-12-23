// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// Lanes a guest wave has and its threads here do not (upstream Gen5SpirvTranslator's spill slots and SpillLaneMask). A
// wave64 vertex or pixel shader runs as one lane or as 32-wide waves, and its compiler spills scalars to lanes past 31:
// folded onto the running lanes, lane 52 overwrote what lane 20 held (Ghost of Yotei's eye shader keeps its WQM EXEC in
// lane 20 and a compare mask in lane 52, and its eyes glowed). A V_WRITELANE therefore names the guest lane, and a write
// to one that has no thread goes to a slot every thread keeps, since the value is scalar.
// A V_READLANE that Gen5LaneSpillAnalysis covers reads its copy and needs no slot. Any other one reads the running lane, or
// the slot of a lane that has no thread. A register no such V_READLANE names gets no slots.
// A register whose lane is chosen at run time may be written in any lane, so it keeps a slot for each.
// A slot holds its lane until another instruction writes the register while the guest's EXEC has that lane on (whole-wave
// code): the lane then holds a value no thread here computed, and reads as the running lanes do.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        /// <param name="Slots">The slots of the lanes constants name.</param>
        /// <param name="Arrays">The registers with a slot for every lane.</param>
        /// <param name="Holds">The registers with slots whose lanes another instruction may write: a mask tells which slots
        /// still hold their lane.</param>
        private sealed record GuestLanePlan(List<(uint Vector, uint Lane)> Slots, SortedSet<uint> Arrays, SortedSet<uint> Holds);

        private GuestLanePlan? _guestLanes;

        /// <summary>The bits of a V_WRITELANE's lane select: the guest wave's, a graphics wave64's too, which runs with fewer
        /// threads than it has lanes.</summary>
        private uint GuestLaneMask => _stage switch
        {
            Gen5MslStage.Compute or Gen5MslStage.Mesh => IsWave64 || IsNarrowWave64 ? 63u : 31u,
            _ => VccIsLowHalfOnly ? 31u : 63u,
        };

        private GuestLanePlan GuestLanes => _guestLanes ??= PlanGuestLanes();

        private static string GuestLaneSlotName(int slot) => $"sharpemu_lane_slot{slot}";

        private static string GuestLaneArrayName(uint vector) => $"sharpemu_lane_slots_v{vector.ToString(CultureInfo.InvariantCulture)}";

        private static string GuestLaneHoldName(uint vector) => $"sharpemu_lanes_held_v{vector.ToString(CultureInfo.InvariantCulture)}";

        private GuestLanePlan PlanGuestLanes()
        {
            var plan = new GuestLanePlan([], [], []);
            // Compute and mesh waves have their lanes, or (a narrow mesh wave64) an inactive upper half.
            if (_stage is Gen5MslStage.Compute or Gen5MslStage.Mesh)
            {
                return plan;
            }

            var instructions = _request.Program.Instructions;
            var copies = LaneSpillPlan()?.CopyReads;
            var read = instructions
                .Where(instruction => instruction is { Opcode: "VReadlaneB32", Sources: [{ Kind: Gen5OperandKind.VectorRegister }, ..] } &&
                    copies?.ContainsKey(instruction.Pc) != true)
                .Select(static instruction => instruction.Sources[0].Value)
                .ToHashSet();
            foreach (var instruction in instructions)
            {
                if (instruction is not { Opcode: "VWritelaneB32", Destinations: [{ Kind: Gen5OperandKind.VectorRegister } written, ..] } ||
                    !read.Contains(written.Value))
                {
                    continue;
                }

                if (!TryGetGuestLane(instruction, out var lane))
                {
                    plan.Arrays.Add(written.Value);
                }
                else if (!plan.Slots.Contains((written.Value, lane)))
                {
                    plan.Slots.Add((written.Value, lane));
                }
            }

            plan.Slots.RemoveAll(slot => plan.Arrays.Contains(slot.Vector));
            // An array's lanes hold nothing until they are written.
            plan.Holds.UnionWith(plan.Arrays);
            foreach (var vector in plan.Slots.Select(static slot => slot.Vector).Distinct())
            {
                if (instructions.Any(instruction => Gen5LaneSpillAnalysis.MayWriteVector(instruction, vector)))
                {
                    plan.Holds.Add(vector);
                }
            }

            return plan;
        }

        private bool TryGetGuestLane(Gen5ShaderInstruction instruction, out uint lane)
        {
            lane = 0;
            return instruction.Sources.Count > 1 && TryGetFixedReductionLane(instruction.Sources[1], GuestLaneMask, out lane);
        }

        private void DeclareGuestLaneSlots(System.Text.StringBuilder source)
        {
            for (var slot = 0; slot < GuestLanes.Slots.Count; slot++)
            {
                source.AppendLine($"    uint {GuestLaneSlotName(slot)} = 0u;");
            }

            foreach (var vector in GuestLanes.Arrays)
            {
                source.AppendLine($"    uint {GuestLaneArrayName(vector)}[{GuestLaneMask + 1}];");
            }

            foreach (var vector in GuestLanes.Holds)
            {
                source.AppendLine($"    ulong {GuestLaneHoldName(vector)} = 0ul;");
            }
        }

        /// <summary>A V_WRITELANE's value in the slots of the lanes it may name.</summary>
        private void StoreGuestLaneSlots(Gen5ShaderInstruction instruction, uint vector, string value, string lane)
        {
            if (GuestLanes.Arrays.Contains(vector))
            {
                var index = Temp("uint", $"({lane}) & {GuestLaneMask}u");
                Line($"{GuestLaneArrayName(vector)}[{index}] = {value};");
                Line($"{GuestLaneHoldName(vector)} |= 1ul << {index};");
                return;
            }

            // Without an array every V_WRITELANE of the register names its lane by a constant.
            if (!TryGetGuestLane(instruction, out var constant))
            {
                return;
            }

            for (var slot = 0; slot < GuestLanes.Slots.Count; slot++)
            {
                if (GuestLanes.Slots[slot] == (vector, constant))
                {
                    Line($"{GuestLaneSlotName(slot)} = {value};");
                    if (GuestLanes.Holds.Contains(vector))
                    {
                        Line($"{GuestLaneHoldName(vector)} |= {1ul << (int)constant}ul;");
                    }
                }
            }
        }

        /// <summary>After an instruction that wrote registers with slots: the lanes the guest's EXEC has on no longer hold
        /// what a V_WRITELANE put there.</summary>
        private void ReleaseGuestLaneSlots(Gen5ShaderInstruction instruction)
        {
            foreach (var vector in GuestLanes.Holds)
            {
                if (Gen5LaneSpillAnalysis.MayWriteVector(instruction, vector))
                {
                    Line($"{GuestLaneHoldName(vector)} &= ~{GuestExecName};");
                }
            }
        }

        /// <summary>What a V_READLANE reads: <paramref name="value"/>, the running lane's register, unless its lane has a
        /// slot and no thread.</summary>
        private string ReadGuestLaneSlots(Gen5ShaderInstruction instruction, string value)
        {
            if (instruction.Sources[0].Kind != Gen5OperandKind.VectorRegister)
            {
                return value;
            }

            var vector = instruction.Sources[0].Value;
            if (GuestLanes.Arrays.Contains(vector))
            {
                var index = Temp("uint", $"({RawSource(instruction, 1)}) & {GuestLaneMask}u");
                return Temp("uint", $"(({GuestLaneHoldName(vector)} & ~(ulong)sharpemu_ballot(true)) >> {index} & 1ul) != 0ul" +
                    $" ? {GuestLaneArrayName(vector)}[{index}] : ({value})");
            }

            var known = TryGetGuestLane(instruction, out var constant);
            for (var slot = 0; slot < GuestLanes.Slots.Count; slot++)
            {
                var (register, lane) = GuestLanes.Slots[slot];
                if (register != vector || (known && constant != lane) || (IsSingleLaneStage && lane == 0))
                {
                    continue;
                }

                List<string> conditions = [];
                if (!known)
                {
                    conditions.Add($"(({RawSource(instruction, 1)}) & {GuestLaneMask}u) == {lane}u");
                }

                if (!IsSingleLaneStage && lane < 32)
                {
                    conditions.Add($"((sharpemu_ballot(true) >> {lane}u) & 1u) == 0u");
                }

                if (GuestLanes.Holds.Contains(vector))
                {
                    conditions.Add($"({GuestLaneHoldName(vector)} & {1ul << (int)lane}ul) != 0ul");
                }

                value = conditions.Count == 0
                    ? GuestLaneSlotName(slot)
                    : Temp("uint", $"({string.Join(" && ", conditions)}) ? {GuestLaneSlotName(slot)} : ({value})");
            }

            return value;
        }
    }
}
