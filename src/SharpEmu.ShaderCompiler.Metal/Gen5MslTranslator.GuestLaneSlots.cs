// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// Lanes a guest wave has and its threads here do not (upstream Gen5SpirvTranslator's spill slots and SpillLaneMask). A
// wave64 vertex or pixel shader runs as one lane or as 32-wide waves, and its compiler spills scalars to lanes past 31:
// folded onto the running lanes, lane 52 overwrote what lane 20 held (Ghost of Yotei's eye shader keeps its WQM EXEC in
// lane 20 and a compare mask in lane 52, and its eyes glowed). A V_WRITELANE therefore names the guest lane, and a write
// to one that has no thread goes to a slot every thread keeps, since the value is scalar.
// A V_READLANE that Gen5LaneSpillAnalysis covers reads its copy and needs no slot. Any other one reads the running lane, or
// the slot of a lane that has no thread. A register no such V_READLANE names gets no slots.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private IReadOnlyList<(uint Vector, uint Lane)>? _guestLaneSlots;

        /// <summary>The bits of a V_WRITELANE's lane select: the guest wave's, a graphics wave64's too, which runs with fewer
        /// threads than it has lanes.</summary>
        private uint GuestLaneMask => _stage switch
        {
            Gen5MslStage.Compute or Gen5MslStage.Mesh => IsWave64 || IsNarrowWave64 ? 63u : 31u,
            _ => VccIsLowHalfOnly ? 31u : 63u,
        };

        private IReadOnlyList<(uint Vector, uint Lane)> GuestLaneSlots => _guestLaneSlots ??= FindGuestLaneSlots();

        private static string GuestLaneSlotName(int slot) => $"sharpemu_lane_slot{slot}";

        private List<(uint Vector, uint Lane)> FindGuestLaneSlots()
        {
            var slots = new List<(uint Vector, uint Lane)>();
            // Compute and mesh waves have their lanes, or (a narrow mesh wave64) an inactive upper half.
            if (_stage is Gen5MslStage.Compute or Gen5MslStage.Mesh)
            {
                return slots;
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
                if (instruction is { Opcode: "VWritelaneB32", Destinations: [{ Kind: Gen5OperandKind.VectorRegister } written, ..] } &&
                    read.Contains(written.Value) && TryGetGuestLane(instruction, out var lane) && !slots.Contains((written.Value, lane)))
                {
                    slots.Add((written.Value, lane));
                }
            }

            return slots;
        }

        private bool TryGetGuestLane(Gen5ShaderInstruction instruction, out uint lane)
        {
            lane = 0;
            return instruction.Sources.Count > 1 && TryGetFixedReductionLane(instruction.Sources[1], GuestLaneMask, out lane);
        }

        /// <summary>A V_WRITELANE's value in the slots of the lanes it may name.</summary>
        private void StoreGuestLaneSlots(Gen5ShaderInstruction instruction, uint vector, string value, string lane)
        {
            var known = TryGetGuestLane(instruction, out var constant);
            for (var slot = 0; slot < GuestLaneSlots.Count; slot++)
            {
                var (register, slotLane) = GuestLaneSlots[slot];
                if (register != vector || (known && constant != slotLane))
                {
                    continue;
                }

                Line(known
                    ? $"{GuestLaneSlotName(slot)} = {value};"
                    : $"if ((({lane}) & {GuestLaneMask}u) == {slotLane}u) {{ {GuestLaneSlotName(slot)} = {value}; }}");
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
            var known = TryGetGuestLane(instruction, out var constant);
            for (var slot = 0; slot < GuestLaneSlots.Count; slot++)
            {
                var (register, lane) = GuestLaneSlots[slot];
                if (register != vector || (known && constant != lane) || (IsSingleLaneStage && lane == 0))
                {
                    continue;
                }

                var absent = IsSingleLaneStage || lane >= 32 ? null : $"((sharpemu_ballot(true) >> {lane}u) & 1u) == 0u";
                var named = known ? null : $"(({RawSource(instruction, 1)}) & {GuestLaneMask}u) == {lane}u";
                value = (named, absent) switch
                {
                    (null, null) => GuestLaneSlotName(slot),
                    (null, _) => Temp("uint", $"({absent}) ? {GuestLaneSlotName(slot)} : ({value})"),
                    (_, null) => Temp("uint", $"({named}) ? {GuestLaneSlotName(slot)} : ({value})"),
                    _ => Temp("uint", $"({named} && {absent}) ? {GuestLaneSlotName(slot)} : ({value})"),
                };
            }

            return value;
        }
    }
}
