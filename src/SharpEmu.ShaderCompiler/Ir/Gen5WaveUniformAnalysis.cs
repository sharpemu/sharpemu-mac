// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>Where the two halves of a wave64 need nothing from each other, because every lane has the same value.</summary>
/// <param name="AlikeBranches">S_CBRANCH_VCCZ/VCCNZ by PC that each half decides as the wave does, whatever it runs next: VCC is
/// EXEC or nothing, and each half that gets here has a lane in EXEC.</param>
/// <param name="MaskedBranches">S_CBRANCH_VCCZ/VCCNZ by PC where VCC is EXEC or nothing, but EXEC may leave a half without a lane. A
/// half with a lane decides as the wave does; one without may take the other way, on which it must have nothing to do.</param>
/// <param name="AlikeFirstLanes">V_READFIRSTLANE_B32 by PC whose source every lane of the wave holds, in EXEC or not.</param>
/// <param name="HalfFirstLanes">V_READFIRSTLANE_B32 by PC whose source every lane of EXEC holds, where each half that gets here has
/// such a lane.</param>
public sealed record Gen5WaveUniformPlan(IReadOnlySet<uint> AlikeBranches, IReadOnlySet<uint> MaskedBranches, IReadOnlySet<uint> AlikeFirstLanes,
    IReadOnlySet<uint> HalfFirstLanes)
{
    /// <summary>Whether a half does the instruction without the other one.</summary>
    public bool Contains(uint pc) => AlikeBranches.Contains(pc) || MaskedBranches.Contains(pc) || AlikeFirstLanes.Contains(pc) || HalfFirstLanes.Contains(pc);
}

/// <summary>
/// The guest compiler tests a scalar with a vector compare where the scalar unit has no such compare, and branches on VCC; it
/// computes a scalar in the vector unit and brings it back with V_READFIRSTLANE_B32:
///     V_CMP_GT_F32 vcc, s84, s30        S_CBRANCH_VCCZ     VCC is all of EXEC, or 0
///     V_LSHLREV_B32 v4, 7, v35          V_READFIRSTLANE_B32 s106, v4
/// A forward must-analysis over the instructions. A wave has one program counter, so a join mixes no lanes. It follows
///   - the VGPRs that hold one value in every lane of the wave (written with every lane in EXEC, from such values), and those
///     that hold one value in the lanes of EXEC (written since EXEC last gained a lane, or before with every lane);
///   - the SGPR pairs that are EXEC as it is now, or 0: a compare of such values, S_CSELECT_B64 between EXEC and 0, and
///     AND, OR, XOR and ANDN2 of such pairs;
///   - whether a half that gets here has a lane in EXEC, and the SGPR pairs that hold a lane of it: with every lane in EXEC, in
///     the body of an S_CBRANCH_EXECZ that each half takes by its own lanes, and in what those save and bring back.
/// A scalar register is one value for the wave by itself. What an instruction it does not know writes counts as different in each lane.
/// </summary>
public static class Gen5WaveUniformAnalysis
{
    private const uint Vcc = 106;
    private const uint ExecLow = 126;

    private readonly record struct State(bool Reached, VectorRegisterSet EveryLane, VectorRegisterSet ActiveLanes, UInt128 Masks, bool HasLane, UInt128 LaneMasks)
    {
        public static State Meet(State left, State right) =>
            !left.Reached ? right
            : !right.Reached ? left
            : new State(true, Both(left.EveryLane, right.EveryLane), Both(left.ActiveLanes, right.ActiveLanes), left.Masks & right.Masks,
                left.HasLane && right.HasLane, left.LaneMasks & right.LaneMasks);

        private static VectorRegisterSet Both(VectorRegisterSet left, VectorRegisterSet right) => new(left.Low & right.Low, left.High & right.High);
    }

    /// <summary>The plan of a wave64 program, or null when its registers or its control flow cannot be followed.</summary>
    /// <param name="entryFull">Whether the wave starts with every lane in EXEC.</param>
    /// <param name="loadsAlike">Whether lanes that load from one address through this buffer or LDS load get one value, however
    /// far apart in time the halves of the wave run it.</param>
    /// <param name="halfTested">The S_CBRANCH_EXECZ by PC that each half takes by its own lanes.</param>
    public static Gen5WaveUniformPlan? Analyze(Gen5ShaderProgram program, bool entryFull, Func<Gen5ShaderInstruction, bool> loadsAlike,
        IReadOnlySet<uint> halfTested)
    {
        var instructions = program.Instructions;
        var count = instructions.Count;
        if (count == 0 || Gen5Wave64HalfMaskAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return null;
        }

        var effects = new Gen5VectorObservationAnalysis.Effect[count];
        for (var index = 0; index < count; index++)
        {
            if (!Gen5VectorObservationAnalysis.TryDescribe(instructions[index], out effects[index]))
            {
                return null;
            }
        }

        var execFull = Gen5ExecFullAnalysis.Analyze(program, wave32: false, trackLaneSpills: true, trackWholeWave: true, singleMasks: false, entryFull);
        var full = new bool[count];
        for (var index = 0; index < count; index++)
        {
            full[index] = execFull.Contains(instructions[index].Pc);
        }

        var states = new State[count];
        states[0] = new State(true, default, default, 0, full[0], 0);
        var pending = new Queue<int>();
        var queued = new bool[count];
        pending.Enqueue(0);
        queued[0] = true;
        while (pending.TryDequeue(out var index))
        {
            queued[index] = false;
            var tested = instructions[index].Opcode == "SCbranchExecz" && halfTested.Contains(instructions[index].Pc) && successors[index].Distinct().Count() == 2;
            foreach (var successor in successors[index])
            {
                var next = Step(instructions[index], effects[index], states[index], full[index], full[successor], loadsAlike);
                var merged = State.Meet(states[successor], tested && successor == index + 1 ? next with { HasLane = true } : next);
                if (merged != states[successor])
                {
                    states[successor] = merged;
                    if (!queued[successor])
                    {
                        queued[successor] = true;
                        pending.Enqueue(successor);
                    }
                }
            }
        }

        var alike = new HashSet<uint>();
        var masked = new HashSet<uint>();
        var firstLanes = new HashSet<uint>();
        var halfFirstLanes = new HashSet<uint>();
        for (var index = 0; index < count; index++)
        {
            var instruction = instructions[index];
            var state = states[index];
            if (!state.Reached)
            {
                continue;
            }

            if (instruction.Opcode is "SCbranchVccz" or "SCbranchVccnz" && Holds(state.Masks, Vcc))
            {
                (state.HasLane ? alike : masked).Add(instruction.Pc);
            }
            else if (instruction is { Opcode: "VReadfirstlaneB32", Control: not (Gen5DppControl or Gen5Dpp8Control or Gen5SdwaControl), Sources: [var source, ..] })
            {
                if (source.Kind == Gen5OperandKind.VectorRegister ? state.EveryLane.Contains(source.Value) : IsWaveScalar(source))
                {
                    firstLanes.Add(instruction.Pc);
                }
                else if (state.HasLane && source.Kind == Gen5OperandKind.VectorRegister && state.ActiveLanes.Contains(source.Value))
                {
                    halfFirstLanes.Add(instruction.Pc);
                }
            }
        }

        return new Gen5WaveUniformPlan(alike, masked, firstLanes, halfFirstLanes);
    }

    private static State Step(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect, State state, bool full, bool fullAfter,
        Func<Gen5ShaderInstruction, bool> loadsAlike)
    {
        if (!state.Reached)
        {
            return state;
        }

        var (_, everyLane, activeLanes, masks, hasLane, laneMasks) = state;
        if (!effect.Writes.IsEmpty)
        {
            var same = WritesOneValue(instruction, effect, state, loadsAlike);
            everyLane = same && full ? everyLane.Union(effect.Writes) : everyLane.Except(effect.Writes);
            activeLanes = same ? activeLanes.Union(effect.Writes) : activeLanes.Except(effect.Writes);
        }

        var writesMask = TryGetMask(instruction, effect, state, full, out var pair);
        if (instruction.Control is ShaderCallEntryControl or ShaderCallMatchControl or ShaderCallGroupControl or ShaderCallFaultControl)
        {
            masks = laneMasks = 0;
            hasLane = false;
        }

        var savesLane = SavesLane(instruction, state, out var saved);
        var written = Gen5LaneObservationAnalysis.ScalarWrites(instruction);
        masks &= ~written;
        laneMasks &= ~written;
        if (savesLane)
        {
            laneMasks |= Pair(saved);
        }

        if (writesMask)
        {
            masks |= Pair(pair);
        }

        if (effect.Exec != Gen5VectorObservationAnalysis.ExecEffect.None)
        {
            // The masks are of the EXEC from before. Lanes that come back hold what they held, not what the others got meanwhile.
            masks = full && fullAfter ? masks : 0;
            activeLanes = effect.Exec == Gen5VectorObservationAnalysis.ExecEffect.Narrowing ? activeLanes : everyLane;
            hasLane = instruction is { Opcode: "SMovB64", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow }], Sources: [{ Kind: Gen5OperandKind.ScalarRegister } mask] } &&
                Holds(state.LaneMasks, mask.Value);
        }

        return new State(true, everyLane, activeLanes, masks, hasLane || fullAfter, laneMasks);
    }

    // Whether the instruction copies a mask with a lane of the half to an SGPR pair other than EXEC.
    private static bool SavesLane(Gen5ShaderInstruction instruction, in State state, out uint pair)
    {
        pair = 0;
        if (instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination, ..] || !IsPair(destination.Value))
        {
            return false;
        }

        pair = destination.Value;
        return instruction.Opcode.EndsWith("SaveexecB64", StringComparison.Ordinal)
            ? state.HasLane
            : instruction is { Opcode: "SMovB64", Sources: [{ Kind: Gen5OperandKind.ScalarRegister } source] } &&
                (source.Value == ExecLow ? state.HasLane : Holds(state.LaneMasks, source.Value));
    }

    // Whether every lane of EXEC writes the same bits.
    private static bool WritesOneValue(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect, in State state,
        Func<Gen5ShaderInstruction, bool> loadsAlike)
    {
        var opcode = instruction.Opcode;
        switch (instruction.Encoding)
        {
            case Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 or Gen5ShaderEncoding.Vop3p:
                return IsLaneArithmetic(instruction, effect) && SourcesAlike(instruction, effect, state) &&
                    (opcode != "VCndmaskB32" || SelectsByMask(instruction, state));

            case Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf
                when instruction.Control is Gen5BufferMemoryControl { Lds: false, Tfe: false } buffer:
                // The index comes first, then the offset; D16 loads leave the other half of the register.
                return opcode.Contains("Load", StringComparison.Ordinal) && !opcode.Contains("D16", StringComparison.OrdinalIgnoreCase) &&
                    (!(buffer.IndexEnabled || buffer.OffsetEnabled) || state.ActiveLanes.Contains(buffer.VectorAddress)) &&
                    (!(buffer.IndexEnabled && buffer.OffsetEnabled) || state.ActiveLanes.Contains(buffer.VectorAddress + 1)) &&
                    loadsAlike(instruction);

            case Gen5ShaderEncoding.Ds when instruction.Control is Gen5DataShareControl { Gds: false }:
                return opcode is "DsReadB32" or "DsRead2B32" or "DsRead2st64B32" or "DsReadB64" or "DsReadU8" or "DsReadI8" or "DsReadU16" or "DsReadI16" &&
                    instruction.Sources is [{ Kind: Gen5OperandKind.VectorRegister } address, ..] && state.ActiveLanes.Contains(address.Value) &&
                    loadsAlike(instruction);

            default:
                return false;
        }
    }

    // A vector operation whose result comes from its sources in its own lane, all of them named.
    private static bool IsLaneArithmetic(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect)
    {
        var opcode = instruction.Opcode;
        return effect.CrossReads.IsEmpty && instruction.Control is not (Gen5DppControl or Gen5Dpp8Control) &&
            // SDWA picks bytes in the lane, but may keep some of the old destination.
            (instruction.Control is not Gen5SdwaControl { DestinationSelect: not 6 } || opcode.StartsWith("VCmp", StringComparison.Ordinal)) &&
            opcode is not ("VWritelaneB32" or "VAddcU32" or "VSubbU32" or "VSubbrevU32" or "VAddCoCiU32" or "VSubCoCiU32" or "VSubrevCoCiU32") &&
            !opcode.StartsWith("VMbcnt", StringComparison.Ordinal) && !opcode.StartsWith("VDivFmas", StringComparison.Ordinal) &&
            !opcode.StartsWith("VInterp", StringComparison.Ordinal) && !opcode.StartsWith("VPermlane", StringComparison.Ordinal);
    }

    private static bool SourcesAlike(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect, in State state)
    {
        if (!effect.Reads.Except(state.ActiveLanes).IsEmpty)
        {
            return false;
        }

        foreach (var source in instruction.Sources)
        {
            if (source.Kind != Gen5OperandKind.VectorRegister && !IsWaveScalar(source))
            {
                return false;
            }
        }

        return true;
    }

    // A register or constant the wave has one of. LDS_DIRECT (254) and the VCCZ, EXECZ and SCC sources (251-253) are left out.
    private static bool IsWaveScalar(Gen5Operand operand) =>
        operand.Kind is Gen5OperandKind.ScalarRegister or Gen5OperandKind.LiteralConstant ||
        operand is { Kind: Gen5OperandKind.EncodedConstant, Value: < 251 };

    // V_CNDMASK_B32 takes the same source in every lane of EXEC when its mask is EXEC or 0.
    private static bool SelectsByMask(Gen5ShaderInstruction instruction, in State state) => instruction.Sources.Count switch
    {
        2 => Holds(state.Masks, Vcc),
        3 => instruction.Sources[2] is { Kind: Gen5OperandKind.ScalarRegister } mask && Holds(state.Masks, mask.Value),
        _ => false,
    };

    // Whether the instruction leaves EXEC or 0 in an SGPR pair other than EXEC.
    private static bool TryGetMask(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect, in State state, bool full, out uint pair)
    {
        pair = 0;
        var opcode = instruction.Opcode;
        var sources = instruction.Sources;
        if (opcode.StartsWith("VCmp", StringComparison.Ordinal))
        {
            if (opcode.StartsWith("VCmpx", StringComparison.Ordinal))
            {
                return false;
            }

            pair = instruction.Control switch
            {
                Gen5Vop3Control control => control.ScalarDestination,
                Gen5SdwaControl control => control.ScalarDestination,
                _ => null,
            } ?? Vcc;
            return IsPair(pair) && IsLaneArithmetic(instruction, effect) && SourcesAlike(instruction, effect, state);
        }

        if (instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination] || !IsPair(destination.Value))
        {
            return false;
        }

        pair = destination.Value;
        return opcode switch
        {
            "SMovB64" => sources.Count == 1 && IsMask(sources[0], state, full),
            "SCselectB64" or "SOrB64" or "SXorB64" or "SAndB64" or "SAndn2B64" => sources.Count == 2 && IsMask(sources[0], state, full) && IsMask(sources[1], state, full),
            _ => false,
        };
    }

    private static bool IsMask(Gen5Operand operand, in State state, bool full) => operand.Kind switch
    {
        Gen5OperandKind.ScalarRegister => operand.Value == ExecLow || Holds(state.Masks, operand.Value),
        // 0, and -1 while it is EXEC.
        Gen5OperandKind.EncodedConstant => operand.Value == 128 || (operand.Value == 193 && full),
        _ => false,
    };

    private static bool Holds(UInt128 masks, uint pair) => IsPair(pair) && (masks & Pair(pair)) == Pair(pair);

    // An aligned pair below NULL: with odd ones, halves of two neighbours would look like a third.
    private static bool IsPair(uint register) => register < 124 && (register & 1) == 0;

    private static UInt128 Pair(uint register) => (UInt128)3 << (int)register;
}
