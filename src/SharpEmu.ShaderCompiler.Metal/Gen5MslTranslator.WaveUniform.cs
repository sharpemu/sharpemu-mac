// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// What the halves of a wave64 compute wave need not tell each other because it is the same in every lane
// (Ir/Gen5WaveUniformAnalysis.cs has the proof). Demon's Souls' tile lighting tests each light's parameters with
// V_CMP_GT_F32 vcc, s84, s30 and S_CBRANCH_VCCZ, and indexes its light records with a V_READFIRSTLANE of a vector
// register that only scalars went into: an exchange each, in a loop over the lights.
//   - Where each half has a lane in EXEC, it decides as the wave does: the branch tests the half's own VCC. That is so with
//     every lane in EXEC, and in the body of a branch each half takes by its own EXEC, until EXEC narrows again.
//   - Elsewhere a half may be left without a lane. Its VCC is 0 whatever the compare says, so it cannot go the wave's
//     way: it skips the body, which must be one it can skip alone (Gen5MslTranslator.HalfBranches.cs). It must not run
//     one the wave skips: a loop in there that counts in a scalar may not end from what the scalar holds.
//   - V_READFIRSTLANE of a register with one value in every lane is that register, in this lane. With one value in the
//     lanes of EXEC, it is that of the half's own first lane, where the half has one.
// VCC's own exchange then goes with the other ballots nobody reads (Gen5MslTranslator.MaskBallots.cs).
//
// A load counts as one value only where the halves cannot run it on either side of a store: LDS of a group that is one
// wave, whose accesses are kept in order (LdsBarriersBefore), and buffers in a program that stores to none, as its scalar
// loads, which every thread makes for itself, already rely on.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        /// <summary>Set before the first instruction is emitted (FindHalfLocalBranches).</summary>
        private Ir.Gen5WaveUniformPlan? _waveUniformPlan;

        /// <summary>Plans with the S_CBRANCH_EXECZ in <paramref name="halfTested"/> taken by each half on its own.</summary>
        private void PlanWaveUniform(IReadOnlySet<uint> halfTested)
        {
            if (_options.WaveUniformValues && _stage == Gen5MslStage.Compute && _waveLaneCount == 64 && IsWave64 && !LanesLeaveAtEntry)
            {
                _waveUniformPlan = Ir.Gen5WaveUniformAnalysis.Analyze(_request.Program, entryFull: !LaunchesWithExecMask, LoadsAlike, halfTested);
            }
        }

        /// <summary>A branch on VCC that both halves decide alike.</summary>
        private bool IsAlikeWaveBranch(Gen5ShaderInstruction instruction) => _waveUniformPlan?.AlikeBranches.Contains(instruction.Pc) == true;

        /// <summary>A branch on VCC that a half with a lane in EXEC decides as the wave does.</summary>
        private bool IsMaskedWaveBranch(Gen5ShaderInstruction instruction) => _waveUniformPlan?.MaskedBranches.Contains(instruction.Pc) == true;

        /// <summary>A first-lane read whose value every lane of the wave holds.</summary>
        private bool IsAlikeFirstLane(Gen5ShaderInstruction instruction) => _waveUniformPlan?.AlikeFirstLanes.Contains(instruction.Pc) == true;

        /// <summary>A first-lane read whose value each half that gets here has in its own first lane of EXEC.</summary>
        private bool IsHalfFirstLane(Gen5ShaderInstruction instruction) => _waveUniformPlan?.HalfFirstLanes.Contains(instruction.Pc) == true;

        /// <summary>A branch or first-lane read that a half can do in a body it may skip alone. A masked branch is one only if
        /// its own body is such a body too, which FindHalfLocalBranches checks.</summary>
        private bool IsAlikeInEveryLane(Gen5ShaderInstruction instruction) => _waveUniformPlan?.Contains(instruction.Pc) == true;

        /// <summary>The test of S_CBRANCH_VCCZ or VCCNZ on this half's lanes.</summary>
        private static string HalfVccCondition(Gen5ShaderInstruction branch) =>
            branch.Opcode == "SCbranchVccz" ? "(sharpemu_ballot(vcc) == 0u)" : "(sharpemu_ballot(vcc) != 0u)";

        /// <summary>The test of a branch over a body this half can skip alone, true where it does: where the wave does, and
        /// where none of the half's lanes is on.</summary>
        private static string HalfSkipCondition(Gen5ShaderInstruction branch) => branch.Opcode switch
        {
            "SCbranchExecz" => HalfLocalExecCondition(zero: true),
            "SCbranchVccz" => HalfVccCondition(branch),     // no lane on: VCC is 0
            _ => $"({HalfVccCondition(branch)} || {HalfLocalExecCondition(zero: true)})",
        };

        private bool? _loadsBuffersAlike;

        private bool LoadsAlike(Gen5ShaderInstruction load) =>
            load.Encoding == Gen5ShaderEncoding.Ds
                ? ComputeThreads == 64 && LdsBarriersBefore() is not null
                : _loadsBuffersAlike ??=
                    !_request.Program.Instructions.Any(instruction => (AccessOf(instruction).Stores & StoredMemory.Buffer) != 0) &&
                    // ADD_TID_ENABLE puts the lane into the address.
                    _request.Resources.Info.Buffers.All(static buffer => buffer.PackedStride != PortableBufferWord.RuntimeFlags &&
                        (buffer.PackedStride & (1u << PortableBufferWord.AddThreadIdBit)) == 0);
    }
}
