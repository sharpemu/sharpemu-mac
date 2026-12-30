// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// Wave32 compute programs whose masks hold the lane's own bit.
//
// A guest wave32 is one SIMD-group, so a compute program's masks were the ballots of it: one for every compare, for every
// V_CMPX and for EXEC at every S_AND_SAVEEXEC, and each branch on EXECZ was the whole group's. Metal sees neither that a mask is
// the compare it was made from nor that EXEC is set in every lane that is in a body, so the guards inside the body stay as well.
// The big material and light kernels of an open-world title had a thousand ballots and three thousand guards each.
//
// Gen5SingleLaneAnalysis follows the masks as it does for a pixel program with cross-lane reads (Gen5MslTranslator.SingleLane.cs).
// Two things differ. Compute programs do read masks as numbers here and there (a bit count, a V_MBCNT, a mask parked in a lane),
// and numbers as masks: the register is converted for that instruction alone and put back behind it. And a scalar parked in a
// VGPR lane that only its copy is read from needs no lane at all.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private Gen5SingleLanePlan? PlanComputeLaneBits(IReadOnlySet<uint> waveBranches, out string? reason)
        {
            reason = null;
            if (!_options.ComputeLaneBits || _waveLaneCount != 32 || LaunchesWithExecMask)
            {
                return null;
            }

            var plan = Gen5SingleLaneAnalysis.Analyze(
                _request.Program,
                new Gen5SingleLaneAnalysis.MaskLayout(MaskIsOneRegister, VccIsLowHalfOnly, EntryExecIsFull: true, CrossLanes: true, Compute: true, AllLanesRun),
                out reason,
                waveBranches,
                LaneSpillPlan());
            reason = plan is null ? reason : null;
            return plan;
        }

        // A host SIMD-group is full when the group is made of whole ones and the dispatch of whole groups.
        private bool AllLanesRun => ComputeThreads % 32 == 0 && !ComputeGroupCanBePartial;

        /// <summary>Whether registers have to be converted around the instruction, which no EXEC run may hold.</summary>
        private bool ConvertsMasks(Gen5ShaderInstruction instruction) =>
            _laneBits is { } plan && (plan.MaskNumbers.ContainsKey(instruction.Pc) || plan.NumberMasks.ContainsKey(instruction.Pc) ||
                plan.SccNumbers.Contains(instruction.Pc));

        /// <summary>Puts the form the instruction reads into the registers it needs converted, and returns those to put back.</summary>
        private List<(int Register, string Kept)>? ConvertMasks(Gen5ShaderInstruction instruction)
        {
            if (!ConvertsMasks(instruction))
            {
                return null;
            }

            var kept = new List<(int Register, string Kept)>();
            if (_laneBits!.SccNumbers.Contains(instruction.Pc))
            {
                Line("scc = simd_any(scc);");
            }

            if (_laneBits.MaskNumbers.TryGetValue(instruction.Pc, out var masks))
            {
                foreach (var register in masks.Order())
                {
                    Keep(register);
                    Line($"s[{register}] = sharpemu_ballot((s[{register}] & 1u) != 0u);");
                }
            }

            if (_laneBits.NumberMasks.TryGetValue(instruction.Pc, out var numbers))
            {
                foreach (var register in numbers.Order())
                {
                    Keep(register);
                    Line($"s[{register}] = (s[{register}] >> sharpemu_lane) & 1u;");
                    if (register == VccLoRegister)
                    {
                        // Nothing reads the bool while VCC holds a number, so it stays.
                        Line($"vcc = s[{register}] != 0u;");
                    }
                }
            }

            return kept;

            void Keep(int register)
            {
                var value = Temp("uint", $"s[{register.ToString(CultureInfo.InvariantCulture)}]");
                if (!Gen5SingleLaneAnalysis.WritesRegister(instruction, register, VccIsLowHalfOnly))
                {
                    kept.Add((register, value));
                }
            }
        }

        // By block, its first PC and how often the text of its instructions that ask only the lanes that are on asks.
        private readonly Dictionary<int, (uint Pc, int Asks)> _laneUses = [];

        private void BeginLaneUses(int block, uint pc)
        {
            if (_stage == Gen5MslStage.Compute && MasksHoldLaneBits)
            {
                _laneUses[block] = (pc, 0);
            }
        }

        private void NoteLaneUse(int block, Gen5ShaderInstruction instruction, int start)
        {
            if (_laneBits is { } plan && _laneUses.TryGetValue(block, out var uses) && plan.AsksLanesThatAreOn(instruction))
            {
                _laneUses[block] = uses with { Asks = uses.Asks + CountLaneUses(_body.ToString(start, _body.Length - start)) };
            }
        }

        private static int CountLaneUses(string text)
        {
            var count = 0;
            foreach (var token in (ReadOnlySpan<string>)["simd_", "quad_", "sharpemu_ballot(", "sharpemu_present_lane(", "threadgroup_barrier("])
            {
                for (var at = text.IndexOf(token, StringComparison.Ordinal); at >= 0; at = text.IndexOf(token, at + 1, StringComparison.Ordinal))
                {
                    count++;
                }
            }

            return count;
        }

        /// <summary>A block of a compute program may stand where some lanes have left if they left by a branch it is behind
        /// (<see cref="Gen5SingleLanePlan.Regions"/>) and it asks only for lanes that are on. The text decides about the rest: what
        /// it asks beyond the instructions the proof covers is asked of the wave.</summary>
        private void NoteStructuredComputeBlock(int block)
        {
            if (_laneConstructs.Count == 0 || !NeedsFragmentsTogether(block))
            {
                return;
            }

            var (pc, asks) = _laneUses[block];
            var needsWave = CountLaneUses(_blockText[block]) != asks;
            foreach (var branch in _laneConstructs)
            {
                if (needsWave || !_laneBits!.Regions.TryGetValue(branch, out var region) || !region.Contains(pc))
                {
                    BranchesForTheWave.Add(branch);
                    SingleLaneRefusal ??= $"block {block} needs its wave and was written where lanes may be alone";
                }
            }
        }

        /// <summary>Whether the lanes a branch in a loop parts meet again before the loop's next round, so that it is no way for a
        /// lane to be in another round than the rest.</summary>
        private bool StaysInItsRound(int block, bool[] loop)
        {
            if (_stage != Gen5MslStage.Compute || !MasksHoldLaneBits || !IsLaneBranch(block) ||
                !_laneBits!.Regions.TryGetValue(_blockTerminators[block].BranchPc!.Value, out var region))
            {
                return false;
            }

            // Behind it lies neither the branch itself, by way of the next round, nor a block outside the loop.
            for (var other = 0; other < loop.Length; other++)
            {
                if (_laneUses.TryGetValue(other, out var uses) && region.Contains(uses.Pc) && (!loop[other] || other <= block))
                {
                    return false;
                }
            }

            return true;
        }

        private void RestoreConvertedMasks(List<(int Register, string Kept)>? converted)
        {
            foreach (var (register, value) in converted ?? [])
            {
                Line($"s[{register}] = {value};");
            }
        }
    }
}
