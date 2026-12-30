// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// Pixel programs that run each fragment on its own.
//
// A pixel program's masks are the ballots of its SIMD-group, and a branch on one is taken by the whole group, because an
// instruction may ask for another lane or count a mask's bits. Most programs never do. Metal cannot see through a ballot: it
// keeps every mask alive as a number and every fragment in a body only one of its neighbours needs. Gen5SingleLaneAnalysis
// proves from the data flow that a program computes the same when a mask holds the fragment's own bit alone; it is then written
// in the form the vertex stage always has (IsSingleLaneStage). The proof is about the guest's control flow graph. The structured
// form may write a shared block twice, once inside a branch only some fragments take, which is no harm unless the block takes
// derivatives: such a program is translated again with wave lanes.
//
// A program that does need its neighbours keeps real lanes, but its masks can still hold the fragment's own bit when nothing reads
// them as numbers (MasksHoldLaneBits, Gen5MslCodegenOptions.PixelLaneBits). An instruction that needs the wave's EXEC ballots the
// lane's bit there. A branch with such an instruction, or a derivative, behind it is taken by the wave, by simd_any of the bit;
// S_WQM asks quad_any. Bit 0 of a mask is the lane's; the bits above it are those of the lanes that never ran, which all have
// the same: a ballot leaves them 0 and a NOT sets them. sharpemu_guest_exec takes them from there (AbsentLanes).
// A scalar instruction that needs the wave's mask as a number gets it from a ballot around that one instruction (MaskNumbers).
public static partial class Gen5MslTranslator
{
    private static long _singleLanePrograms;
    private static long _singleLanesRefused;

    /// <summary>Pixel programs written so that each fragment runs on its own (<see cref="Gen5MslCodegenOptions.SinglePixelLanes"/>).</summary>
    public static long SingleLanePrograms => Interlocked.Read(ref _singleLanePrograms);

    /// <summary>Pixel programs the analysis let run fragment by fragment and that were translated again with wave lanes,
    /// because of how their text came out. Each is logged as [MSL][SINGLE-LANE].</summary>
    public static long SingleLanesRefused => Interlocked.Read(ref _singleLanesRefused);

    private static long _laneBitPrograms;
    private static long _laneBitsRefused;

    /// <summary>Pixel programs with wave lanes whose masks hold the fragment's own bit (<see cref="Gen5MslCodegenOptions.PixelLaneBits"/>).</summary>
    public static long LaneBitPrograms => Interlocked.Read(ref _laneBitPrograms);

    /// <summary>The same as <see cref="SingleLanesRefused"/> for those that could not be planned again with more branches of the wave, logged as [MSL][LANE-BITS].</summary>
    public static long LaneBitsRefused => Interlocked.Read(ref _laneBitsRefused);

    private static long _ballotPrograms;

    /// <summary>Pixel programs that keep a ballot for every mask because neither form holds for them. Each is logged as
    /// [MSL][BALLOTS] with what stood in the way (<see cref="Gen5MslShader.WaveLanesReason"/>).</summary>
    public static long BallotPrograms => Interlocked.Read(ref _ballotPrograms);

    /// <summary>Whether a block's MSL needs the other fragments of the SIMD-group or the quad there.</summary>
    internal static bool NeedsOtherLanes(string text) =>
        text.Contains("simd_", StringComparison.Ordinal) || text.Contains("quad_", StringComparison.Ordinal) ||
        text.Contains("sharpemu_ballot(", StringComparison.Ordinal) || text.Contains("sharpemu_present_lane(", StringComparison.Ordinal) ||
        text.Contains("threadgroup_barrier(", StringComparison.Ordinal);

    /// <summary>Whether a block's MSL asks for the quad's derivatives, itself or for a level of detail.</summary>
    internal static bool TakesDerivatives(string text)
    {
        foreach (var line in text.AsSpan().EnumerateLines())
        {
            if (line.Contains("dfdx(", StringComparison.Ordinal) || line.Contains("dfdy(", StringComparison.Ordinal) ||
                line.Contains("fwidth(", StringComparison.Ordinal) || line.Contains("clamped_lod(", StringComparison.Ordinal) ||
                ((line.Contains(".sample(", StringComparison.Ordinal) || line.Contains(".sample_compare(", StringComparison.Ordinal)) &&
                 !line.Contains("level(", StringComparison.Ordinal) && !line.Contains("metal::gradient", StringComparison.Ordinal)))
            {
                return true;
            }
        }

        return false;
    }

    private sealed partial class CompilationContext
    {
        private readonly Gen5SingleLanePlan? _singleLanes;
        private readonly string? _waveLanesReason;
        private readonly Gen5SingleLanePlan? _laneBits;
        private readonly string? _laneBitsReason;

        /// <summary>The branches of the conditionals and loops around the text being assembled that fragments leave on their
        /// own.</summary>
        private readonly List<uint> _laneConstructs = [];
        private bool[]? _togetherBlocks;

        /// <summary>Why the single-lane form cannot be used after all, found while the body was assembled.</summary>
        public string? SingleLaneRefusal { get; private set; }

        /// <summary>The branches that must not be the fragments' own for that reason. Masks that hold lane bits can leave them to
        /// the wave.</summary>
        public HashSet<uint> BranchesForTheWave { get; } = [];

        public bool RunsSingleLanes => _singleLanes is not null;

        /// <summary>Real wave lanes, but bit 0 of a mask register is this lane's.</summary>
        public bool MasksHoldLaneBits => _laneBits is not null;

        // What either form was planned with.
        private Gen5SingleLanePlan? LanePlan => _singleLanes ?? _laneBits;

        /// <summary>The bit of a mask register that is this lane's. sharpemu_lane is 0 itself in the single-lane form.</summary>
        private string MaskLane => MasksHoldLaneBits ? "0u" : "sharpemu_lane";

        /// <summary>The mask register's value for the lanes where <paramref name="condition"/> holds.</summary>
        private string MaskOf(string condition) => MasksHoldLaneBits ? $"({condition}) ? 1u : 0u" : $"sharpemu_ballot({condition})";

        /// <summary>The bits the lanes that never ran have in an EXEC low dword, before it is limited to those that do.</summary>
        private string AbsentLanes(string low) => MasksHoldLaneBits ? $"(uint)((int)({low}) >> 31)" : low;

        /// <summary>S_WQM of a mask that holds lane bits: the quad is asked unless its lanes are known to agree.</summary>
        private string QuadMask(Gen5ShaderInstruction instruction, string mask, string suffix) =>
            _laneBits is { } plan && plan.QuadMasks.Contains(instruction.Pc)
                ? $"(({mask} & ~1{suffix}) | (quad_any(({mask} & 1{suffix}) != 0{suffix}) ? 1{suffix} : 0{suffix}))"
                : mask;

        private Gen5SingleLanePlan? PlanSingleLanes(out string? reason) =>
            PlanLanes(_options.SinglePixelLanes, crossLanes: false, null, out reason);

        private Gen5SingleLanePlan? PlanLaneBits(IReadOnlySet<uint> waveBranches, out string? reason) =>
            _stage == Gen5MslStage.Compute
                ? PlanComputeLaneBits(waveBranches, out reason)
                : PlanLanes(_options.PixelLaneBits, crossLanes: true, waveBranches, out reason);

        private Gen5SingleLanePlan? PlanLanes(bool enabled, bool crossLanes, IReadOnlySet<uint>? waveBranches, out string? reason)
        {
            reason = null;
            if (_stage != Gen5MslStage.Pixel || !_request.EnableGraphicsSubgroupOperations || !enabled)
            {
                return null;
            }

            if (Gen5PixelOrder.Find(_request.Program.Instructions) is not null)
            {
                reason = "waits for older waves in pixel order";
                return null;
            }

            var plan = Gen5SingleLaneAnalysis.Analyze(
                _request.Program,
                new Gen5SingleLaneAnalysis.MaskLayout(
                    MaskIsOneRegister, VccIsLowHalfOnly, EntryExecIsFull: !PixelExecExcludesHelpers, crossLanes,
                    FollowsSpills: _options.PixelLaneSpills, SkipsUnread: _options.PixelUnreadMasks, BallotsNumbers: _options.PixelMaskNumbers),
                out reason,
                waveBranches,
                // The copies LaneSpillPlan() keeps in this form.
                _options.PixelLaneSpills && (!crossLanes || _options.LaneSpillCopies) ? Gen5LaneSpillAnalysis.Analyze(_request.Program) : null,
                MoveRelativeOffsets);
            reason = plan is null ? reason : null;
            return plan;
        }

        /// <summary>Whether registers have to be converted around the instruction, which no EXEC run may hold.</summary>
        private bool ConvertsMasks(Gen5ShaderInstruction instruction) =>
            _laneBits is { } plan && (plan.MaskNumbers.ContainsKey(instruction.Pc) || plan.NumberMasks.ContainsKey(instruction.Pc));

        /// <summary>Puts the form the instruction reads into the registers it needs converted: the wave's mask for one it reads
        /// as a number, the lane's bit for a number it reads as a mask. Returns the lines that put back what they held.</summary>
        private List<string> ConvertMasks(Gen5ShaderInstruction instruction)
        {
            List<string> restores = [];
            if (_laneBits is not { } plan)
            {
                return restores;
            }

            foreach (var (register, isOverwritten) in plan.MaskNumbers.GetValueOrDefault(instruction.Pc) ?? [])
            {
                var name = Keep(register, isOverwritten);
                Line(register == SccNumber ? "scc = simd_any(scc);" : $"{name} = sharpemu_ballot(({name} & 1u) != 0u);");
            }

            foreach (var (register, isOverwritten) in plan.NumberMasks.GetValueOrDefault(instruction.Pc) ?? [])
            {
                var name = Keep(register, isOverwritten);
                Line($"{name} = ({name} >> sharpemu_lane) & 1u;");
                if (register == VccLoRegister)
                {
                    // Nothing reads the bool while VCC holds a number, so it stays.
                    Line($"vcc = {name} != 0u;");
                }
            }

            return restores;

            string Keep(int register, bool isOverwritten)
            {
                var name = register == SccNumber ? "scc" : $"s[{register}]";
                if (!isOverwritten)
                {
                    restores.Add($"{name} = {Temp(register == SccNumber ? "bool" : "uint", name)};");
                }

                return name;
            }
        }

        // Gen5MaskNumber.Register of SCC.
        private const int SccNumber = 128;

        /// <summary>SCC of the bitwise result <paramref name="value"/>: whether it is not 0, or in the single-lane form of a
        /// lane mask whether this lane's bit is set. The bits above it are no lanes, and a NOT sets them.</summary>
        private string ResultIsSet(Gen5ShaderInstruction instruction, string value, string zero) =>
            LanePlan is { } plan && plan.LaneScc.Contains(instruction.Pc)
                ? $"({value} & 1{zero[1..]}) != {zero}"
                : $"{value} != {zero}";

        /// <summary>The condition of a VCCZ/VCCNZ branch on a lane mask in the single-lane form; null for any other.</summary>
        private string? LaneVccCondition(Gen5ShaderInstruction instruction) =>
            LanePlan is { } plan && plan.LaneVccBranches.Contains(instruction.Pc)
                ? instruction.Opcode == "SCbranchVccz" ? "!vcc" : "vcc"
                : null;

        // Whether VCC has any bit set, those of lanes that never ran included: all bits above the lane's own are theirs.
        private string VccOfAbsentLanes =>
            $"simd_any(vcc) || {(VccIsLowHalfOnly ? "" : $"s[{VccHiRegister}] != 0u || ")}" +
            $"((s[{VccLoRegister}] >> 31) != 0u && sharpemu_ballot(true) != 0xFFFFFFFFu)";

        /// <summary>The condition of a branch the wave takes by masks that hold lane bits; null for any other.</summary>
        private string? WaveBranchCondition(Gen5ShaderInstruction instruction) =>
            _laneBits is { } plan && plan.WaveBranches.Contains(instruction.Pc)
                ? instruction.Opcode switch
                {
                    "SCbranchExecz" => "!simd_any(exec)",
                    "SCbranchExecnz" => "simd_any(exec)",
                    "SCbranchVccz" => plan.AbsentBranches.Contains(instruction.Pc) ? $"!({VccOfAbsentLanes})" : "!simd_any(vcc)",
                    "SCbranchVccnz" => plan.AbsentBranches.Contains(instruction.Pc) ? VccOfAbsentLanes : "simd_any(vcc)",
                    "SCbranchScc0" => "!simd_any(scc)",
                    "SCbranchScc1" => "simd_any(scc)",
                    _ => null,
                }
                : null;

        private bool IsLaneBranch(int block) =>
            IsLaneSkip(block) || LanePlan is { } plan && _blockTerminators[block] is { Kind: TerminatorKind.CondJump, BranchPc: { } pc } &&
            plan.LaneBranches.Contains(pc);

        // Opens a conditional or, with its blocks, a loop; what it returns goes to LeaveLaneConstruct.
        private int EnterLaneBranch(int block)
        {
            var depth = _laneConstructs.Count;
            if (IsLaneBranch(block))
            {
                _laneConstructs.Add(_blockTerminators[block].BranchPc!.Value);
            }

            return depth;
        }

        private int EnterLoop(bool[] body)
        {
            var depth = _laneConstructs.Count;
            for (var block = 0; block < body.Length; block++)
            {
                if (body[block] && !StaysInItsRound(block, body) && !SkipsInItsRound(block, body))
                {
                    EnterLaneBranch(block);
                }
            }

            return depth;
        }

        private void LeaveLaneConstruct(int depth) => _laneConstructs.RemoveRange(depth, _laneConstructs.Count - depth);

        private void ResetLaneConstructs()
        {
            _laneConstructs.Clear();
            BranchesForTheWave.Clear();
            SingleLaneRefusal = null;
        }

        // Whether the fragments have to come to the block together: for the quad's derivatives, or for one another. The text
        // decides, not the opcode: a level a min/max filter or an offset needs is computed from derivatives too.
        private bool NeedsFragmentsTogether(int block)
        {
            if (_togetherBlocks is null)
            {
                _togetherBlocks = new bool[_blockText.Count];
                for (var index = 0; index < _togetherBlocks.Length; index++)
                {
                    _togetherBlocks[index] = TakesDerivatives(_blockText[index]) ||
                        (MasksHoldLaneBits && (NeedsOtherLanes(_blockText[index]) || NeedsOtherLanes(_blockTerminators[index].Condition ?? string.Empty)));
                }
            }

            return _togetherBlocks[block];
        }

        // Called for every copy of a block the structured body gets.
        private void NoteStructuredBlock(int block)
        {
            if (TakesLaneSkips)
            {
                NoteLaneSkipBlock(block);
            }
            else if (_stage == Gen5MslStage.Compute)
            {
                NoteStructuredComputeBlock(block);
            }
            else if (_laneConstructs.Count != 0 && NeedsFragmentsTogether(block))
            {
                BranchesForTheWave.UnionWith(_laneConstructs);
                SingleLaneRefusal ??= $"block {block} needs its quad or wave and was written where fragments may be alone";
            }
        }

        // The labelled form and the dispatcher keep no nesting to judge a block's place by.
        private void NoteFlatBody(string form)
        {
            // What an attempt at the structured form found went with that attempt.
            ResetLaneConstructs();
            if (TakesLaneSkips)
            {
                RefuseLaneSkips(form);
                return;
            }

            if (LanePlan is not { LaneBranches: { Count: > 0 } branches })
            {
                return;
            }

            for (var block = 0; block < _blockText.Count; block++)
            {
                if (NeedsFragmentsTogether(block))
                {
                    BranchesForTheWave.UnionWith(branches);
                    SingleLaneRefusal = $"block {block} needs its quad or wave and the program is written {form}";
                    return;
                }
            }
        }
    }
}
