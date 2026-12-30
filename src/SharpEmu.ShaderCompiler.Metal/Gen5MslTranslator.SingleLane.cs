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
public static partial class Gen5MslTranslator
{
    private static long _singleLanePrograms;
    private static long _singleLanesRefused;

    /// <summary>Pixel programs written so that each fragment runs on its own (<see cref="Gen5MslCodegenOptions.SinglePixelLanes"/>).</summary>
    public static long SingleLanePrograms => Interlocked.Read(ref _singleLanePrograms);

    /// <summary>Pixel programs the analysis let run fragment by fragment and that were translated again with wave lanes,
    /// because of how their text came out. Each is logged as [MSL][SINGLE-LANE].</summary>
    public static long SingleLanesRefused => Interlocked.Read(ref _singleLanesRefused);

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

        /// <summary>How deep the text being assembled is inside conditionals and loops fragments leave on their own.</summary>
        private int _laneConstructs;
        private bool[]? _derivativeBlocks;

        /// <summary>Why the single-lane form cannot be used after all, found while the body was assembled.</summary>
        public string? SingleLaneRefusal { get; private set; }

        public bool RunsSingleLanes => _singleLanes is not null;

        private Gen5SingleLanePlan? PlanSingleLanes(out string? reason)
        {
            reason = null;
            if (_stage != Gen5MslStage.Pixel || !_request.EnableGraphicsSubgroupOperations || !_options.SinglePixelLanes)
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
                new Gen5SingleLaneAnalysis.MaskLayout(MaskIsOneRegister, VccIsLowHalfOnly, EntryExecIsFull: !PixelExecExcludesHelpers),
                out reason);
            reason = plan is null ? reason : null;
            return plan;
        }

        /// <summary>SCC of the bitwise result <paramref name="value"/>: whether it is not 0, or in the single-lane form of a
        /// lane mask whether this lane's bit is set. The bits above it are no lanes, and a NOT sets them.</summary>
        private string ResultIsSet(Gen5ShaderInstruction instruction, string value, string zero) =>
            _singleLanes is { } plan && plan.LaneScc.Contains(instruction.Pc)
                ? $"({value} & 1{zero[1..]}) != {zero}"
                : $"{value} != {zero}";

        /// <summary>The condition of a VCCZ/VCCNZ branch on a lane mask in the single-lane form; null for any other.</summary>
        private string? LaneVccCondition(Gen5ShaderInstruction instruction) =>
            _singleLanes is { } plan && plan.LaneVccBranches.Contains(instruction.Pc)
                ? instruction.Opcode == "SCbranchVccz" ? "!vcc" : "vcc"
                : null;

        private bool IsLaneBranch(int block) =>
            _singleLanes is { } plan && _blockTerminators[block] is { Kind: TerminatorKind.CondJump, BranchPc: { } pc } &&
            plan.LaneBranches.Contains(pc);

        private bool HoldsLaneBranch(bool[] body)
        {
            for (var block = 0; block < body.Length; block++)
            {
                if (body[block] && IsLaneBranch(block))
                {
                    return true;
                }
            }

            return false;
        }

        // The text decides, not the opcode: a level a min/max filter or an offset needs is computed from derivatives too.
        private bool TakesDerivatives(int block)
        {
            if (_derivativeBlocks is null)
            {
                _derivativeBlocks = new bool[_blockText.Count];
                for (var index = 0; index < _derivativeBlocks.Length; index++)
                {
                    _derivativeBlocks[index] = Gen5MslTranslator.TakesDerivatives(_blockText[index]);
                }
            }

            return _derivativeBlocks[block];
        }

        // Called for every copy of a block the structured body gets.
        private void NoteStructuredBlock(int block)
        {
            if (_laneConstructs != 0 && SingleLaneRefusal is null && TakesDerivatives(block))
            {
                SingleLaneRefusal = $"block {block} takes derivatives and was written where fragments may be alone";
            }
        }

        // The labelled form and the dispatcher keep no nesting to judge a block's place by.
        private void NoteFlatBody(string form)
        {
            // What an attempt at the structured form found went with that attempt.
            SingleLaneRefusal = null;
            if (_singleLanes is not { LaneBranches.Count: > 0 })
            {
                return;
            }

            for (var block = 0; block < _blockText.Count; block++)
            {
                if (TakesDerivatives(block))
                {
                    SingleLaneRefusal = $"block {block} takes derivatives and the program is written {form}";
                    return;
                }
            }
        }
    }
}
