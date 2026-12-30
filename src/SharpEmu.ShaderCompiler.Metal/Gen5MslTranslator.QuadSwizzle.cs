// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

// DPP reads whose source lane is known to run.
//
// A pixel program takes a derivative by hand with DPP quad_perm: two reads of a neighbour in the 2x2 quad and a subtraction.
// The general form (Gen5MslTranslator.PartialLanes.cs) asks the SIMD-group for each read whether the source lane was launched
// and whether its EXEC bit is set, with a guest mask for the lanes that have no thread. A quad has no such lanes: Metal launches
// all four fragments of it, helpers included, and a block with a quad_ or simd_ function is entered by the whole SIMD-group
// (NeedsOtherLanes). The source lane can then put the zero of an EXEC-clear lane in the value itself, and one quad function
// carries it over. The same holds for the lanes of a compute SIMD-group that is always full. The registers are the same bits.
public static partial class Gen5MslTranslator
{
    /// <summary>The MSL lane-in-quad a quad_perm control reads, and whether it is the same constant for all four lanes. Every
    /// selector is written as <c>(lane &amp; a) ^ b</c> where such a and b exist, else as a shift of the control.</summary>
    internal static (string Lane, bool Constant) QuadSource(uint control)
    {
        for (var kept = 0u; kept < 4; kept++)
        {
            for (var flipped = 0u; flipped < 4; flipped++)
            {
                var matches = true;
                for (var lane = 0u; lane < 4; lane++)
                {
                    matches &= ((lane & kept) ^ flipped) == ((control >> (int)(lane * 2)) & 3u);
                }

                if (matches)
                {
                    return kept == 0 ? ($"{flipped}u", true)
                        : flipped == 0 ? ($"(sharpemu_lane & {kept}u)", false)
                        : ($"((sharpemu_lane & {kept}u) ^ {flipped}u)", false);
                }
            }
        }

        return ($"(({control}u >> ((sharpemu_lane & 3u) * 2u)) & 3u)", false);
    }

    private sealed partial class CompilationContext
    {
        /// <summary>Whether all four lanes of a fragment's quad are at the instruction being written. Where fragments take branches
        /// of their own, those of the quad could be on either way, in another round of a loop or out of the program.</summary>
        private bool _quadIsWhole;

        private bool QuadIsWholeAt(uint pc) =>
            _options.RunningLaneSwizzles && _stage == Gen5MslStage.Pixel && !IsSingleLaneStage &&
            (_laneBits is null || _laneBits.LanesAreTogether(pc));

        /// <summary>Whether every lane of a compute SIMD-group runs from the entry to the end.</summary>
        private bool ComputeLanesAllRun =>
            _options.RunningLaneSwizzles && _stage == Gen5MslStage.Compute && _request.Tessellation is null &&
            !PadsPartialWave && ComputeThreads % 32 == 0 && (!ComputeGroupCanBePartial || LaunchesWithExecMask);

        /// <summary>The value a DPP16 operand reads, 0 for a source lane that is out of the row or has its EXEC bit clear
        /// without FI; null where a source lane may have no thread.</summary>
        private string? TryReadRunningLane(Gen5DppControl control, string stored)
        {
            var value = control.FetchInactive ? stored : $"(exec ? {stored} : 0u)";
            if (control.Control <= 0xFF && _quadIsWhole)
            {
                var (lane, constant) = QuadSource(control.Control);
                return Temp("uint", constant ? $"quad_broadcast({value}, (ushort){lane})" : $"quad_shuffle({value}, (ushort){lane})");
            }

            if (!ComputeLanesAllRun)
            {
                return null;
            }

            var (targetLane, inRange) = EmitDppSourceLane(control);
            if (inRange == "true")
            {
                return Temp("uint", $"simd_shuffle({value}, (ushort)({targetLane} & 31u))");
            }

            var shuffled = Temp("uint", $"simd_shuffle({value}, (ushort)((({inRange}) ? {targetLane} : sharpemu_lane) & 31u))");
            return Temp("uint", $"({inRange}) ? {shuffled} : 0u");
        }

        /// <summary>Whether a DPP16 instruction writes its destination in this lane, for the controls that need no question to
        /// another lane, or one the quad answers; null for the rest.</summary>
        private string? TryRunningLaneWriteEnabled(Gen5DppControl control)
        {
            // ROW_MASK and BANK_MASK with all bits set gate nothing.
            if (!_options.RunningLaneSwizzles || (control.RowMask & 15) != 15 || (control.BankMask & 15) != 15)
            {
                return null;
            }

            if (control.BoundControl)
            {
                return "true";
            }

            if (control.Control > 0xFF || !_quadIsWhole)
            {
                return null;
            }

            if (control.FetchInactive)
            {
                return "true";
            }

            var (lane, constant) = QuadSource(control.Control);
            return Temp("bool", constant
                ? $"quad_broadcast(exec ? 1u : 0u, (ushort){lane}) != 0u"
                : $"quad_shuffle(exec ? 1u : 0u, (ushort){lane}) != 0u");
        }
    }
}
