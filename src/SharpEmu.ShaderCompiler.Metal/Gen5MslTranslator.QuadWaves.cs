// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// Pixel programs whose wave is one quad.
//
// Which fragments share a wave is the rasterizer's choice, and a program cannot know it: a wave that holds a single quad and no
// other fragment is one the guest's hardware makes whenever a triangle covers no more. So a pixel program that asks its wave
// something may ask its quad instead, and every value it gets is one it could have got on the guest. The quad is the least there
// is: derivatives and S_WQM are its own.
//
// It is worth much. A loop over the descriptors or lights that a wave's fragments name between them (each lane sets a bit, an OR
// over the wave, one pass a bit) makes one pass a quad where it made one for every value in the SIMD-group, and a branch runs for
// the fragments of the quads that take it.
//
// The lanes that never ran were always part of the pixel stage (sharpemu_guest_exec, sharpemu_present_lane): a SIMD-group of
// fragments is seldom full. Here they are all but the first four, so the text is the same with other names for its operations.
// Programs that wait for older waves in pixel order keep the SIMD-group: they count on how waves follow each other.
//
// Whole-wave code is the exception to "a lane that never ran holds nothing". It turns every lane of the wave on, gives those
// outside the fragments an identity, and then reads lane 31: on the guest a one-quad wave has that lane, here it has no thread
// and a read of it is the reader's own value (ReadGraphicsLane), which in a scan is another number in every lane. A full
// SIMD-group holds the lane. So where EXEC may leave the launch, every read that can reach past the quad has to be one that is
// replaced: by a reduction, a spill's copy or a lane slot. Otherwise the program keeps the SIMD-group.
public static partial class Gen5MslTranslator
{
    private static long _quadWavePrograms;

    /// <summary>Pixel programs whose wave is one quad (<see cref="Gen5MslCodegenOptions.QuadWaves"/>).</summary>
    public static long QuadWavePrograms => Interlocked.Read(ref _quadWavePrograms);

    private const string QuadBallot = """
        static inline uint sharpemu_quad_ballot(bool value)
        {
            return (uint)(quad_vote::vote_t)quad_ballot(value) & 0xFu;
        }

        """;

    // Of a program Metal may run once per sample (RunsQuadsNoThreadExecutes): a lane that does not execute votes for neither.
    private const string LiveQuadBallot = """
        static inline uint sharpemu_quad_ballot(bool value)
        {
            return ((uint)(quad_vote::vote_t)quad_ballot(value && simd_is_helper_thread()) |
                (uint)(quad_vote::vote_t)quad_ballot(value && !simd_is_helper_thread())) & 0xFu;
        }

        """;

    private const string QuadWaveFunctions = """

        // sharpemu_present_lane of a wave that is one quad.
        static inline uint sharpemu_quad_present_lane(uint lane)
        {
            uint present = sharpemu_quad_ballot(true);
            uint below = present & (0xFFFFFFFFu >> (31u - (lane & 31u)));
            return below != 0u ? 31u - clz(below) : (present != 0u ? ctz(present) : (lane & 31u));
        }


        """;

    private sealed partial class CompilationContext
    {
        // The lane reads that a wave reduction answers, and the row exchanges inside one, by instruction index.
        private readonly HashSet<int> _reducedLaneReads = [];

        /// <summary>Whether the program can give a value to a lane past the quad and read it back from there.</summary>
        private bool ReadsLanesPastTheQuad()
        {
            var program = _request.Program;
            if (Gen5LaunchMaskAnalysis.ExecStaysWithinLaunch(program))
            {
                return false;
            }

            for (var index = 0; index < program.Instructions.Count; index++)
            {
                if (!_reducedLaneReads.Contains(index) && MayReadPastTheQuad(program.Instructions[index]))
                {
                    return true;
                }
            }

            return false;
        }

        private bool MayReadPastTheQuad(Gen5ShaderInstruction instruction)
        {
            switch (instruction.Control)
            {
                // A quad's own lanes, or lanes below the reader.
                case Gen5DppControl dpp when dpp.Control is <= 0xFF or >= 0x111 and <= 0x11F:
                    return false;
                case Gen5DppControl or Gen5Dpp8Control:
                    return true;
                // DS_SWIZZLE's QUAD_PERM.
                case Gen5DataShareControl { Offset1: 0x80 } when instruction.Opcode == "DsSwizzleB32":
                    return false;
            }

            if (instruction.Opcode == "VReadlaneB32")
            {
                if (LaneSpillPlan()?.CopyReads.ContainsKey(instruction.Pc) == true)
                {
                    return false;
                }

                return !TryGetGuestLane(instruction, out var lane) || (lane >= 4 &&
                    (GuestLanes.Holds.Contains(instruction.Sources[0].Value) ||
                        !GuestLanes.Slots.Contains((instruction.Sources[0].Value, lane))));
            }

            return instruction.Opcode.StartsWith("VPermlane", StringComparison.Ordinal) ||
                instruction.Opcode is "DsSwizzleB32" or "DsBpermuteB32" or "DsPermuteB32";
        }

        /// <summary>Gives the operations of the wave in the program's own text, from <paramref name="start"/> on, to the quad.</summary>
        private void NarrowWavesToQuads(StringBuilder source, int start)
        {
            if (!_options.QuadWaves || _stage != Gen5MslStage.Pixel || !HasRealWaveLanes ||
                Gen5PixelOrder.Find(_request.Program.Instructions) is not null || ReadsLanesPastTheQuad())
            {
                return;
            }

            var text = source.ToString(start, source.Length - start);
            var narrowed = QuadForms(text);
            if (narrowed is null || ReferenceEquals(narrowed, text))
            {
                return;
            }

            source.Length = start;
            if (narrowed.Contains("sharpemu_quad_", StringComparison.Ordinal))
            {
                source.Append(RunsQuadsNoThreadExecutes ? LiveQuadBallot : QuadBallot).Append(QuadWaveFunctions);
            }

            source.Append(narrowed);
            Interlocked.Increment(ref _quadWavePrograms);
        }
    }

    /// <summary>The text with every operation of the SIMD-group as the quad's, the same text if it has none, or null if it has one
    /// that a quad does not.</summary>
    internal static string? QuadForms(string text)
    {
        foreach (Match operation in SimdOperation().Matches(text))
        {
            if (operation.Groups["name"].Value is not ("any" or "all" or "or" or "and" or "xor" or "sum" or "min" or "max" or "shuffle" or
                "broadcast" or "broadcast_first" or "is_helper_thread"))
            {
                return null;
            }
        }

        if (!NeedsOtherLanes(text))
        {
            return text;
        }

        var narrowed = SimdOperation().Replace(text, static operation =>
            operation.Groups["name"].Value == "is_helper_thread" ? operation.Value : $"quad_{operation.Groups["name"].Value}");
        return narrowed
            .Replace("sharpemu_ballot(", "sharpemu_quad_ballot(", StringComparison.Ordinal)
            .Replace("sharpemu_present_lane(", "sharpemu_quad_present_lane(", StringComparison.Ordinal)
            .Replace("[[thread_index_in_simdgroup]]", "[[thread_index_in_quadgroup]]", StringComparison.Ordinal);
    }

    [GeneratedRegex(@"\bsimd_(?<name>\w+)", RegexOptions.CultureInvariant)]
    private static partial Regex SimdOperation();
}
