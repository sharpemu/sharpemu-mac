// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

// The entry of a compute program, which is most of a small one.
//
// A dispatch without a thread count launches every thread of its groups, yet each thread compared its three global ids with
// the unbounded count 0xFFFFFFFF and could leave: 11 to 19 instructions and two branches, a third to a half of a fill or copy
// kernel. A dispatch that has a count and can end inside its 64-thread group works out the launch mask of the wave; it asked
// for each of the 64 lanes in a loop. The lanes inside form a box, so three thread counts give the mask.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private static bool IsUnbounded(string limit) => limit == FormatUInt(ShaderCompileRequest.UnboundedThreadCount);

        /// <summary>Tests the thread's id against the axes that have a thread count. Without one <c>active</c> keeps the true it
        /// was declared with.</summary>
        private void EmitBoundedLaneTest(StringBuilder source)
        {
            var tests = new List<string>(3);
            void Test(uint component, char axis, uint size)
            {
                var limit = ComputeThreadLimit(component);
                if (!IsUnbounded(limit))
                {
                    tests.Add($"(sharpemu_group_id.{axis} * {size}u + sharpemu_local_id.{axis}) < {limit}");
                }
            }

            Test(0, 'x', _localSizeX);
            Test(1, 'y', _localSizeY);
            Test(2, 'z', _localSizeZ);
            if (tests.Count != 0)
            {
                source.AppendLine($"    active = {string.Join(" && ", tests)};");
            }
        }

        /// <summary>sharpemu_launch_lo and _hi of a group of at most 64 threads: the first launched_x lanes of a row, in the
        /// first launched_y rows of a layer, in the first launched_z layers.</summary>
        private void EmitLaunchBox(StringBuilder source)
        {
            void Count(uint component, char axis, uint size)
            {
                var limit = ComputeThreadLimit(component);
                if (IsUnbounded(limit))
                {
                    source.AppendLine($"    const uint sharpemu_launched_{axis} = {size}u;");
                    return;
                }

                var first = $"sharpemu_group_id.{axis} * {size}u";
                source.AppendLine($"    const uint sharpemu_launched_{axis} = {first} < {limit} ? min({limit} - {first}, {size}u) : 0u;");
            }

            Count(0, 'x', _localSizeX);
            Count(1, 'y', _localSizeY);
            Count(2, 'z', _localSizeZ);
            // The first count lanes; a shift by 64 is not defined.
            static string First(string count) => $"({count} >= 64u ? ~0ul : (1ul << {count}) - 1ul)";

            // Bit 0 of each of count rows, bits lanes apart. A product with a row has no carries: a row is at most bits wide.
            static ulong Starts(uint count, uint bits)
            {
                var starts = 0ul;
                for (var index = 0u; index < count; index++)
                {
                    starts |= 1ul << (int)(index * bits);
                }

                return starts;
            }

            var mask = First("sharpemu_launched_x");
            var layer = _localSizeX * _localSizeY;
            source.AppendLine($"    ulong sharpemu_launch = {mask};");
            if (_localSizeY > 1)
            {
                source.AppendLine($"    sharpemu_launch *= {FormatULong(Starts(_localSizeY, _localSizeX))} & {First($"(sharpemu_launched_y * {_localSizeX}u)")};");
            }

            if (_localSizeZ > 1)
            {
                source.AppendLine($"    sharpemu_launch *= {FormatULong(Starts(_localSizeZ, layer))} & {First($"(sharpemu_launched_z * {layer}u)")};");
            }

            var gates = new List<string>(2);
            if (_localSizeY == 1)
            {
                gates.Add("sharpemu_launched_y != 0u");
            }

            if (_localSizeZ == 1)
            {
                gates.Add("sharpemu_launched_z != 0u");
            }

            if (gates.Count != 0)
            {
                source.AppendLine($"    sharpemu_launch = {string.Join(" && ", gates)} ? sharpemu_launch : 0ul;");
            }

            source.AppendLine("    uint sharpemu_launch_lo = (uint)sharpemu_launch;");
            source.AppendLine("    uint sharpemu_launch_hi = (uint)(sharpemu_launch >> 32);");
        }
    }
}
