// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// The param channels a translated pixel program reads (<see cref="Gen5ParameterReads"/>), taken from its own text: the
/// <c>Gen5PsIn</c> members, which are exactly what Metal links against the vertex outputs, and every read of them. A
/// member named <c>user(locnN)</c>, <c>user(locnN_vV)</c> (a per-vertex copy) or <c>user(locnN_iK)</c> (a host
/// interpolant unpacked channel by channel from param N) reads param N. A read <c>sharpemu_in.m[c]</c> or
/// <c>sharpemu_in.m.xy</c> names its channels; any other use of a member counts as all four, and any use of
/// <c>sharpemu_in</c> as a whole as all four of every member. Over-approximate by construction: a channel can be in the
/// mask without being read, never the other way round.
/// </summary>
public static partial class Gen5MslPixelReads
{
    [GeneratedRegex(@"^\s*[\w<>]+\s+(\w+)\s*\[\[user\((\w+)\)[^\]]*\]\]\s*;\s*$")]
    private static partial Regex UserMemberPattern();

    [GeneratedRegex(@"^locn(\d+)(?:_[vi]\d+)?$")]
    private static partial Regex ParamNamePattern();

    [GeneratedRegex(@"\bsharpemu_in\b(?!\s*\[\[)(?:\.(\w+)(?:\[(\d)\]|\.([xyzwrgba]{1,4})\b(?!\s*\())?)?")]
    private static partial Regex UsePattern();

    // User inputs that carry no guest param (the vertex W of the pull-model barycentrics).
    private static readonly HashSet<string> NonParamNames = ["sharpemu_vertex_w"];

    /// <summary>The read mask of a pixel program's source; null with the reason when a member's user name is not one
    /// this reads (the caller keeps every vertex output then).</summary>
    public static UInt128? Components(string source, out string? refusal)
    {
        refusal = null;
        var lines = source.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        var start = Array.IndexOf(lines, "struct Gen5PsIn");
        if (start < 0)
        {
            refusal = "the source has no Gen5PsIn";
            return null;
        }

        var memberLocations = new Dictionary<string, uint>(StringComparer.Ordinal);
        for (var index = start + 1; index < lines.Length && lines[index] != "};"; index++)
        {
            if (!lines[index].Contains("[[user(", StringComparison.Ordinal))
            {
                continue;
            }

            var member = UserMemberPattern().Match(lines[index]);
            if (!member.Success)
            {
                refusal = $"unreadable input member '{lines[index].Trim()}'";
                return null;
            }

            var name = member.Groups[2].Value;
            if (NonParamNames.Contains(name))
            {
                continue;
            }

            var param = ParamNamePattern().Match(name);
            if (!param.Success || !uint.TryParse(param.Groups[1].Value, out var location) || location >= Gen5ParameterReads.Locations)
            {
                refusal = $"input user({name}) names no param";
                return null;
            }

            memberLocations[member.Groups[1].Value] = location;
        }

        var reads = UInt128.Zero;
        foreach (Match use in UsePattern().Matches(source))
        {
            if (!use.Groups[1].Success)
            {
                // The struct itself is passed or copied: every member may be read.
                foreach (var location in memberLocations.Values)
                {
                    reads = Gen5ParameterReads.With(reads, location, 0xF);
                }

                continue;
            }

            if (!memberLocations.TryGetValue(use.Groups[1].Value, out var memberLocation))
            {
                continue;
            }

            var channels = 0xFu;
            if (use.Groups[2].Success)
            {
                var channel = use.Groups[2].Value[0] - '0';
                channels = channel < 4 ? 1u << channel : 0xFu;
            }
            else if (use.Groups[3].Success)
            {
                channels = 0;
                foreach (var letter in use.Groups[3].Value)
                {
                    channels |= 1u << ("xyzw".IndexOf(letter) is >= 0 and var xyzw ? xyzw : "rgba".IndexOf(letter));
                }
            }

            reads = Gen5ParameterReads.With(reads, memberLocation, channels);
        }

        // A declared member nothing reads still has to be linked: keep its param, with no channel computed beyond one.
        foreach (var location in memberLocations.Values)
        {
            if (!Gen5ParameterReads.Reads(reads, location))
            {
                reads = Gen5ParameterReads.With(reads, location, 0x1);
            }
        }

        return reads;
    }
}
