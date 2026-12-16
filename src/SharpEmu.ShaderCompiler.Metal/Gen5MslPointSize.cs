// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using System.Text.RegularExpressions;

namespace SharpEmu.ShaderCompiler.Metal;

// The point form of a translated vertex program, for pipelines that rasterize points (a guest point list, or triangles
// drawn as their vertices under PA_SU_SC_MODE_CNTL's point polygon mode).
//
// A Metal point is as wide as the vertex function's [[point_size]] output says, and a vertex function without one draws
// nothing on Apple GPUs (device probe, port-metal-render.md). The guest rasterizer sizes a point from the vertex
// program's export when it has one (USE_VTX_POINT_SIZE), clamped to PA_SU_POINT_MINMAX, and from PA_SU_POINT_SIZE when it
// has none. Both registers are draw state, so the sizes come from a small per-draw block rather than from the pipeline.
//
// Like the rectangle-list form, this is built from the translator's output, and a library is only made for it when a
// point pipeline uses the program: every other pipeline keeps the program's own MSL and its caches.
public static partial class Gen5MslPointSize
{
    /// <summary>The vertex entry point of the source <see cref="BuildSource"/> returns.</summary>
    public const string EntryPoint = "gen5_vs_point";

    /// <summary>Vertex-stage slot of the per-draw point block: a float4 of (register size, minimum, maximum, 0) in pixels.
    /// Shares the rectangle-list draw block's slot; the two forms never meet in one pipeline.</summary>
    public const int PointStateBufferIndex = 30;

    /// <summary>Byte size of the per-draw point block.</summary>
    public const uint PointStateByteSize = 16;

    private const string GuestFunction = "gen5_vs_point_guest";
    private const string OutputStruct = "struct Gen5VsOut";

    [GeneratedRegex(@"\s*\[\[[^\]]*\]\]")]
    private static partial Regex AttributePattern();

    [GeneratedRegex(@"(\w+)\s*$")]
    private static partial Regex TrailingNamePattern();

    /// <summary>Whether the translated vertex program writes its own point size (USE_VTX_POINT_SIZE export).</summary>
    public static bool ExportsPointSize(Gen5MslShader shader)
    {
        var lines = Lines(shader);
        var start = Array.IndexOf(lines, OutputStruct);
        if (start < 0 || start + 1 >= lines.Length || lines[start + 1] != "{")
        {
            throw new InvalidOperationException("The vertex program has no Gen5VsOut struct.");
        }

        for (var index = start + 2; index < lines.Length && lines[index] != "};"; index++)
        {
            if (lines[index].Contains("[[point_size]]", StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>The point form of a translated vertex program's source.</summary>
    public static string BuildSource(Gen5MslShader shader)
    {
        if (shader.Stage != Gen5MslStage.Vertex)
        {
            throw new ArgumentException($"A point pipeline draws through a vertex program, not a {shader.Stage} one.", nameof(shader));
        }

        var exported = ExportsPointSize(shader);
        var lines = Lines(shader);
        var header = $"vertex Gen5VsOut {shader.EntryPoint}(";
        var start = Array.IndexOf(lines, header);
        if (start < 0)
        {
            throw new InvalidOperationException($"The vertex program has no '{header}' entry to wrap.");
        }

        var open = start + 1;
        while (open < lines.Length && lines[open] != "{")
        {
            open++;
        }

        if (open == lines.Length)
        {
            throw new InvalidOperationException("The vertex entry's parameter list never closes.");
        }

        var structStart = Array.IndexOf(lines, OutputStruct);
        var helperParameters = new List<string>();
        var entryParameters = new List<string>();
        var arguments = new List<string>();
        for (var index = start + 1; index < open; index++)
        {
            var parameter = lines[index].Trim().TrimEnd(',', ')').Trim();
            if (parameter.Length == 0)
            {
                continue;
            }

            var plain = AttributePattern().Replace(parameter, string.Empty).Trim();
            helperParameters.Add(plain);
            entryParameters.Add(parameter);
            arguments.Add(TrailingNamePattern().Match(plain).Groups[1].Value);
        }

        var source = new StringBuilder(shader.Source.Length + 1024);
        for (var index = 0; index < lines.Length; index++)
        {
            if (index == start)
            {
                source.Append("static inline Gen5VsOut ").Append(GuestFunction).Append("(\n");
                source.Append(string.Join(",\n", helperParameters.Select(parameter => "    " + parameter))).Append(")\n");
                index = open - 1;
                continue;
            }

            source.Append(lines[index]).Append('\n');
            if (!exported && index == structStart + 1)
            {
                // The struct's first field: the point size the wrapper below writes.
                source.Append("    float sharpemu_point_size [[point_size]];\n");
            }
        }

        source.Append('\n');
        source.Append("vertex Gen5VsOut ").Append(EntryPoint).Append("(\n");
        foreach (var parameter in entryParameters)
        {
            source.Append("    ").Append(parameter).Append(",\n");
        }

        source.Append($"    constant float4& sharpemu_point_state [[buffer({PointStateBufferIndex})]])\n");
        source.Append("{\n");
        source.Append("    Gen5VsOut sharpemu_point_out = ").Append(GuestFunction).Append('(').Append(string.Join(", ", arguments)).Append(");\n");
        source.Append(exported
            // USE_VTX_POINT_SIZE: the program's size, inside PA_SU_POINT_MINMAX.
            ? "    sharpemu_point_out.sharpemu_point_size = clamp(sharpemu_point_out.sharpemu_point_size, sharpemu_point_state.y, sharpemu_point_state.z);\n"
            // PA_SU_POINT_SIZE.
            : "    sharpemu_point_out.sharpemu_point_size = sharpemu_point_state.x;\n");
        source.Append("    return sharpemu_point_out;\n");
        source.Append("}\n");
        return source.ToString();
    }

    private static string[] Lines(Gen5MslShader shader) =>
        shader.Source.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
}
