// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// Whether a translated pixel program reads anything that follows the order of its primitive's vertices: a flat input
/// (<c>[[..., flat]]</c>, the provoking vertex's value), a per-vertex input (<c>metal::vertex_value</c>, or the per-primitive
/// copies <c>attrN_vK</c> of a mesh pipeline) or the barycentrics (<c>[[barycentric_coord]]</c>, which weigh the vertices in
/// their order; the sides of the edges that Gen5MslTranslator.SampleZero reads from them have no order). Without any, the
/// program's result is the same in every vertex order, so rotating a primitive's vertices for the last provoking vertex
/// (the host's MetalPrimitiveRewrite) changes nothing it draws.
/// The shared layer's guest-program test (Gen5PixelInputMapping.ReadsVertexOrder) is a superset of this one for the same
/// program: a draw whose resolved pixel program the executor finds without such an input (RenderExecutor's
/// ResolvedDrawRoutesForVertexOrderRewrite) never has a pixel program this reports.
/// </summary>
public static class Gen5MslPixelVertexOrder
{
    public static bool ReadsVertexOrder(Gen5MslShader pixel)
    {
        if (pixel.Stage != Gen5MslStage.Pixel)
        {
            throw new ArgumentException($"Vertex-order inputs are a pixel program's, not a {pixel.Stage} one's.", nameof(pixel));
        }

        var lines = pixel.Source.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        var start = Array.IndexOf(lines, "struct Gen5PsIn");
        if (start < 0)
        {
            return false;
        }

        for (var index = start + 1; index < lines.Length && lines[index] != "};"; index++)
        {
            var line = lines[index];
            if (line.Replace(" ", string.Empty, StringComparison.Ordinal).Contains(",flat]]", StringComparison.Ordinal) ||
                line.Contains("vertex_value<", StringComparison.Ordinal) ||
                (line.Contains("barycentric_coord", StringComparison.Ordinal) &&
                    !line.Contains(Gen5MslTranslator.SampleZeroEdgeInput, StringComparison.Ordinal)) ||
                IsPerPrimitiveVertexInput(line))
            {
                return true;
            }
        }

        return false;
    }

    // A per-vertex slot of a mesh pipeline's primitive: "attrN_vK [[user(...)]]" (Gen5MslTranslator.Interpolation).
    private static bool IsPerPrimitiveVertexInput(string line)
    {
        var marker = line.IndexOf(" [[user(", StringComparison.Ordinal);
        if (marker < 3)
        {
            return false;
        }

        return line[marker - 3] == '_' && line[marker - 2] == 'v' && line[marker - 1] is '0' or '1' or '2';
    }
}
