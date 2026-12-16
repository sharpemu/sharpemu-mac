// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Libs.Gpu.Abstractions;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Raster states Metal has no switch for, drawn by rewriting the draw's vertex order into a list of 32-bit indices:
/// <list type="bullet">
/// <item><see cref="LastProvoking"/>: PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST (upstream 3b5896ee4, VK_EXT_provoking_vertex).
/// Metal's provoking vertex, the one flat inputs take, is always the first of a primitive. Each triangle is rotated so its
/// last vertex comes first, (a, b, c) to (c, a, b), which keeps its winding; a strip's triangles are listed in their
/// winding order first (odd ones (i+1, i, i+2)), so the provoking vertex is i+2 for every triangle, as Vulkan's last
/// mode has it. A line runs from its last vertex.</item>
/// <item><see cref="TriangleVertexPoints"/>: PA_SU_SC_MODE_CNTL POLY_MODE with point polygon types (upstream 458c18e18,
/// VK_POLYGON_MODE_POINT). Metal fills or outlines triangles only; each triangle's three vertices are drawn as points,
/// so a vertex two triangles share is drawn twice, as the guest's rasteriser does.</item>
/// </list>
/// Strips restart at the all-ones index, as Metal's strips do.
/// </summary>
internal static class MetalPrimitiveRewrite
{
    public const byte None = 0;
    public const byte LastProvoking = 1;
    public const byte TriangleVertexPoints = 2;

    /// <summary>The Metal primitive the rewritten list draws as.</summary>
    public static nuint PrimitiveOf(byte rewrite, GpuPrimitiveTopology topology) =>
        rewrite == TriangleVertexPoints ? Mtl.PrimitivePoint
        : topology is GpuPrimitiveTopology.LineList or GpuPrimitiveTopology.LineStrip ? Mtl.PrimitiveLine
        : Mtl.PrimitiveTriangle;

    /// <summary>Whether the rewrite changes anything a draw of this topology produces.</summary>
    public static bool Applies(byte rewrite, GpuPrimitiveTopology topology) => rewrite switch
    {
        LastProvoking => topology is GpuPrimitiveTopology.TriangleList or GpuPrimitiveTopology.TriangleStrip or
            GpuPrimitiveTopology.LineList or GpuPrimitiveTopology.LineStrip,
        TriangleVertexPoints => topology is GpuPrimitiveTopology.TriangleList or GpuPrimitiveTopology.TriangleStrip,
        _ => false,
    };

    /// <summary>The most indices <see cref="Rewrite"/> writes for <paramref name="count"/> source vertices.</summary>
    public static int MaximumCount(GpuPrimitiveTopology topology, int count) => topology switch
    {
        GpuPrimitiveTopology.TriangleStrip => Math.Max(0, count - 2) * 3,
        GpuPrimitiveTopology.LineStrip => Math.Max(0, count - 1) * 2,
        GpuPrimitiveTopology.LineList => count / 2 * 2,
        _ => count / 3 * 3,
    };

    /// <summary>
    /// Writes the rewritten indices of a draw: the source's indices (<paramref name="indices"/>, of
    /// <paramref name="elementSize"/> bytes) or, when it is empty, the vertices <paramref name="firstVertex"/> onward
    /// (<paramref name="count"/> of them). Returns the number written.
    /// </summary>
    public static int Rewrite(byte rewrite, GpuPrimitiveTopology topology, ReadOnlySpan<byte> indices, uint elementSize,
        uint firstVertex, int count, Span<uint> output)
    {
        if (output.Length < MaximumCount(topology, count))
        {
            throw new ArgumentException("The index output is too small.", nameof(output));
        }

        var indexed = !indices.IsEmpty;
        var restart = elementSize == 2 ? ushort.MaxValue : uint.MaxValue;
        var strip = topology is GpuPrimitiveTopology.TriangleStrip or GpuPrimitiveTopology.LineStrip;
        var lines = topology is GpuPrimitiveTopology.LineList or GpuPrimitiveTopology.LineStrip;
        var points = rewrite == TriangleVertexPoints;
        var written = 0;
        uint first = 0, second = 0;
        var segment = 0;
        for (var position = 0; position < count; position++)
        {
            uint vertex;
            if (indexed)
            {
                vertex = elementSize == 2
                    ? BinaryPrimitives.ReadUInt16LittleEndian(indices[(position * 2)..])
                    : BinaryPrimitives.ReadUInt32LittleEndian(indices[(position * 4)..]);
                if (strip && vertex == restart)
                {
                    segment = 0;
                    continue;
                }
            }
            else
            {
                vertex = unchecked(firstVertex + (uint)position);
            }

            if (lines)
            {
                if (segment == 0)
                {
                    first = vertex;
                    segment = 1;
                    continue;
                }

                // A line from its last vertex: the provoking one comes first.
                output[written++] = vertex;
                output[written++] = first;
                if (strip) first = vertex;
                else segment = 0;
                continue;
            }

            if (segment == 0) first = vertex;
            else if (segment == 1) second = vertex;
            else
            {
                // The triangle in its winding order: (first, second, vertex), an odd strip triangle (second, first, vertex).
                var odd = strip && (segment & 1) == 1;
                var a = odd ? second : first;
                var b = odd ? first : second;
                if (points)
                {
                    output[written++] = a;
                    output[written++] = b;
                    output[written++] = vertex;
                }
                else
                {
                    output[written++] = vertex;
                    output[written++] = a;
                    output[written++] = b;
                }

                if (strip)
                {
                    first = second;
                    second = vertex;
                }
            }

            segment++;
            if (!strip && segment == 3) segment = 0;
        }

        return written;
    }
}
