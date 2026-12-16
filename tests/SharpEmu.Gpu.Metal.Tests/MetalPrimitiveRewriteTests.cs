// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The vertex order rewrites behind the last provoking vertex and point polygon mode (port B4 metal-render-state):
/// Metal's provoking vertex is the first, so a primitive's last vertex is moved to the front, keeping its winding;
/// point mode draws each triangle's vertices as points.
/// </summary>
public sealed class MetalPrimitiveRewriteTests
{
    private static uint[] Run(byte rewrite, GpuPrimitiveTopology topology, uint[]? indices, int count, uint firstVertex = 0,
        uint elementSize = 4)
    {
        var output = new uint[MetalPrimitiveRewrite.MaximumCount(topology, count)];
        ReadOnlySpan<byte> bytes = default;
        if (indices is not null)
        {
            bytes = elementSize == 4
                ? MemoryMarshal.AsBytes(indices.AsSpan())
                : MemoryMarshal.AsBytes(indices.Select(index => (ushort)index).ToArray().AsSpan());
        }

        var written = MetalPrimitiveRewrite.Rewrite(rewrite, topology, bytes, elementSize, firstVertex, count, output);
        return output[..written];
    }

    [Fact]
    public void ATriangleListPutsEachTrianglesLastVertexFirstInWindingOrder()
    {
        Assert.Equal(new uint[] { 2, 0, 1, 5, 3, 4 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.TriangleList, null, 6));
        Assert.Equal(new uint[] { 12, 10, 11 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.TriangleList, null, 3, firstVertex: 10));
        Assert.Equal(new uint[] { 9, 7, 8 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.TriangleList, [7, 8, 9, 1], 4, elementSize: 2));
    }

    [Fact]
    public void ATriangleStripKeepsTheAlternatingWindingAndRestartsAtAllOnes()
    {
        // Strip triangles: (0,1,2), (2,1,3) for the odd one, then a restart and (4,5,6).
        Assert.Equal(new uint[] { 2, 0, 1, 3, 2, 1, 6, 4, 5 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.TriangleStrip,
                [0, 1, 2, 3, 0xFFFF_FFFF, 4, 5, 6], 8));
        Assert.Equal(new uint[] { 2, 0, 1, 6, 4, 5 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.TriangleStrip, [0, 1, 2, 0xFFFF, 4, 5, 6], 7,
                elementSize: 2));
    }

    [Fact]
    public void LinesPutTheirLastVertexFirst()
    {
        Assert.Equal(new uint[] { 1, 0, 3, 2 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.LineList, null, 4));
        Assert.Equal(new uint[] { 1, 0, 2, 1, 3, 2 },
            Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.LineStrip, null, 4));
    }

    [Fact]
    public void PointModeDrawsEachTrianglesVertices()
    {
        Assert.Equal(new uint[] { 0, 1, 2, 3, 4, 5 },
            Run(MetalPrimitiveRewrite.TriangleVertexPoints, GpuPrimitiveTopology.TriangleList, null, 6));
        Assert.Equal(new uint[] { 0, 1, 2, 2, 1, 3 },
            Run(MetalPrimitiveRewrite.TriangleVertexPoints, GpuPrimitiveTopology.TriangleStrip, null, 4));
        Assert.Equal(Mtl.PrimitivePoint,
            MetalPrimitiveRewrite.PrimitiveOf(MetalPrimitiveRewrite.TriangleVertexPoints, GpuPrimitiveTopology.TriangleList));
    }

    [Fact]
    public void OnlyListsAndStripsAreRewritten()
    {
        Assert.True(MetalPrimitiveRewrite.Applies(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.LineStrip));
        Assert.False(MetalPrimitiveRewrite.Applies(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.PointList));
        Assert.False(MetalPrimitiveRewrite.Applies(MetalPrimitiveRewrite.TriangleVertexPoints, GpuPrimitiveTopology.LineList));
        Assert.False(MetalPrimitiveRewrite.Applies(MetalPrimitiveRewrite.None, GpuPrimitiveTopology.TriangleList));
        Assert.Empty(Run(MetalPrimitiveRewrite.LastProvoking, GpuPrimitiveTopology.TriangleList, null, 2));
    }
}
