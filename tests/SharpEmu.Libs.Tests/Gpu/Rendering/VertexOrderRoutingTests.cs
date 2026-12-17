// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// RenderExecutor.VertexOrderRewriteChangesDraw: which draws a host that rewrites vertex order on the CPU (Metal) needs
// to see with their counts and indices read in stream order. Reading them costs a CPU copy, and when a dispatch of the
// same submission wrote them a queue drain, so only draws whose image the rewrite can change take that path.
public sealed class VertexOrderRoutingTests
{
    private static RasterModeRegisters Last => new() { ProvokingVertexLast = true };

    private static bool Routes(in RasterModeRegisters mode, bool? pixelReadsVertexOrder,
        GuestPrimitiveType primitive = GuestPrimitiveType.TriangleList, GpuPrimitiveTopology topology = GpuPrimitiveTopology.TriangleList,
        bool mesh = false, bool tessellated = false) =>
        RenderExecutor.VertexOrderRewriteChangesDraw(in mode, primitive, topology, mesh, tessellated, pixelReadsVertexOrder);

    [Fact]
    public void ALastProvokingDrawWithAFlatInputIsRouted() => Assert.True(Routes(Last, pixelReadsVertexOrder: true));

    // No pixel program (depth-only, shadow) or one that only interpolates smoothly: the rotation changes nothing drawn.
    [Fact]
    public void ALastProvokingDrawWithoutAFlatInputIsNotRouted() => Assert.False(Routes(Last, pixelReadsVertexOrder: false));

    // The pixel program of the draw is resolved after the routing is decided; one no earlier draw resolved is routed.
    [Fact]
    public void ALastProvokingDrawWhosePixelProgramIsNotKnownYetIsRouted() => Assert.True(Routes(Last, pixelReadsVertexOrder: null));

    [Fact]
    public void AFirstProvokingFillDrawIsNotRouted() =>
        Assert.False(Routes(new RasterModeRegisters(), pixelReadsVertexOrder: true));

    [Theory]
    [InlineData(GuestPrimitiveType.TriangleList, GpuPrimitiveTopology.TriangleList)]
    [InlineData(GuestPrimitiveType.TriangleStrip, GpuPrimitiveTopology.TriangleStrip)]
    public void PointPolygonModeIsRoutedWhateverThePixelProgram(GuestPrimitiveType primitive, GpuPrimitiveTopology topology)
    {
        var mode = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = 0, BackPolygonType = 0 };
        Assert.True(Routes(mode, pixelReadsVertexOrder: false, primitive, topology));
    }

    // Wireframe and filled polygon modes are drawn by the rasterizer (MetalRenderHost.FillModeOf); only points are rewritten.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void LineAndFillPolygonModesAreNotRouted(byte type)
    {
        var mode = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = type, BackPolygonType = type };
        Assert.False(Routes(mode, pixelReadsVertexOrder: true));
    }

    [Fact]
    public void WireframeWithALastProvokingFlatInputIsRoutedForTheProvokingVertex()
    {
        var mode = new RasterModeRegisters { ProvokingVertexLast = true, PolygonMode = 1, FrontPolygonType = 1, BackPolygonType = 1 };
        Assert.True(Routes(mode, pixelReadsVertexOrder: true));
        Assert.False(Routes(mode, pixelReadsVertexOrder: false));
    }

    // Both faces culled resolves to fill (ShaderPipelineCache.ResolvePolygonMode): nothing is drawn as points.
    [Fact]
    public void PointPolygonModeWithBothFacesCulledIsNotRouted()
    {
        var mode = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = 0, BackPolygonType = 0, CullFront = true, CullBack = true };
        Assert.False(Routes(mode, pixelReadsVertexOrder: false));
    }

    [Theory]
    [InlineData(GuestPrimitiveType.PointList, GpuPrimitiveTopology.PointList)]
    [InlineData(GuestPrimitiveType.RectangleList, GpuPrimitiveTopology.PatchList)]
    [InlineData(GuestPrimitiveType.RectangleListLegacy, GpuPrimitiveTopology.PatchList)]
    [InlineData(GuestPrimitiveType.None, GpuPrimitiveTopology.PointList)]
    public void PrimitivesTheHostDoesNotRewriteAreNotRouted(GuestPrimitiveType primitive, GpuPrimitiveTopology topology)
    {
        Assert.False(Routes(Last, pixelReadsVertexOrder: true, primitive, topology));
        var points = new RasterModeRegisters { ProvokingVertexLast = true, PolygonMode = 1 };
        Assert.False(Routes(points, pixelReadsVertexOrder: true, primitive, topology));
    }

    // Tessellated draws return before any rewrite (RenderExecutor DrawTessellated / DrawTessellation*), mesh pipelines are
    // ordered by the shared recorder (MeshIndexAssembly): neither is rewritten, so neither is read on the CPU for it.
    [Fact]
    public void TessellatedAndMeshDrawsAreNotRouted()
    {
        var points = new RasterModeRegisters { ProvokingVertexLast = true, PolygonMode = 1 };
        Assert.False(Routes(Last, pixelReadsVertexOrder: true, tessellated: true));
        Assert.False(Routes(points, pixelReadsVertexOrder: true, tessellated: true));
        Assert.False(Routes(Last, pixelReadsVertexOrder: true, mesh: true));
        Assert.False(Routes(points, pixelReadsVertexOrder: null, mesh: true));
    }
}
