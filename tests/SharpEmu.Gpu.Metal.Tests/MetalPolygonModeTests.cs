// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The shared validation lets line and point polygon modes reach the pipeline key (upstream 458c18e18). Metal draws line
/// mode with its line fill mode; point mode keeps the fill mode, because its draws are rewritten into the triangles'
/// vertices drawn as points through the point form of the vertex program (PointSceneTests draws them).
/// </summary>
public sealed class MetalPolygonModeTests
{
    [Fact]
    public void FillAndLineModesMapToMetalFillModesAndPointModeIsDrawnAsPoints()
    {
        Assert.Equal(Mtl.TriangleFillModeFill, MetalRenderHost.FillModeOf(GpuPolygonMode.Fill));
        Assert.Equal(Mtl.TriangleFillModeLines, MetalRenderHost.FillModeOf(GpuPolygonMode.Line));
        Assert.Equal(Mtl.TriangleFillModeFill, MetalRenderHost.FillModeOf(GpuPolygonMode.Point));
    }

    [Theory]
    [InlineData(GpuPrimitiveTopology.PointList, GpuPolygonMode.Fill, true)]
    [InlineData(GpuPrimitiveTopology.TriangleList, GpuPolygonMode.Point, true)]
    [InlineData(GpuPrimitiveTopology.TriangleStrip, GpuPolygonMode.Point, true)]
    [InlineData(GpuPrimitiveTopology.TriangleList, GpuPolygonMode.Fill, false)]
    [InlineData(GpuPrimitiveTopology.TriangleList, GpuPolygonMode.Line, false)]
    [InlineData(GpuPrimitiveTopology.LineList, GpuPolygonMode.Fill, false)]
    // A fan in point mode is not rewritten (counted, filled), so its pipeline is not a point one.
    [InlineData(GpuPrimitiveTopology.TriangleFan, GpuPolygonMode.Point, false)]
    public void OnlyPointListsAndRewrittenPointModeTrianglesArePointPipelines(
        GpuPrimitiveTopology topology, GpuPolygonMode mode, bool points)
    {
        var parameters = new SharpEmu.Libs.Gpu.Pipelines.PipelineStaticParameters { Topology = topology, PolygonMode = mode };
        Assert.Equal(points, MetalRenderHost.DrawsPoints(parameters));
    }
}
