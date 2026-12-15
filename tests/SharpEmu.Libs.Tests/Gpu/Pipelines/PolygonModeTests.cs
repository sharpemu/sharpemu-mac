// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Abstractions;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// The guest's PA_SU_SC_MODE_CNTL polygon types reach the pipeline as the one neutral polygon mode.
public sealed class PolygonModeTests
{
    [Fact]
    public void Decode_ReadsThePolygonModeAndBothTypes()
    {
        var mode = RasterModeRegisters.Decode((1u << 3) | (1u << 5) | (1u << 8));

        Assert.Equal(1, mode.PolygonMode);
        Assert.Equal(1, mode.FrontPolygonType);
        Assert.Equal(1, mode.BackPolygonType);
    }

    [Fact]
    public void Resolve_DualModeOffFillsWhateverTheTypesSay()
    {
        var mode = new RasterModeRegisters { PolygonMode = 0, FrontPolygonType = 1, BackPolygonType = 1 };

        Assert.Equal(GpuPolygonMode.Fill, ShaderPipelineCache.ResolvePolygonMode(in mode, GpuPrimitiveTopology.TriangleList, false));
    }

    [Theory]
    [InlineData(0, GpuPolygonMode.Point)]
    [InlineData(1, GpuPolygonMode.Line)]
    [InlineData(2, GpuPolygonMode.Fill)]
    public void Resolve_DualModeMapsTheType(byte type, GpuPolygonMode expected)
    {
        var mode = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = type, BackPolygonType = type };

        Assert.Equal(expected, ShaderPipelineCache.ResolvePolygonMode(in mode, GpuPrimitiveTopology.TriangleList, false));
    }

    [Fact]
    public void Resolve_FollowsTheFaceThatIsNotCulled()
    {
        var backCulled = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = 1, BackPolygonType = 2, CullBack = true };
        var frontCulled = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = 2, BackPolygonType = 1, CullFront = true };
        var bothCulled = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = 1, BackPolygonType = 1, CullFront = true, CullBack = true };

        Assert.Equal(GpuPolygonMode.Line, ShaderPipelineCache.ResolvePolygonMode(in backCulled, GpuPrimitiveTopology.TriangleList, false));
        Assert.Equal(GpuPolygonMode.Line, ShaderPipelineCache.ResolvePolygonMode(in frontCulled, GpuPrimitiveTopology.TriangleList, false));
        Assert.Equal(GpuPolygonMode.Fill, ShaderPipelineCache.ResolvePolygonMode(in bothCulled, GpuPrimitiveTopology.TriangleList, false));
    }

    [Theory]
    [InlineData(GpuPrimitiveTopology.PatchList, true)]
    [InlineData(GpuPrimitiveTopology.PointList, false)]
    [InlineData(GpuPrimitiveTopology.LineList, false)]
    [InlineData(GpuPrimitiveTopology.LineStrip, false)]
    public void Resolve_RectangleListsAndNonTriangleTopologiesStayFilled(GpuPrimitiveTopology topology, bool rectangleList)
    {
        var mode = new RasterModeRegisters { PolygonMode = 1, FrontPolygonType = 1, BackPolygonType = 1 };

        Assert.Equal(GpuPolygonMode.Fill, ShaderPipelineCache.ResolvePolygonMode(in mode, topology, rectangleList));
    }

    [Fact]
    public void StaticParameters_DefaultToFillAndKeepTheModeInTheirBytes()
    {
        var parameters = new PipelineStaticParameters();
        Assert.Equal(GpuPolygonMode.Fill, parameters.PolygonMode);

        parameters.PolygonMode = GpuPolygonMode.Line;
        var copy = PipelineStaticParameters.FromBytes(parameters.Bytes);
        Assert.Equal(GpuPolygonMode.Line, copy.PolygonMode);
        Assert.NotEqual(new PipelineStaticParameters(), copy);

        parameters.Reset();
        Assert.Equal(GpuPolygonMode.Fill, parameters.PolygonMode);
    }
}
