// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The shared validation now lets line and point polygon modes reach the pipeline key (upstream 458c18e18). Metal draws
/// line mode with its line fill mode and refuses point mode, which it cannot draw, instead of filling the triangles.
/// </summary>
public sealed class MetalPolygonModeTests
{
    [Fact]
    public void FillAndLineModesMapToMetalFillModesAndPointModeIsRefused()
    {
        Assert.Equal(Mtl.TriangleFillModeFill, MetalRenderHost.FillModeOf(GpuPolygonMode.Fill));
        Assert.Equal(Mtl.TriangleFillModeLines, MetalRenderHost.FillModeOf(GpuPolygonMode.Line));
        // A fatal ends the process; work done ahead of need abandons instead, which shows the refusal here.
        var refusal = Assert.Throws<GpuFatal.AbandonedWorkException>(
            () => GpuFatal.Speculatively(() => MetalRenderHost.FillModeOf(GpuPolygonMode.Point)));
        Assert.Contains("Point", refusal.Message);
    }
}
