// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The guest's depth clamp (PA_SC_VPORT_ZMIN/ZMAX, DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP; upstream b72ec2421, The
/// Binding of Isaac: Repentance #1226) on Metal, end to end through the PM4 stream.
/// </summary>
public sealed class DepthRangeSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Green = 0xFF00FF00;

    // Isaac clears its float depth buffer to -1 and draws its sprites above it with GREATER. Metal stores the clear
    // clamped to 0, which every sprite in (0, 1] still passes.
    [Theory]
    [InlineData(0.25f)]
    [InlineData(1f)]
    public void AFloatDepthClearedToMinusOneLetsGreaterDrawsThrough(float spriteZ)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3);
        var clear = d.State().DepthControl(true, true, CompareFunc.Always);
        clear.Context[Cx.DbRenderControl] = 1;
        clear.Context[Cx.DbDepthClear] = SceneState.F(-1f);
        clear.Context[Cx.CbTargetMask] = 0;
        d.Draw(clear, d.Full(0.9f, 0, 0, 0));
        d.Draw(d.State().DepthControl(true, true, CompareFunc.Greater), d.Rect(spriteZ, 0, 1, 0, 0, 0, 32, 64));
        var depth = d.QueueDepthReadback();
        var colour = d.QueueColorReadback();
        rig.Submit(d.Pm4);
        var depths = depth();
        var colours = colour();
        Assert.Equal(Green, colours[(32 * Size) + 8]);
        Assert.Equal(spriteZ, depths[(32 * Size) + 8]);
        Assert.NotEqual(Green, colours[(32 * Size) + 56]);
        Assert.True(depths[(32 * Size) + 56] <= 0f, $"cleared depth {depths[(32 * Size) + 56]}");
    }

    // ZMIN/ZMAX inside [0, 1] narrower than the viewport's depth: the DB clamps the fragment's depth to them.
    [Theory]
    [InlineData(3u)]
    [InlineData(1u)]
    public void DepthOutsideTheViewportBoundsIsClampedToThem(uint zFormat)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat);
        var state = d.State().DepthControl(true, true, CompareFunc.Always);
        state.Context[Cx.PaScVportZMin0] = SceneState.F(0.25f);
        state.Context[Cx.PaScVportZMax0] = SceneState.F(0.75f);
        d.Draw(state, d.Rect(0.1f, 1, 1, 1, 0, 0, 16, 64));
        d.Draw(state, d.Rect(0.5f, 1, 1, 1, 16, 0, 32, 64));
        d.Draw(state, d.Rect(0.9f, 1, 1, 1, 32, 0, 48, 64));
        var depth = d.QueueDepthReadback();
        rig.Submit(d.Pm4);
        var depths = depth();
        var tolerance = zFormat == 1 ? 1f / 65535f : 0f;
        Assert.Equal(0.25f, depths[(32 * Size) + 8], tolerance);
        Assert.Equal(0.5f, depths[(32 * Size) + 24], tolerance);
        Assert.Equal(0.75f, depths[(32 * Size) + 40], tolerance);
    }

    // DISABLE_VIEWPORT_CLAMP on a unorm target: the DB saturates depth into the format's [0, 1], so Metal's clamp to
    // [0, 1] is exact even with ZMIN/ZMAX narrower and a viewport reaching outside [0, 1].
    [Fact]
    public void AUnormTargetWithTheViewportClampOffSaturatesDepth()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 1);
        // Clip z [0, 1] maps to depth [-0.5, 1.5].
        var state = d.State().DepthControl(true, true, CompareFunc.Always).Viewport(0, 0, Size, Size, -0.5f, 1.5f);
        state.Context[Cx.PaScVportZMin0] = SceneState.F(0.4f);
        state.Context[Cx.PaScVportZMax0] = SceneState.F(0.6f);
        state.Context[Cx.DbRenderOverride] = 1u << 16;
        d.Draw(state, d.Rect(0.1f, 1, 1, 1, 0, 0, 16, 64));
        d.Draw(state, d.Rect(0.5f, 1, 1, 1, 16, 0, 32, 64));
        d.Draw(state, d.Rect(0.75f, 1, 1, 1, 32, 0, 48, 64));
        d.Draw(state, d.Rect(0.9f, 1, 1, 1, 48, 0, 64, 64));
        var depth = d.QueueDepthReadback();
        rig.Submit(d.Pm4);
        var depths = depth();
        const float lsb = 1f / 65535f;
        Assert.Equal(0f, depths[(32 * Size) + 8], lsb);
        Assert.Equal(0.5f, depths[(32 * Size) + 24], lsb);
        Assert.Equal(1f, depths[(32 * Size) + 40], lsb);
        Assert.Equal(1f, depths[(32 * Size) + 56], lsb);
    }

    [Theory]
    [InlineData(0f, 1f, GpuFormat.D32Sfloat, false)]
    [InlineData(0.25f, 0.75f, GpuFormat.D32Sfloat, false)]
    [InlineData(-1f, 1f, GpuFormat.D32Sfloat, true)]
    [InlineData(0f, 2f, GpuFormat.D32SfloatS8Uint, true)]
    [InlineData(-float.MaxValue, float.MaxValue, GpuFormat.D32Sfloat, true)]
    [InlineData(-float.MaxValue, float.MaxValue, GpuFormat.D16Unorm, false)]
    [InlineData(-1f, 2f, GpuFormat.Undefined, false)]
    public void OnlyAFloatTargetWithAClampOutsideTheUnitRangeIsReported(float min, float max, GpuFormat format, bool reported)
    {
        var state = default(DynamicDrawState) with { DepthClampMin = min, DepthClampMax = max };
        Assert.Equal(reported, MetalRenderHost.DepthClampIsUnhonoured(in state, format));
    }
}
