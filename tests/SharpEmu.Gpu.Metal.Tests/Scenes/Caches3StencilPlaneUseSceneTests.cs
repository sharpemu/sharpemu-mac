// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream's DepthTargetUse (GuestImageCache.AcquireDepthTargetCore, 3b5896ee4): the DB reads a depth surface's stencil
/// plane only with the stencil test enabled and writes it only on a stencil write or clear, so a bind that does neither
/// leaves that memory to the guest, which can keep other data there. Here a colour target lives in the memory a depth
/// surface names as its stencil plane; depth-only draws over the surface alternate with colour draws, and the plane's
/// memory ends up holding the colour the GPU wrote last.
/// </summary>
public sealed class Caches3StencilPlaneUseSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;

    [Fact]
    public void ADepthOnlyBindLeavesAColourTargetInItsStencilPlaneAlone()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        _ = cache.TakeStencilDeviceHandOvers();
        _ = cache.TakeStencilPlanePublishes();
        _ = cache.TakeStencilPlanesLeft();
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var plane = depth.Stencil;
        var colour = new SceneState(Size, Size).ColorTarget(0, plane, Size, Size);

        rig.DrawMesh(depth.Pm4, colour, depth.Full(0.5f, 1, 0, 0));
        depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.5f, 0, 0, 1));
        rig.DrawMesh(depth.Pm4, new SceneState(Size, Size).ColorTarget(0, plane, Size, Size), depth.Full(0.5f, 0, 1, 0));
        depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 0, 1));
        rig.Submit(depth.Pm4);

        var bytes = rig.Read(plane, (int)(Size * Size * 4));
        Assert.Empty(rig.Fatals);
        var green = 0;
        for (var i = 0; i < bytes.Length; i += 4)
        {
            green += bytes[i] == 0 && bytes[i + 1] == 0xFF && bytes[i + 2] == 0 && bytes[i + 3] == 0xFF ? 1 : 0;
        }

        Assert.Equal((int)(Size * Size), green);
        // The depth-only binds took nothing over: no stencil hand-over, no publish of the colour image; the plane was left.
        Assert.Equal(0L, cache.TakeStencilDeviceHandOvers());
        Assert.Equal(0L, cache.TakeStencilPlanePublishes());
        Assert.True(cache.TakeStencilPlanesLeft() > 0);
    }

    // The same with a stencil-testing bind in between: the depth image claims the plane then, and the colour the GPU
    // wrote before it is what the stencil test reads; the colour draw after it still lands in the plane's memory.
    [Fact]
    public void AStencilTestingBindHandsThePlaneBackToTheNextColourDraw()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var plane = depth.Stencil;

        rig.DrawMesh(depth.Pm4, new SceneState(Size, Size).ColorTarget(0, plane, Size, Size), depth.Full(0.5f, 1, 0, 0));
        depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always, stencil: true), depth.Full(0.5f, 0, 0, 1));
        rig.DrawMesh(depth.Pm4, new SceneState(Size, Size).ColorTarget(0, plane, Size, Size), depth.Full(0.5f, 0, 1, 0));
        depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 0, 1));
        rig.Submit(depth.Pm4);

        var bytes = rig.Read(plane, (int)(Size * Size * 4));
        Assert.Empty(rig.Fatals);
        var green = 0;
        for (var i = 0; i < bytes.Length; i += 4)
        {
            green += bytes[i] == 0 && bytes[i + 1] == 0xFF && bytes[i + 2] == 0 && bytes[i + 3] == 0xFF ? 1 : 0;
        }

        Assert.Equal((int)(Size * Size), green);
    }

    // Guest data the CPU keeps in the plane's memory: depth-only draws before and after a CPU store leave the newest
    // bytes there (the depth image never writes a stencil it did not use over them).
    [Fact]
    public void DepthOnlyDrawsLeaveTheBytesTheCpuStoresInTheStencilPlane()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var plane = depth.Stencil;
        var first = new byte[0x10000];
        Array.Fill(first, (byte)0x5A);
        rig.Memory.Write(plane, first);
        depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.5f, 0, 0, 1));
        rig.Submit(depth.Pm4);

        var second = new byte[0x10000];
        Array.Fill(second, (byte)0xA5);
        rig.Memory.Write(plane, second);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 0, 1));
        rig.Submit(pm4);

        var bytes = rig.Read(plane, 0x10000);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0x10000, bytes.Count(value => value == 0xA5));
    }
}
