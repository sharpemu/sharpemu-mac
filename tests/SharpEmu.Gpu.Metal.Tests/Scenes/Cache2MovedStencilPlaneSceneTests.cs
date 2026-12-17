// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A depth surface bound again with its stencil plane somewhere else (upstream 8b5ac76eb, The Last of Us Part I,
/// GuestImageCache.DetachMovedStencilPlane): the stencil the GPU wrote to the former plane stays in that plane's memory,
/// and the new plane's bytes are neither overwritten with it nor ignored.
/// </summary>
public sealed class Cache2MovedStencilPlaneSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const byte Written = 0x11;
    private const byte Other = 0x22;

    [Fact]
    public void TheFormerPlaneKeepsTheGpuStencilWhenTheDepthIsBoundWithAnotherPlane()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var planeB = rig.Memory.Allocate(0x100000, 0x10000);
        var other = new byte[0x100000];
        Array.Fill(other, Other);
        rig.Memory.Write(planeB, other);

        // The GPU writes the stencil to plane A.
        var first = depth.State().DepthControl(true, true, CompareFunc.Always, stencil: true);
        DepthSceneTests.SetStencil(first, new StencilFace(0, 4, 0, OpValue: Written));
        depth.Draw(first, depth.Full(0.5f, 1, 0, 0));
        rig.Submit(depth.Pm4);

        // The same depth surface is bound again with plane B, and only its depth is written.
        var second = depth.State();
        second.Context[Cx.DbStencilReadBase] = (uint)(planeB >> 8);
        second.Context[Cx.DbStencilWriteBase] = (uint)(planeB >> 8);
        second.Context[Cx.DbStencilReadBaseHi] = (uint)(planeB >> 40);
        second.Context[Cx.DbStencilWriteBaseHi] = (uint)(planeB >> 40);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, second.DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 1, 0));
        rig.Submit(pm4);

        var planeA = rig.Read(depth.Stencil, (int)(Size * Size * 4));
        var planeBBytes = rig.Read(planeB, (int)(Size * Size * 4));
        Assert.Empty(rig.Fatals);
        Assert.Equal((int)(Size * Size), planeA.Count(value => value == Written));
        Assert.DoesNotContain(planeBBytes, value => value == Written);
    }
}
