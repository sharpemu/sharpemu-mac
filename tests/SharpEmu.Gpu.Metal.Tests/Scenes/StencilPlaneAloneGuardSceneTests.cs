// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Two guards of the stencil plane moved alone that no other test pins. A stencil plane reloaded alone moves the
// image's content version (views, stencil copies and alias syncs keyed on it see the new stencil) and keeps its
// depth-plane version (device publications of the depth hold); a stencil plane published alone is fenced.
public sealed class StencilPlaneAloneGuardSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    [Fact]
    public void AStencilPlaneReloadedAloneMovesTheContentVersionButNotTheDepthPlaneVersion()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        cache.StencilPlaneAlone = true;
        var d = new DepthRig(rig, 64, 64, zFormat: 3, stencil: true);
        var pass = new ScenePm4();
        var state = d.State().DepthControl(true, true, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: 0x3C));
        rig.DrawMesh(pass, state, d.Full(0.25f, 0, 0, 0));
        var compute = new SceneState(1, 1);
        compute.Context.Clear();
        compute.Uconfig.Clear();
        compute.ComputeShader(rig.Program(ComputeScenePrograms.AtomicAdd), 64, 1, 1,
            Descriptors.Buffer(d.Stencil, 4, 64 * 64 / 4, 20), true, false, false, 0, 0);
        compute.Emit(pass).DispatchDirect(1, 1, 1);
        pass.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pass);
        var image = Assert.Single(cache.ImagesOverForTest(d.Depth, 64 * 64 * 4), image => image.Description.HasStencil);
        var (content, depthPlane, reloads) = (image.ContentVersion, image.DepthPlaneVersion, cache.StencilAloneReloadsForTest);

        // A sampled depth bind: claims the stale plane, writes nothing.
        var sampled = d.QueueDepthReadback();
        rig.Submit(d.Pm4);
        Assert.All(sampled(), value => Assert.Equal(0.25f, value));
        Assert.Empty(rig.Fatals);
        Assert.Equal(reloads + 1, cache.StencilAloneReloadsForTest);
        Assert.NotEqual(content, image.ContentVersion);
        Assert.Equal(depthPlane, image.DepthPlaneVersion);
    }

    // The stencil published alone ahead of the write is fenced like a whole writeback (WriteBackToGuest): until its
    // submission completes a guest store into the plane waits, or the retile would land over the store.
    [Fact]
    public void AStencilPlanePublishedAloneIsFencedUntilItsSubmissionCompletes()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        cache.StencilPlaneAlone = true;
        var d = new DepthRig(rig, 64, 64, zFormat: 3, stencil: true);
        var pass = new ScenePm4();
        var state = d.State().DepthControl(true, true, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: 0x3C));
        rig.DrawMesh(pass, state, d.Full(0.25f, 0, 0, 0));
        rig.Submit(pass);
        _ = cache.TakeWritebackFenceCounters();
        var publishes = cache.StencilAlonePublishesForTest;

        var write = new ScenePm4();
        var compute = new SceneState(1, 1);
        compute.Context.Clear();
        compute.Uconfig.Clear();
        compute.ComputeShader(rig.Program(ComputeScenePrograms.AtomicAdd), 64, 1, 1,
            Descriptors.Buffer(d.Stencil, 4, 64 * 64 / 4, 20), true, false, false, 0, 0);
        compute.Emit(write).DispatchDirect(1, 1, 1);
        write.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(write);

        Assert.Empty(rig.Fatals);
        Assert.Equal(publishes + 1, cache.StencilAlonePublishesForTest);
        Assert.Contains(" wb_fenced=1 ", cache.TakeWritebackFenceCounters());
    }
}
