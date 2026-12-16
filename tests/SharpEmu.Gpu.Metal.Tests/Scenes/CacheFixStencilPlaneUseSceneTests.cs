// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream's DepthTargetUse (GuestImageCache.AcquireDepthTargetCore): a depth bind that neither tests, writes nor clears
/// stencil leaves the stencil plane's memory to the guest; "no record claims, uploads or owns" it. The depth image's
/// writeback therefore never puts the stencil it loaded at such a bind over bytes the guest wrote there since, whatever
/// wrote them (a command-processor WRITE_DATA here, which tells only images over those bytes).
/// </summary>
public sealed class CacheFixStencilPlaneUseSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    // A read-only depth bind without stencil that loads a masked HTILE depth clear (MarkDepthTargetCleared) writes the depth
    // plane only: a colour target the GPU drew into the stencil plane's memory stays the guest's, with no hand-over or
    // publish of it into the depth image (upstream MarkDepthTargetCleared claims no stencil).
    [Fact]
    public void AReadOnlyBindThatLoadsAnHtileClearLeavesAColourTargetInItsStencilPlaneAlone()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var plane = depth.Stencil;
        var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(Size, Size);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var words = new uint[sliceSize / 4];
        Array.Fill(words, 0xDEADBEEFu);
        rig.Memory.Write(htile, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()));

        rig.DrawMesh(depth.Pm4, new SceneState(Size, Size).ColorTarget(0, plane, Size, Size), depth.Full(0.5f, 0, 1, 0));
        rig.Submit(depth.Pm4);
        _ = cache.TakeStencilDeviceHandOvers();
        _ = cache.TakeStencilPlanePublishes();
        _ = cache.TakeReadOnlyDepthClearLoads();

        const float Masked = 0.875f;
        rig.Host.NoteMaskedHtileDepthClear(htile, sliceSize, Masked);
        var state = depth.State();
        state.Context[Cx.DbZInfo] |= 1u << 29;
        state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
        state.Context[0x01E] = (uint)(htile >> 40);
        state.Context[Cx.DbDepthClear] = SceneState.F(Masked);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state.DepthControl(true, false, CompareFunc.Always), depth.Full(0.75f, 1, 0, 0));
        rig.Submit(pm4);

        var values = rig.Read<float>(depth.Depth, (int)(Size * Size));
        var bytes = rig.Read(plane, (int)(Size * Size * 4));
        Assert.Empty(rig.Fatals);
        Assert.Equal(1L, cache.TakeReadOnlyDepthClearLoads());
        Assert.Equal(Masked, values[0]);
        Assert.Equal(0L, cache.TakeStencilDeviceHandOvers());
        Assert.Equal(0L, cache.TakeStencilPlanePublishes());
        var green = 0;
        for (var i = 0; i < bytes.Length; i += 4)
        {
            green += bytes[i] == 0 && bytes[i + 1] == 0xFF && bytes[i + 2] == 0 && bytes[i + 3] == 0xFF ? 1 : 0;
        }

        Assert.Equal((int)(Size * Size), green);
    }
}
