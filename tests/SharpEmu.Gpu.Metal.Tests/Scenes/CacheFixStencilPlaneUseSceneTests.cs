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
    private const uint Written = 0xA5A5_A5A5;

    private static void WriteData(ScenePm4 stream, ulong address, params uint[] words) =>
        stream.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACommandProcessorWriteIntoTheStencilPlaneAfterADepthOnlyBindSurvivesTheDepthWriteback(bool laterSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var plane = depth.Stencil;
        var guest = new byte[0x10000];
        Array.Fill(guest, (byte)0x5A);
        rig.Memory.Write(plane, guest);

        depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.5f, 0, 0, 1));
        var pm4 = depth.Pm4;
        if (laterSubmission)
        {
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        WriteData(pm4, plane, Written, Written, Written, Written);
        rig.DrawMesh(pm4, depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 0, 1));
        rig.Submit(pm4);

        // The depth plane goes out (its writeback is what could carry the stencil loaded at the first bind).
        var depthBytes = rig.Read<float>(depth.Depth, (int)(Size * Size));
        var bytes = rig.Read(plane, 0x10000);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0.25f, depthBytes[0]);
        Assert.Equal(16, bytes.AsSpan(0, 16).Count((byte)0xA5));
        Assert.Equal(0x10000 - 16, bytes.AsSpan(16).Count((byte)0x5A));
    }

    // F5: the surface bound again with its stencil plane moved, while the old plane's writeback records nothing (no guest
    // window). The texture alone holds the stencil the GPU wrote for the old plane, so the bind keeps the old plane instead
    // of reloading from the new one; once the writeback can be recorded the old plane gets that stencil.
    [Fact]
    public void AStencilPlaneMoveWhoseWritebackRecordsNothingKeepsTheOldPlane()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var planeB = rig.Memory.Allocate(0x100000, 0x10000);
        var other = new byte[0x10000];
        Array.Fill(other, (byte)0x22);
        rig.Memory.Write(planeB, other);

        var first = depth.State().DepthControl(true, true, CompareFunc.Always, stencil: true);
        DepthSceneTests.SetStencil(first, new StencilFace(0, 4, 0, OpValue: 0x11));
        depth.Draw(first, depth.Full(0.5f, 1, 0, 0));
        rig.Submit(depth.Pm4);
        _ = cache.TakeStencilPlaneMovesRefused();

        cache.RefuseWritebackForTest = image => image.Description.Data.Address == depth.Depth;
        var second = depth.State();
        second.Context[Cx.DbStencilReadBase] = (uint)(planeB >> 8);
        second.Context[Cx.DbStencilWriteBase] = (uint)(planeB >> 8);
        second.Context[Cx.DbStencilReadBaseHi] = (uint)(planeB >> 40);
        second.Context[Cx.DbStencilWriteBaseHi] = (uint)(planeB >> 40);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, second.DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 1, 0));
        rig.Submit(pm4);
        cache.RefuseWritebackForTest = null;

        // The bytes first: without the refusal check they are what fails (plane A never gets the stencil), the counter after.
        var depthValues = rig.Read<float>(depth.Depth, (int)(Size * Size));
        var planeA = rig.Read(depth.Stencil, (int)(Size * Size * 4));
        var planeBBytes = rig.Read(planeB, 0x10000);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0.25f, depthValues[0]);
        Assert.Equal((int)(Size * Size), planeA.Count((byte)0x11));
        Assert.Equal(0x10000, planeBBytes.Count((byte)0x22));
        Assert.Equal(1L, cache.TakeStencilPlaneMovesRefused());
    }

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
