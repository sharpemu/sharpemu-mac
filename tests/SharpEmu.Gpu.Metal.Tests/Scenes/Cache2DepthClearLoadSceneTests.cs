// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A depth bind that tests without writing still writes the surface when it loads the clear its HTile state holds
/// (upstream 3b5896ee4, GuestImageCache.MarkDepthTargetCleared). Here the clear is a masked HTILE clear noted before the
/// surface's first bind, so the bind's own acquisition registers the HTile and finds the clear: the surface it leaves is
/// the cleared one, and a host read of its bytes gets the clear, not what guest memory held before.
/// </summary>
public sealed class Cache2DepthClearLoadSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const float Old = 0.5f;
    private const float Masked = 0.875f;

    [Fact]
    public void AReadOnlyFirstBindThatLoadsAMaskedHtileClearLeavesTheClearedSurface()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3);
        var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(Size, Size);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var words = new uint[sliceSize / 4];
        Array.Fill(words, 0xDEADBEEFu);
        rig.Memory.Write(htile, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()));
        const int floats = 0x100000 / 4;
        var old = new float[floats];
        Array.Fill(old, Old);
        rig.Memory.Write(depth.Depth, System.Runtime.InteropServices.MemoryMarshal.AsBytes(old.AsSpan()));

        rig.Host.NoteMaskedHtileDepthClear(htile, sliceSize, Masked);
        var state = depth.State();
        state.Context[Cx.DbZInfo] |= 1u << 29;
        state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
        state.Context[0x01E] = (uint)(htile >> 40);
        // The DB clear register agrees with the masked clear, as the guest's own clear dispatch leaves it.
        state.Context[Cx.DbDepthClear] = SceneState.F(Masked);
        // A depth test without a depth write: the bind writes nothing but the clear it loads.
        depth.Draw(state.DepthControl(true, false, CompareFunc.Always), depth.Full(0.75f, 1, 0, 0));
        rig.Submit(depth.Pm4);

        var values = rig.Read<float>(depth.Depth, floats);
        Assert.Empty(rig.Fatals);
        Assert.Equal((int)(Size * Size), values.Count(value => value == Masked));
    }
}
