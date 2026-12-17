// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A CP copy out of HTile words a depth-writing bind left stale copies the words the DB would have left (upstream
/// d06586e7f, GuestBufferCache.ObtainBufferForGpuSurfaceState publishing stale HTile before a copy out of memory): the
/// copy's source is published first, on the host path and on the GPU path alike (MetalRenderHost.CopyGuestMemory).
/// </summary>
public sealed class Cache2HtileCopySceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Garbage = 0xDEADBEEF;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACopyOutOfStaleHtileWordsCopiesTheGeneratedWords(bool allowHost)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3);
        var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(Size, Size);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var destination = rig.Memory.Allocate(sliceSize, 0x8000);
        var words = new uint[sliceSize / 4];
        Array.Fill(words, Garbage);
        rig.Memory.Write(htile, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()));
        var state = depth.State();
        state.Context[Cx.DbZInfo] |= 1u << 29;
        state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
        state.Context[0x01E] = (uint)(htile >> 40);
        state.Context[Cx.DbDepthClear] = SceneState.F(0.25f);
        depth.Draw(state.DepthControl(true, true, CompareFunc.Always), depth.Rect(0.5f, 1, 0, 0, 0, 0, 32, 32));
        rig.Submit(depth.Pm4);
        Assert.True(rig.Host.ImageCache.HasStaleHtile(htile, sliceSize));

        rig.Host.CopyGuestMemory(destination, htile, sliceSize, allowHost);
        rig.Host.FlushAndWaitForGpu();

        var copied = rig.Read<uint>(destination, (int)(sliceSize / 4));
        var generated = rig.Read<uint>(htile, (int)(sliceSize / 4));
        Assert.Empty(rig.Fatals);
        // One word per 8x8 tile of the 64x64 surface is generated; the rest of the padded slice keeps the guest's bytes.
        Assert.Equal(words.Length - (int)(Size / 8 * (Size / 8)), copied.Count(word => word == Garbage));
        Assert.Equal(generated, copied);
    }
}
