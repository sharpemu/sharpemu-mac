// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A scalar load through a guest pointer at an offset the dispatch's user data gives (DeviceAddressBands): only the
/// bytes it reads are bound. The planner alone calls the range 16 MiB long.
/// </summary>
public sealed class DeviceAddressBandSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const ulong Mebibyte = 0x10_0000;
    private readonly bool _enabled = MetalRenderHost.DeviceAddressBandsEnabled;

    // buffer[thread] = *(uint*)(s[0:1] + (s2 << 4))
    private static readonly uint[] LoadAtUserOffset =
    [
        0x8F0A8402,                // s_lshl_b32 s10, s2, 4
        0xF4000300, 0x14000000,    // s_load_dword s12, s[0:1], s10
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E02020C,                // v_mov_b32_e32 v1, s12
        0xE0702000, 0x80010100,    // buffer_store_dword v1, v0, s[4:7], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    public void Dispose() => MetalRenderHost.DeviceAddressBandsEnabled = _enabled;

    private static SceneVertex White(float x, float y) => SceneVertex.At(x, y, 0.5f, 1, 1, 1, 1);

    private static uint[] Load(SceneRig rig, ulong pointer, ulong offset, ulong target)
    {
        rig.Submit(rig.Dispatch(new ScenePm4(), LoadAtUserOffset,
            [Descriptors.Lo(pointer), Descriptors.Hi(pointer), (uint)(offset >> 4), 0, .. Descriptors.Buffer(target, 4, 64, 20)], 1));
        return rig.Read<uint>(target, 64);
    }

    // The word lies past the 16 MiB, in a granule nothing else names: without the band the first dispatch reads zero from
    // a window its command buffer left unnamed, and the granule is learned from that miss.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheFirstLoadFarBehindItsPointerReadsTheGuestsWord(bool bands)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        MetalRenderHost.DeviceAddressBandsEnabled = bands;
        const ulong offset = 72 * Mebibyte;
        var target = rig.Memory.Allocate(256, 256);
        var pointer = rig.Memory.Allocate(64, 256);
        rig.Memory.Write32(pointer + offset, 0x5AFE);

        var loaded = Load(rig, pointer, offset, target);
        var perf = rig.Host.DescribeDeviceAddressReachCounters();
        Output.WriteLine(perf);
        Assert.Empty(rig.Fatals);
        Assert.All(loaded, word => Assert.Equal(bands ? 0x5AFEu : 0u, word));
        Assert.Contains(bands ? " da_misses=0 " : " da_banded=0 da_wide=1", perf);
        Assert.Contains(bands ? " da_banded=1 da_wide=0" : " da_wide=1", perf);
    }

    // An image only the GPU holds, between the pointer and the word, stays where it is; the bytes of one under the word are
    // written back and read.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void AnImageTheLoadDoesNotReadIsNotWrittenBack(bool bands, bool readsImage)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        MetalRenderHost.DeviceAddressBandsEnabled = bands;
        var target = rig.Memory.Allocate(256, 256);
        var pointer = rig.Memory.Allocate(64, 0x10000);
        var image = rig.ColorTarget(64, 64, 4, 0);
        const ulong offset = 8 * Mebibyte;
        rig.Memory.Write32(pointer + offset, 0x5AFE);
        var state = new SceneState(64, 64).ColorTarget(0, image, 64, 64);
        rig.Submit(rig.DrawMesh(new ScenePm4(), state,
            [White(-1, -1), White(1, -1), White(-1, 1), White(-1, 1), White(1, -1), White(1, 1)]));
        Assert.True(rig.Host.ImageCache.HasGpuModifiedImageBytes(image, 64 * 64 * 4), "the draw left no image bytes on the GPU");

        var loaded = Load(rig, pointer, readsImage ? image - pointer : offset, target);
        Assert.Empty(rig.Fatals);
        Assert.All(loaded, word => Assert.Equal(readsImage ? 0xFFFFFFFFu : 0x5AFEu, word));
        if (!readsImage)
        {
            Assert.Equal(bands, rig.Host.ImageCache.HasGpuModifiedImageBytes(image, 64 * 64 * 4));
        }
    }

    // A band may begin in a hole: the pages behind it are bound, and one that lies in the hole whole binds nothing.
    [Fact]
    public void ALoadBehindAHoleReadsAndOneInTheHoleReadsZero()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        MetalRenderHost.DeviceAddressBandsEnabled = true;
        var target = rig.Memory.Allocate(256, 256);
        var pointer = rig.Memory.Allocate(64, 256);
        var hole = rig.Memory.Origin + (72 * Mebibyte);
        rig.Memory.Write32(hole, 0xDEAD);
        rig.Memory.Write32(hole + Mebibyte, 0x5AFE);
        // The pointer and the offset are multiples of 16, so the hole's ends are.
        rig.UnmapRange(hole, Mebibyte);

        Assert.All(Load(rig, pointer, hole + Mebibyte - pointer, target), word => Assert.Equal(0x5AFEu, word));
        Assert.All(Load(rig, pointer, hole - pointer, target), word => Assert.Equal(0u, word));
        Assert.Empty(rig.Fatals);
    }
}
