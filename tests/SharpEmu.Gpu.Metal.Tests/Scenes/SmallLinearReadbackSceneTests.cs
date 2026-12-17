// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream 4c7d4b550 "[GPU] Keep small linear image readbacks current": a linear image of at most 256 bytes the GPU
/// wrote reaches guest memory at the end of the submission, with no end-of-pipe label, host read or synchronisation in
/// between, so a guest CPU polling it sees the new bytes. The memory is read raw (<see cref="SceneMemory.ReadRaw"/>),
/// as the guest CPU reads it, never through the host's synchronised read.
/// </summary>
public sealed class SmallLinearReadbackSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    [Fact]
    public void ASmallLinearTargetTheGpuDrewIsInGuestMemoryAfterTheSubmission()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // 16 texels of 4 bytes on the 256-byte linear pitch: one 256-byte image, the largest that qualifies.
        const uint width = 16;
        var target = rig.ColorTarget(width, 1, fill: 0x11);
        var size = (int)SceneDraws.LinearPitchBytes(width, 4);
        Assert.True((ulong)size <= MetalImageCache.SmallLinearPublishBytes);
        var state = new SceneState(width, 1).ColorTarget(0, target, width, 1);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, 1f, 0f, 1f, 0f));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);

        var raw = rig.Memory.ReadRaw(target, size);
        for (var texel = 0; texel < width; texel++)
        {
            Assert.Equal(new byte[] { 0xff, 0x00, 0xff, 0x00 }, raw[(texel * 4)..((texel * 4) + 4)]);
        }
    }

    // The threshold is upstream's: a larger linear image the CPU did not write is not read back after every
    // submission (it waits for an end-of-pipe write or a host read), so its raw bytes still hold the old contents
    // until the host's synchronised read publishes them.
    [Fact]
    public void ALargerLinearTargetWaitsForAHostRead()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint width = 64;
        const uint height = 4;
        var target = rig.ColorTarget(width, height, fill: 0x11);
        var size = (int)(SceneDraws.LinearPitchBytes(width, 4) * height);
        Assert.True((ulong)size > MetalImageCache.SmallLinearPublishBytes);
        var state = new SceneState(width, height).ColorTarget(0, target, width, height);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, 1f, 0f, 1f, 0f));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);

        Assert.Equal(new byte[] { 0x11, 0x11, 0x11, 0x11 }, rig.Memory.ReadRaw(target, 4));
        Assert.Equal(new byte[] { 0xff, 0x00, 0xff, 0x00 }, rig.ReadImage(target, width, height)[..4]);
    }
}
