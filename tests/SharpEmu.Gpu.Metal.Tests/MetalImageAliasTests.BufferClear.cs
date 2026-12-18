// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A guest fill taken as a clear of the one image over exactly its range (TryClearImageFromBuffer) is a write of every
// byte there, the newest one: an alias the GPU wrote before it gives those bytes up, and an image bound over them
// afterwards takes the clear, not the alias. Demon's Souls zeroes its 72-layer froxel array with such a fill every frame;
// once the first layer was bound as an image of its own, it loaded the R32Uint transient under the array's head instead,
// the additive froxel draw landed on those integers, and red and blue read as half-float NaN (a magenta fog region).
public sealed unsafe partial class MetalImageAliasTests
{
    [Fact]
    public void AnImageBoundAfterABufferClearTakesTheClearNotAnOlderAlias()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const uint layers = 4;
        // The array, last written on the GPU (the previous frame's froxel injection and fog passes).
        var arrayRequest = Rig.ArrayRequest(ImageAddress, SmallSide, layers, ImageRole.ColorTarget);
        var arraySize = arrayRequest.Description.Data.Size;
        rig.WriteGuest(ImageAddress, MetalTileOracle.Pattern((int)arraySize, 0x11));
        var array = rig.Acquire(arrayRequest);

        // Bytes of the first layer bound as a target of their own (the top half of it, which the array does not place as a
        // view): the standalone image Demon's Souls' froxel pass binds once its R32Uint neighbour is evicted.
        var layerRequest = Rig.Request(ImageAddress, SmallSide, SmallSide / 2, ImageRole.ColorTarget);
        var layer = rig.Acquire(layerRequest);
        Assert.NotEqual(array, layer);
        rig.Harness.Submit();
        rig.Harness.Begin();

        // A transient whose tail covers the array's first layer, written on the GPU this frame (cs D8EE).
        var transientAddress = ImageAddress - SmallSize;
        var transientBytes = MetalTileOracle.Pattern((int)(2 * SmallSize), 0x5A);
        rig.WriteGuest(transientAddress, transientBytes);
        var transient = rig.Acquire(Rig.Request(transientAddress, LargeSide, 2 * AliasRows, ImageRole.ColorTarget));
        Assert.True(rig.Cache.GetImage(transient).IsGpuModified);
        rig.Harness.Submit();
        rig.Harness.Begin();

        // The per-frame zero of the whole array, taken as a clear of its texture.
        rig.Owner.ColorClears.Clear();
        Assert.True(rig.Cache.TryClearImageFromBuffer(ImageAddress, arraySize, 0));
        var cleared = rig.Cache.GetImage(array);
        Assert.Equal([cleared.Texture], rig.Owner.ColorClears);
        EncodeZeroes(rig, cleared);

        // The layer bound as a target again holds the clear.
        Assert.Equal(layer, rig.Acquire(layerRequest));
        var target = rig.Cache.GetImage(layer);
        rig.Harness.Submit();
        rig.Harness.Begin();
        // Without the hand-over this held the transient's bytes, while the array's texture held the clear.
        var got = ReadTexture(rig, target);
        Assert.Equal(new byte[SmallSize / 2], got);

        // The alias handed its run over: it no longer owns the bytes the clear wrote.
        var olderAlias = rig.Cache.GetImage(transient);
        Assert.True(!olderAlias.IsGpuModified || olderAlias.IsStaleOver(SmallSize, 2 * SmallSize));
    }

    // What the host's clear would leave in the texture: zero in every layer.
    private static void EncodeZeroes(Rig rig, MetalCachedImage image)
    {
        var description = image.Description;
        var size = description.Data.Size;
        var zeroes = rig.Harness.Buffer(new byte[size]);
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
            rig.Harness, in description, new SubresourceRange(0, 1, 0, description.Resources.Layers), new MetalGuestRange(zeroes, 0, size, 0),
            default, image.Texture, 0, size));
        rig.Harness.Submit();
        rig.Harness.Begin();
    }
}
