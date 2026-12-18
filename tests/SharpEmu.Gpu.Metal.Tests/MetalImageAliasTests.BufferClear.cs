// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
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

    // Pins the stencil refresh in TryClearImageFromBuffer: the clear writes the depth plane alone, so an image that still
    // owes its texture the guest's bytes uploads them first. Completing the clear as a whole-image write (RefreshComplete)
    // without that upload left the stencil plane holding whatever the texture had before, and nothing reloads it later:
    // the image says it agrees with guest memory.
    [Fact]
    public void ABufferClearOfADepthImageKeepsTheStencilPlaneTheGuestHolds()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = DepthStencilRequest();
        var depthSize = request.Description.Data.Size;
        var stencilSize = request.Description.Stencil.Size;
        rig.WriteGuest(ImageAddress, Depths(depthSize, 0.5f));
        rig.WriteGuest(StencilPlaneAddress, Enumerable.Repeat(StencilValue, (int)stencilSize).ToArray());

        // Found, never yet uploaded: its texture owes both planes.
        var identifier = rig.Cache.FindImage(ref request);
        var image = rig.Cache.GetImage(identifier);
        Assert.NotEqual(0, image.Texture);
        Assert.True(image.IsCpuDirty);
        Assert.False(image.IsGpuModified);

        rig.Owner.DepthClears.Clear();
        Assert.True(rig.Cache.TryClearImageFromBuffer(ImageAddress, depthSize, 0));
        Assert.Equal([(image.Texture, 0f, true, false)], rig.Owner.DepthClears);
        Assert.False(image.IsCpuDirty);
        Assert.True(image.IsGpuModified);
        rig.Harness.Submit();
        rig.Harness.Begin();

        // Without the refresh the texture's stencil was never written: every texel read 0, not the guest's 0x5A.
        Assert.All(ReadStencilTexels(rig, image), texel => Assert.Equal(StencilValue, texel));

        // Bound again with its stencil, nothing reloads the plane: what the clear left is what the pass tests against.
        rig.Cache.AcquireDepthTargetView(identifier, in request);
        Assert.All(ReadStencilTexels(rig, rig.Cache.GetImage(identifier)), texel => Assert.Equal(StencilValue, texel));
    }

    // Pins the drain in TryClearImageFromBuffer: an attachment over the cleared bytes whose acquire left its upload to its
    // pass (MetalImageCache.DeferredRefresh) was acquired before the fill, so it is the older writer of those bytes. Drained
    // first, it is marked written and then gives the shared bytes up to the clear. Left waiting, it was marked written only
    // when the wait ended, after the clear: its upload of the guest's older bytes became the newest write there, and the
    // cleared image bound again took those bytes back instead of the clear.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ABufferClearResolvesAnOverlappingAttachmentStillWaitingForItsUpload(bool aliasTransitions)
    {
        if (!RequireDevice()) return;
        if (!MetalV2Diagnostics.SkipOverwrittenRefresh) return;
        using var rig = new Rig(Device.Value);
        // With transitions on, the waiting attachment also leaves its alias sync to the pass (AliasesPending).
        rig.Cache.AliasTransitionsEnabled = aliasTransitions;

        // The image the fill clears, GPU-written before.
        var clearedRequest = Rig.Request(ImageAddress, SmallSide, ImageRole.ColorTarget);
        rig.WriteGuest(ImageAddress, MetalTileOracle.Pattern((int)SmallSize, 0x21));
        var cleared = rig.Acquire(clearedRequest);
        rig.Harness.Submit();
        rig.Harness.Begin();

        // An attachment over the 4 KiB before the cleared image and all of it, which the CPU wrote since; its acquire
        // leaves the upload to the pass it is bound for.
        var attachmentAddress = ImageAddress - SmallSize;
        rig.WriteGuest(attachmentAddress, MetalTileOracle.Pattern((int)(2 * SmallSize), 0x5A));
        rig.Cache.InvalidateMemory(attachmentAddress, 2 * SmallSize);
        var attachmentRequest = Rig.Request(attachmentAddress, LargeSide, 2 * AliasRows, ImageRole.ColorTarget);
        var attachment = rig.Cache.FindImage(ref attachmentRequest);
        Assert.NotEqual(cleared, attachment);
        rig.Cache.AcquireColorTargetView(attachment, in attachmentRequest, deferRefresh: true);
        Assert.True(rig.Cache.HasDeferredRefreshes);

        // The fill of the cleared image's bytes, taken as its clear.
        rig.Owner.ColorClears.Clear();
        Assert.True(rig.Cache.TryClearImageFromBuffer(ImageAddress, SmallSize, 0));
        var clearedImage = rig.Cache.GetImage(cleared);
        Assert.Equal([clearedImage.Texture], rig.Owner.ColorClears);
        EncodeZeroes(rig, clearedImage);

        // A flush ends whatever still waits; then the cleared image is bound again.
        rig.Cache.DrainDeferredRefreshes();
        Assert.Equal(cleared, rig.Acquire(clearedRequest));
        rig.Harness.Submit();
        rig.Harness.Begin();
        Assert.Equal(new byte[SmallSize], ReadTexture(rig, rig.Cache.GetImage(cleared)));
        // The attachment keeps its own bytes outside the cleared range.
        Assert.Equal(
            MetalTileOracle.Pattern((int)(2 * SmallSize), 0x5A)[..(int)SmallSize],
            ReadTexture(rig, rig.Cache.GetImage(attachment))[..(int)SmallSize]);
    }

    private const ulong StencilPlaneAddress = GuestBase + 0x80000;
    private const byte StencilValue = 0x5A;

    // A D32S8 target of DepthWidth x DepthHeight at ImageAddress, Depth tile mode, its stencil plane at StencilPlaneAddress.
    private static ImageRequest DepthStencilRequest()
    {
        Assert.True(TileGeometry.TryGetDepthSize(DepthWidth, DepthHeight, 0, GuestDepthFormat.Z32Float,
            GuestStencilFormat.Stencil8UInt, false, out var stencilSize, out _, out var depthSize));
        var pitch = TileGeometry.DepthPitch(DepthWidth, 4);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(ImageAddress, depthSize.Size);
        description.Stencil = new GuestSpan(StencilPlaneAddress, stencilSize.Size);
        Assert.True(ImageAddress + depthSize.Size <= StencilPlaneAddress);
        description.PixelFormat = GpuFormat.D32SfloatS8Uint;
        description.GuestFormat = GuestPixelFormat.Bits32Float;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(DepthWidth, DepthHeight, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = pitch;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Depth;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = depthSize.Size, Pitch = pitch, Height = DepthHeight };
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.D32SfloatS8Uint,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.DepthBit,
            LayerCount = 1,
            Usage = GpuImageUsage.DepthStencilAttachmentBit,
        };
        return new ImageRequest(description, view, ImageRole.DepthTarget);
    }

    private static byte[] Depths(ulong size, float value)
    {
        var bytes = new byte[size];
        for (var offset = 0; offset + 4 <= bytes.Length; offset += 4)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(offset), value);
        }

        return bytes;
    }

    private static readonly nint SelCopyTextureToBuffer = MetalNative.Selector(
        "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
        "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:");

    // The stencil plane's texels, straight off the depth-stencil texture.
    private static byte[] ReadStencilTexels(Rig rig, MetalCachedImage image)
    {
        var description = image.Description;
        var rowBytes = (ulong)description.Extent.Width;
        var sliceBytes = rowBytes * description.Extent.Height;
        var buffer = rig.Harness.Buffer(sliceBytes);
        var blit = rig.Harness.Tiler.BeginBlit(rig.Harness);
        MetalNative.SendCopyTextureToBufferOptions(blit, SelCopyTextureToBuffer,
            image.Texture, 0, 0, default,
            new MtlSize { Width = description.Extent.Width, Height = description.Extent.Height, Depth = 1 },
            buffer, 0, (nuint)rowBytes, (nuint)sliceBytes, (nuint)MtlBlitOption.StencilFromDepthStencil);
        MetalTiler.EndEncoding(blit);
        rig.Harness.Submit();
        rig.Harness.Begin();
        return rig.Harness.Read(buffer, 0, sliceBytes);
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
