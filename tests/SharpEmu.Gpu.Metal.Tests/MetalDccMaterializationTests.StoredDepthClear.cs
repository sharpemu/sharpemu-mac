// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A depth surface the guest clears through its HTILE and then stores into from a shader before binding it as a depth
// target again: the clear comes before the store, and does not erase it at the next bind.
public sealed unsafe partial class MetalDccMaterializationTests
{
    private const ulong StoredColourAddress = DepthAddress + 0x300000;

    private static ImageRequest StoredDepth(ulong htileAddress)
    {
        var storage = DepthAliasRequest(ImageRole.StorageImage);
        storage.StorageHtileAddress = htileAddress;
        return storage;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStoreThatNamesTheHtileTakesThePendingClearEachTime(bool stencil)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depth = HtileDepth(1, stencil);
        var depthId = BoundThenHtileCleared(rig, depth, 0.75f);

        // The second round starts from textures the first handed over both ways.
        for (var round = 0; round < 2; round++)
        {
            rig.Owner.DepthClears.Clear();
            var storage = StoredDepth(SampledHtileAddress);
            var storageId = rig.Cache.FindImage(ref storage);
            Assert.NotEqual(depthId, storageId);
            Assert.Equal(SampledHtileAddress, storage.StorageHtileAddress);
            rig.Cache.AcquireTextureView(storageId, in storage);

            var clear = Assert.Single(rig.Owner.DepthClears);
            Assert.Equal(0.75f, clear.Depth);
            Assert.True(clear.ClearDepth);
            Assert.False(clear.ClearStencil);
            Assert.False(rig.Cache.IsMetadataCleared(SampledHtileAddress, 0));
            // The storage image took the cleared texels, and owns the bytes from here on.
            Assert.True(rig.Cache.GetImage(storageId).IsGpuModified);
            Assert.False(rig.Cache.GetImage(storageId).IsCpuDirty);
            Assert.False(rig.Cache.GetImage(depthId).IsGpuModified);

            // A second store with nothing pending clears nothing.
            rig.Cache.AcquireTextureView(storageId, in storage);
            Assert.Single(rig.Owner.DepthClears);

            rig.Cache.AcquireDepthTargetView(depthId, in depth);
            Assert.True(rig.Cache.ClearMetadata(SampledHtileAddress));
        }

        rig.Harness.Submit();
    }

    // A clear that rewrites only the depth bits of the HTILE words is remembered for later registrations of the HTILE. The
    // depth bind after the store registers it again, and must not find the clear pending once more. A sample takes it too.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMaskedClearThatWasTakenDoesNotComeBackAtTheDepthBind(bool store)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depth = HtileDepth(1);
        var depthId = rig.Cache.FindImage(ref depth);
        rig.Cache.AcquireDepthTargetView(depthId, in depth);
        Assert.True(rig.Cache.SetMetadataSlice(SampledHtileAddress, 0, false));
        rig.Cache.NoteMaskedHtileDepthClear(SampledHtileAddress, 0x1000, 0.75f);
        Assert.True(rig.Cache.IsMetadataCleared(SampledHtileAddress, 0));
        rig.Owner.DepthClears.Clear();

        var request = store ? StoredDepth(SampledHtileAddress) : SampledDepth(depth);
        var id = rig.Cache.FindImage(ref request);
        rig.Cache.AcquireTextureView(id, in request);
        Assert.Equal(0.75f, Assert.Single(rig.Owner.DepthClears).Depth);

        rig.Cache.AcquireDepthTargetView(depthId, in depth);
        Assert.False(rig.Cache.IsMetadataCleared(SampledHtileAddress, 0));
        Assert.Equal(0, rig.Cache.MaskedHtileDepthClearCount);
        rig.Harness.Submit();
    }

    // The memory of a larger depth surface used again: a smaller surface with the same HTILE is stored into at its start, and
    // another image's rendering lives further in. Clearing the larger surface for the store would wipe that rendering.
    [Fact]
    public void AStoreIntoTheStartOfALargerDepthLeavesTheRestAlone()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const uint side = 512;
        Assert.True(TileGeometry.TryGetDepthSize(
            side, side, 0, GuestDepthFormat.Z32Float, GuestStencilFormat.Invalid, false, out _, out _, out var larger));
        var depth = HtileDepth(1);
        depth.Description.Data = new GuestSpan(DepthAddress, larger.Size);
        depth.Description.Extent = new GpuExtent3D(side, side, 1);
        depth.Description.Pitch = TileGeometry.DepthPitch(side, 4);
        depth.Description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = larger.Size, Pitch = depth.Description.Pitch, Height = side };
        BoundThenHtileCleared(rig, depth, 0.75f);
        var tail = rig.Request(ImageRole.ColorTarget, DepthAddress + (larger.Size / 2));
        var tailId = rig.Cache.FindImage(ref tail);
        rig.Cache.AcquireColorTargetView(tailId, in tail);
        Assert.True(rig.Cache.GetImage(tailId).IsGpuModified);
        rig.Owner.DepthClears.Clear();

        var storage = StoredDepth(SampledHtileAddress);
        Assert.True(storage.Description.Data.Size < larger.Size);
        var storageId = rig.Cache.FindImage(ref storage);
        rig.Cache.AcquireTextureView(storageId, in storage);

        Assert.Empty(rig.Owner.DepthClears);
        Assert.True(rig.Cache.GetImage(tailId).IsGpuModified);
        Assert.False(rig.Cache.GetImage(tailId).IsCpuDirty);
        rig.Harness.Submit();
    }

    // Without the HTILE in its descriptor a store leaves the HTILE words as they are, on the console too: the surface
    // still loads as cleared. Nor does a store that names another surface's HTILE take this one's clear.
    [Theory]
    [InlineData(0UL)]
    [InlineData(SampledHtileAddress + 0x10000)]
    public void AStoreThatDoesNotNameTheHtileLeavesThePendingClear(ulong htileAddress)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depthId = BoundThenHtileCleared(rig, HtileDepth(1), 0.75f);
        rig.Owner.DepthClears.Clear();

        var storage = StoredDepth(htileAddress);
        var storageId = rig.Cache.FindImage(ref storage);
        Assert.NotEqual(depthId, storageId);
        rig.Cache.AcquireTextureView(storageId, in storage);

        Assert.Empty(rig.Owner.DepthClears);
        Assert.True(rig.Cache.IsMetadataCleared(SampledHtileAddress, 0));
        rig.Harness.Submit();
    }

    // The whole sequence through the render host, on the pixels: depth cleared to the near plane, the far plane stored
    // into the left half, cleared again, the far plane stored into the right half, and a quad between the two drawn with
    // GREATER_OR_EQUAL. It shows where the last store went alone: the second clear closed the left half again.
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void ADrawPassesWhereAShaderOpenedTheClearedDepth(bool namesHtile, bool masked)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 8 * 1024 * 1024);
        var host = rig.Host;
        var description = rig.PipelineDescription([GpuFormat.R8G8B8A8Unorm], ["float4(1.0f, 0.0f, 0.0f, 1.0f)"]);
        description.Rendering.DepthFormat = GpuFormat.D32Sfloat;
        var pipeline = host.CreateGraphicsPipeline(description);
        var zeros = MetalNative.SendNewBuffer(
            Device.Value, MetalNative.Selector("newBufferWithLength:options:"), AliasWidth * AliasHeight * 4, 0);
        try
        {
            using (host.BeginPreparation())
            {
                var request = HtileDepth(1);
                var depth = host.ImageCache.FindImage(ref request);
                var target = new DepthAttachmentState(new DepthTargetState(
                    new DepthTargetResolution(
                        request, GpuFormat.D32Sfloat, AliasWidth, AliasHeight, 1, false, true, DepthAddress,
                        request.Description.Data.Size, 0, 0, SampledHtileAddress, 0x1000, false, false, false, false),
                    new DepthStencilState(
                        false, 1f, true, true, GpuCompareOp.GreaterOrEqual, false, 0f, 1f, false, 0, false,
                        StencilOperations.Default, default, StencilOperations.Default, default)), depth);

                // The surface's first bind loads its own clear and names the clear value.
                var first = ((IRenderHost)host).AcquireDepthAttachment(in target);
                host.BeginRendering(DepthState(first));
                host.EndRendering();
                for (var half = 0u; half < 2; half++)
                {
                    if (masked)
                    {
                        host.ImageCache.NoteMaskedHtileDepthClear(SampledHtileAddress, 0x1000, 1f);
                    }
                    else
                    {
                        Assert.True(host.ImageCache.ClearMetadata(SampledHtileAddress));
                    }

                    var storage = StoredDepth(namesHtile ? SampledHtileAddress : 0);
                    var storageId = host.ImageCache.FindImage(ref storage);
                    host.ImageCache.AcquireTextureView(storageId, in storage);
                    StoreHalf(host, host.ImageCache.GetImage(storageId).Texture, zeros, half * AliasWidth / 2);
                }

                var colour = rig.MakeTarget(StoredColourAddress, GpuFormat.R8G8B8A8Unorm, AliasWidth, AliasHeight);
                host.ResetBindings();
                var colourState = colour.State;
                var colourView = ((IRenderHost)host).AcquireColorAttachment(in colourState).View;
                var opened = ((IRenderHost)host).AcquireDepthAttachment(in target);
                Assert.Equal(!namesHtile, opened.MetadataClear);
                var state = DepthState(opened);
                state.ColorAttachmentCount = 1;
                state.ColorAttachments[0] = new RenderingAttachment(
                    colourView, GpuFormat.R8G8B8A8Unorm, 0, 0, 0, 0, true, false, false, false, false);
                host.NoteUpcomingDraw(in pipeline, new UpcomingDraw(6, 0));
                host.BeginRendering(in state);
                host.BindPipeline(GpuBindPoint.Graphics, pipeline);
                host.SetDynamicState(new DynamicDrawState(
                    0, 0, AliasWidth, AliasHeight, 0, 1, new ScissorRectangle(0, 0, (int)AliasWidth, (int)AliasHeight), 1,
                    0, 0, 0, 0, true, true, GpuCompareOp.GreaterOrEqual, false, 0, 0, 0, false, 0, 1, false, default, default, 1, 0xF));
                host.Draw(6, 1, 0, 0);
                host.EndRendering();
            }

            host.FlushCommandBuffer();
            var pixels = rig.Read(StoredColourAddress, AliasWidth * AliasHeight * 4);
            for (var y = 0u; y < AliasHeight; y++)
            {
                for (var x = 0u; x < AliasWidth; x++)
                {
                    var red = pixels[((y * AliasWidth) + x) * 4];
                    Assert.True(red == (namesHtile && x >= AliasWidth / 2 ? 0xFF : 0), $"texel ({x}, {y}) has red {red}");
                }
            }
        }
        finally
        {
            MetalNative.SendVoid(zeros, MetalNative.Selector("release"));
        }

        static RenderingState DepthState(in DepthAttachmentAcquisition acquired)
        {
            var state = new RenderingState { Width = AliasWidth, Height = AliasHeight, Layers = 1, Samples = 1 };
            state.DepthStencilAttachment = new RenderingAttachment(
                acquired.View, GpuFormat.D32Sfloat, BitConverter.SingleToUInt32Bits(1f), 0, 0, 0, false, true,
                acquired.MetadataClear, false, false);
            return state;
        }
    }

    // What the shader's image_store does to the storage texture, recorded where the draw that runs it would be.
    private static void StoreHalf(MetalRenderHost host, nint texture, nint zeros, uint left)
    {
        var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.ImageCopy, texture);
        var blit = MetalNative.Send(context.CommandBuffer, MetalNative.Selector("blitCommandEncoder"));
        MetalNative.SendCopyBufferToTextureOptions(
            blit,
            MetalNative.Selector(
                "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:" +
                "toTexture:destinationSlice:destinationLevel:destinationOrigin:options:"),
            zeros, 0, AliasWidth * 4, AliasWidth * AliasHeight * 4,
            new MtlSize { Width = AliasWidth / 2, Height = AliasHeight, Depth = 1 }, texture, 0, 0,
            new MtlOrigin { X = left }, 0);
        MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
    }
}
