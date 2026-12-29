// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

// Image lookups, render-target attachment acquisition, and the metadata operations
// a guest fill or clear packet turns into.
internal sealed partial class MetalRenderHost
{

    public ResourceSlotIdentifier FindImage(ref ImageRequest request, bool exactFormat)
    {
        _ = EnsureCommandBuffer();
        return _imageCache.FindImage(ref request, exactFormat);
    }

    // The recorder binds every colour and depth attachment through this and keeps what it writes back: the view
    // narrowed to the texture's mip chain and layers, and the render extent shrunk to the viewed mip of the texture,
    // so a pass never renders past the subresource it names (upstream's VulkanVideoPresenter.FindAttachment).
    public ResourceSlotIdentifier FindAttachment(ref ImageRequest request, ref GpuExtent2D extent, bool exactFormat)
    {
        var id = FindImage(ref request, exactFormat);
        var image = _imageCache.GetImage(id);
        var shape = image.Shape;
        var view = ClampAttachmentToHostLevels(request.View, shape.MipLevels, image.Description.Resources.Levels);
        if (view.BaseLevel >= shape.MipLevels)
        {
            throw Fatal($"Attachment mip {view.BaseLevel} exceeds its texture's {shape.MipLevels} levels: " +
                $"address=0x{request.Description.Data.Address:X16} role={request.Role}.");
        }

        var level = (int)view.BaseLevel;
        var logical = image.Description.HostExtent;
        var layers = AttachmentLayers(in shape, logical.Depth, image.Description.Resources.Layers, level);
        if (view.BaseLayer >= layers || view.LayerCount == 0)
        {
            throw Fatal($"Attachment layers {view.BaseLayer}+{view.LayerCount} exceed the texture mip's {layers} layers: " +
                $"address=0x{request.Description.Data.Address:X16} role={request.Role}.");
        }

        extent.Width = Math.Min(extent.Width, Math.Max(1u, Math.Min(shape.Width, logical.Width) >> level));
        extent.Height = Math.Min(extent.Height, Math.Max(1u, Math.Min(shape.Height, logical.Height) >> level));
        request.View = view with
        {
            // A depth request may find a texture with a stencil plane (or the reverse): the attachment is the texture.
            Format = request.Role == ImageRole.DepthTarget ? image.Description.PixelFormat : view.Format,
            LayerCount = Math.Min(view.LayerCount, layers - view.BaseLayer),
        };
        return id;
    }

    // Upstream's CachedImage.ClampToHostLevels: a view of guest levels past the texture's mip chain (an image whose
    // guest chain runs below 1x1) views the last texture level; a range outside the guest's levels is left for the
    // caller to refuse.
    internal static ImageViewDescription ClampAttachmentToHostLevels(in ImageViewDescription view, uint hostLevels, uint guestLevels)
    {
        if (hostLevels == 0 || hostLevels >= guestLevels || view.LevelCount == 0 ||
            view.BaseLevel >= guestLevels || view.LevelCount > guestLevels - view.BaseLevel)
        {
            return view;
        }

        var clamped = view.BaseLevel >= hostLevels ? view with { BaseLevel = hostLevels - 1, LevelCount = 1 }
            : view.LevelCount > hostLevels - view.BaseLevel ? view with { LevelCount = hostLevels - view.BaseLevel } : view;
        var lastLevel = clamped.BaseLevel + clamped.LevelCount - 1;
        return clamped.MinLod > lastLevel ? clamped with { MinLod = lastLevel } : clamped;
    }

    // The layers a render pass can name at a level: a volume's depth slices of that level, a cube's six faces per
    // cube, otherwise the array slices the image describes.
    internal static uint AttachmentLayers(in MetalTextureShape shape, uint logicalDepth, uint describedLayers, int level)
    {
        if (shape.TextureType == Mtl.TextureType3D)
        {
            return Math.Max(1u, Math.Min(shape.Depth, logicalDepth) >> level);
        }

        var textureLayers = shape.TextureType is Mtl.TextureTypeCube or Mtl.TextureTypeCubeArray
            ? shape.ArrayLength * 6
            : shape.ArrayLength;
        return Math.Min(textureLayers, describedLayers);
    }

    public void BindRenderTarget(ResourceSlotIdentifier image)
    {
        // v2 keeps no per-image binding state: an attachment is resolved again on
        // acquisition, and a replaced image is simply a different slot identifier.
        _ = image;
    }

    /// <summary>False once the cache dropped the image, its slot reused or not: the draw's own bindings replaced it.</summary>
    public bool HoldsImage(ResourceSlotIdentifier image) => _imageCache.TryGetImage(image, out _);

    ColorAttachmentAcquisition IRenderHost.AcquireColorAttachment(in ColorTargetState target)
    {
        var request = target.Resolution.Request;
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteImage(request.Description.Data.Address, (ulong)request.Description.Data.Size, written: true);
        }

        var imageIdentifier = target.Image;
        if (!_imageCache.TryGetImage(imageIdentifier, out _))
        {
            imageIdentifier = _imageCache.FindImage(ref request, exactFormat: false);
        }

        // A level past the target's own chain (a colour target rendered past its 1x1 level) renders into its last
        // level, which is 1x1 too, as upstream's ClampToHostLevels does: the view, the pass and what it marks written
        // name that level. The levels are the target's own: a target found at a mip of a cached chain views that mip
        // (its placement), and clamped against its own one-level description it drew into the chain's level 0.
        var hostLevels = MetalImageTransfer.HostLevels(in request.Description);
        if (request.SurfaceBaseLevel >= hostLevels && hostLevels != 0)
        {
            request = request with { View = request.View with { BaseLevel = request.PlacedLevel + hostLevels - 1, LevelCount = 1 } };
        }

        var metadataClear = _imageCache.TryConsumeDccAttachmentClear(
            in request, in target.Resolution, out var clearValue);
        // BeginRendering, or a clear's drain, decides the upload of a CPU-written target.
        var texture = _imageCache.AcquireColorTargetView(
            imageIdentifier, request with { Role = ImageRole.ColorTarget }, deferRefresh: true);
        var image = _imageCache.GetImage(imageIdentifier);
        if (_dumpSnapshots)
        {
            NoteTargetDescription(texture, in image.Description, request.View.BaseLayer, request.View.BaseLevel,
                $"-meta{request.Description.Metadata.Kind}@{request.Description.Metadata.Range.Address:X}" +
                $"+{request.Description.Metadata.Range.Size:X}-mclr{(metadataClear ? 1 : 0)}");
        }
        if (_attachmentCount < MaxColorAttachments)
        {
            _attachmentImages[_attachmentCount] = imageIdentifier;
        }

        RecordAttachmentSubresource(
            request.View, image.Shape, image.Description.IsVolume, color: true,
            image.Description.BytesPerBlock, image.Texture);
        return new ColorAttachmentAcquisition(
            imageIdentifier,
            new GpuImageHandle((ulong)texture),
            image.Shape.SampleCount,
            metadataClear,
            clearValue);
    }

    private long _untestedDepthWrites;

    // Each HTILE whose depth target loaded as a clear, reported once.
    private readonly HashSet<ulong> _loggedMetadataClearLoads = new();

    internal long TakeUntestedDepthWrites() => Interlocked.Exchange(ref _untestedDepthWrites, 0);

    // Whether the attachment's texture can change under this draw. The guest state calls a
    // draw with depth writes on and the depth test off read-only, but the Metal state
    // writes depth whenever writes are on (the test becomes Always), so such a draw does
    // change the texture, and whatever copied it - an R32 alias - no longer holds it.
    // A metadata clear loads as a clear, so it writes even when the registers do not.
    // Of any of the layers the pass renders.
    private bool DepthAttachmentWrites(in DepthAttachmentState depth, (uint Depth, uint Stencil) pending)
    {
        var resolution = depth.Target.Target;
        var state = depth.Target.State;
        if (WritesAttachment(in state, resolution.Format))
        {
            if (state.IsReadOnly(resolution.Format))
            {
                Interlocked.Increment(ref _untestedDepthWrites);
            }

            return true;
        }

        return pending.Depth != 0 || pending.Stencil != 0;
    }

    // Whether a draw that writes the attachment can change its depth plane, rather than
    // only its stencil: the rules above, for the depth aspect alone. A format without a
    // depth aspect keeps everything in what it calls its data, so it always answers yes.
    private static bool DepthPlaneWrites(in DepthAttachmentState depth, (uint Depth, uint Stencil) pending)
    {
        var resolution = depth.Target.Target;
        var state = depth.Target.State;
        if ((ViewFormatRules.DepthAspects(resolution.Format) & GpuImageAspect.DepthBit) == 0 ||
            (state.AttachmentWriteAspects(resolution.Format) & GpuImageAspect.DepthBit) != 0 ||
            state.DepthWriteEnabled)
        {
            return true;
        }

        return pending.Depth != 0;
    }

    // The pending HTILE clears of the layers a pass renders, by plane: how many layers have one. The stencil half is asked for only
    // by a bind that uses the stencil of a surface whose HTILE holds it.
    private (uint Depth, uint Stencil) PendingHtileClears(
        in DepthTargetResolution resolution, uint firstLayer, uint layerCount, bool stencil)
    {
        if (!resolution.HasHtile)
        {
            return default;
        }

        var (depthLayers, stencilLayers) = _imageCache.CountPendingHtileClears(resolution.HtileAddress, firstLayer, layerCount);
        return (depthLayers, stencil ? stencilLayers : 0);
    }

    // Some layers of the pass have a clear pending and others hold what was rendered, which one load action cannot tell apart:
    // the cleared ones are cleared now and the pass loads them all.
    private void ClearPendingDepthLayers(
        in DepthAttachmentState depth, in ImageRequest request, MetalCachedImage image, uint firstLayer, bool clearDepth, bool clearStencil)
    {
        var state = depth.Target.State;
        var level = request.View.BaseLevel;
        for (var layer = 0u; layer < request.View.LayerCount; layer++)
        {
            var (depthPending, stencilPending) = _imageCache.CountPendingHtileClears(depth.Target.Target.HtileAddress, firstLayer + layer, 1);
            var depthClear = clearDepth && depthPending != 0;
            var stencilClear = clearStencil && stencilPending != 0;
            if (!depthClear && !stencilClear)
            {
                continue;
            }

            var range = new SubresourceRange(level, 1, request.View.BaseLayer + layer, 1);
            ((IMetalImageCacheOwner)this).ClearTextureDepthStencil(
                image.Texture, image.Shape.PixelFormat, in range,
                Math.Max(1, image.Shape.Width >> (int)level), Math.Max(1, image.Shape.Height >> (int)level),
                state.DepthClearValue, state.StencilClearValue, depthClear, stencilClear);
        }
    }

    internal static bool WritesAttachment(in DepthStencilState state, GpuFormat format) =>
        !state.IsReadOnly(format) ||
        (state.DepthWriteEnabled && (ViewFormatRules.DepthAspects(format) & GpuImageAspect.DepthBit) != 0);

    DepthAttachmentAcquisition IRenderHost.AcquireDepthAttachment(in DepthAttachmentState depth)
    {
        var resolution = depth.Target.Target;
        var request = resolution.Request;
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteImage(request.Description.Data.Address, (ulong)request.Description.Data.Size, written: true);
        }

        var imageIdentifier = depth.Image;
        if (!_imageCache.TryGetImage(imageIdentifier, out _))
        {
            imageIdentifier = _imageCache.FindImage(ref request, exactFormat: false);
        }

        // The HTILE clear state is the surface's own, by its own slices: a target that starts partway into a cached
        // array views a layer of that array (its placement), not the slice its HTILE numbers.
        var metadataLayer = request.SurfaceBaseLayer;
        var renderedLayers = Math.Max(request.View.LayerCount, 1);
        // The stencil plane is claimed only by a bind that tests or writes stencil (upstream DepthTargetUse).
        var state = depth.Target.State;
        var usesStencil = state.StencilTestEnabled || state.StencilClearEnabled ||
            (state.AttachmentWriteAspects(resolution.Format) & GpuImageAspect.StencilBit) != 0;
        var loadsStencilClear = usesStencil && request.Description.Metadata.StencilCompressed;
        var pending = PendingHtileClears(in resolution, metadataLayer, renderedLayers, loadsStencilClear);
        var writes = DepthAttachmentWrites(in depth, pending);
        var writesDepth = writes && DepthPlaneWrites(in depth, pending);
        var texture = _imageCache.AcquireDepthTargetView(
            imageIdentifier, request with { Role = ImageRole.DepthTarget }, writes, writesDepth, deferRefresh: true,
            usesStencil: usesStencil);
        // Again: the acquisition registers the HTILE of a surface seen first, and applies a masked clear made before that.
        pending = PendingHtileClears(in resolution, metadataLayer, renderedLayers, loadsStencilClear);
        var metadataClear = pending.Depth == renderedLayers;
        var stencilMetadataClear = pending.Stencil == renderedLayers;
        if ((pending.Depth != 0 || pending.Stencil != 0) && !writes)
        {
            // The clear was found by this acquisition (a masked HTILE clear applied when it registered the HTile): the
            // bind acquired as read-only loads it, so it writes the surface (upstream MarkDepthTargetCleared).
            _imageCache.MarkDepthTargetCleared(imageIdentifier, in request, usesStencil);
        }

        // A register clear loads every layer of the pass, whatever their HTILE says.
        var someDepth = pending.Depth != 0 && !metadataClear && !resolution.DepthClearEnabled;
        var someStencil = pending.Stencil != 0 && !stencilMetadataClear && !resolution.StencilClearEnabled;
        if (someDepth || someStencil)
        {
            ClearPendingDepthLayers(in depth, in request, _imageCache.GetImage(imageIdentifier), metadataLayer, someDepth, someStencil);
        }

        // Also with nothing pending under this name: another name of the words may still have a clear of a layer rendered here.
        if (resolution.HasHtile)
        {
            _imageCache.ConsumeHtileClears(resolution.HtileAddress, metadataLayer, renderedLayers, stencil: loadsStencilClear);
        }

        if (metadataClear)
        {
            if (_loggedMetadataClearLoads.Add(resolution.HtileAddress) || SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][INFO] A depth target loads as cleared because its HTILE is marked cleared: " +
                    $"depth=0x{request.Description.Data.Address:X16} htile=0x{resolution.HtileAddress:X16} " +
                    $"register_clear={resolution.DepthClearEnabled}.");
            }
        }

        // The value a later pending HTILE clear loads at the next bind, and what a sample before that bind reads
        // (MetalImageCache.SampledDepthClear.cs).
        if (resolution.HasHtile)
        {
            _imageCache.NoteDepthClearValue(resolution.HtileAddress, depth.Target.State.DepthClearValue);
        }

        MarkHtileStaleForBind(in depth, in request, imageIdentifier);
        var image = _imageCache.GetImage(imageIdentifier);
        if (_dumpSnapshots)
        {
            NoteTargetDescription(texture, in image.Description, request.View.BaseLayer, request.View.BaseLevel);
        }
        RecordAttachmentSubresource(
            request.View, image.Shape, image.Description.IsVolume, color: false,
            image.Description.BytesPerBlock, image.Texture);
        return new DepthAttachmentAcquisition(
            new GpuImageHandle((ulong)texture), image.Shape.SampleCount, metadataClear, stencilMetadataClear);
    }

    // What the last draw that acquired attachments recorded about them: each draw's preparation
    // starts the per-draw record over (BeginPreparation), and a draw given the same attachments
    // without acquiring them (KeepAttachments) takes it back, so the open pass still sees them as
    // its own (CanContinuePass). The per-attachment arrays keep their values until an acquisition
    // overwrites them.
    private long _acquisitionSequence;
    private long _keptAcquisition;
    private int _keptAttachmentCount;
    private uint _keptDepthLevel;
    private uint _keptDepthSlice;

    public void KeepAttachments()
    {
        _attachmentCount = _keptAttachmentCount;
        _depthAttachmentLevel = _keptDepthLevel;
        _depthAttachmentSlice = _keptDepthSlice;
    }

    private void NoteAttachmentRecorded()
    {
        if (_keptAcquisition != _acquisitionSequence)
        {
            _keptAcquisition = _acquisitionSequence;
            _keptDepthLevel = 0;
            _keptDepthSlice = 0;
        }

        _keptAttachmentCount = _attachmentCount;
        _keptDepthLevel = _depthAttachmentLevel;
        _keptDepthSlice = _depthAttachmentSlice;
    }

    // A created texture view starts at its own level zero; the image texture keeps
    // the real level and slice, so the render pass needs to know which it got.
    private void RecordAttachmentSubresource(
        ImageViewDescription view,
        MetalTextureShape shape,
        bool volume,
        bool color,
        uint texelBytes,
        nint texture)
    {
        // The subresource this attachment really is, which is what a discarded store
        // would throw away: only a pass that covers all of it can discard anything.
        var subresourceWidth = Math.Max(1u, shape.Width >> (int)view.BaseLevel);
        var subresourceHeight = Math.Max(1u, shape.Height >> (int)view.BaseLevel);
        var wholeImage = view.BaseLevel == 0 && view.LevelCount >= shape.MipLevels &&
            view.BaseLayer == 0 && view.LayerCount >= shape.ArrayLength;
        // A volume attachment is always the texture itself - Metal slices it with the
        // depth plane rather than with a view - so its level is the one asked for.
        var level = wholeImage || volume ? view.BaseLevel : 0;
        var slice = wholeImage && !volume ? view.BaseLayer : 0;
        var depthPlane = volume ? view.BaseLayer : 0;
        if (color)
        {
            if (_attachmentCount < MaxColorAttachments)
            {
                _attachmentLevels[_attachmentCount] = level;
                _attachmentSlices[_attachmentCount] = slice;
                _attachmentDepthPlanes[_attachmentCount] = depthPlane;
                _attachmentTexelBytes[_attachmentCount] = texelBytes;
                _attachmentWidths[_attachmentCount] = subresourceWidth;
                _attachmentHeights[_attachmentCount] = subresourceHeight;
                _attachmentTextures[_attachmentCount] = texture;
                _attachmentRealLevels[_attachmentCount] = view.BaseLevel;
                _attachmentRealLayers[_attachmentCount] = view.BaseLayer;
                _attachmentCount++;
            }

            NoteAttachmentRecorded();
            return;
        }

        _depthAttachmentLevel = level;
        _depthAttachmentSlice = slice;
        _depthTexelBytes = texelBytes;
        _depthAttachmentWidth = subresourceWidth;
        _depthAttachmentHeight = subresourceHeight;
        _depthAttachmentTexture = texture;
        _depthAttachmentRealLevel = view.BaseLevel;
        _depthAttachmentRealLayer = view.BaseLayer;
        NoteAttachmentRecorded();
    }

    public void TransitionDepthAttachment(in DepthAttachmentState depth, GpuImageAspect writeAspects)
    {
        // Metal has no image layouts; the pass descriptor's load and store actions
        // carry everything the transition would have expressed.
        _ = depth;
        _ = writeAspects;
    }

    public void MarkGpuWritten(ResourceSlotIdentifier image) => _imageCache.MarkGpuWritten(image);

    public void ResolveImage(
        ResourceSlotIdentifier source,
        uint sourceMip,
        uint sourceLayer,
        ResourceSlotIdentifier destination,
        uint destinationMip,
        uint destinationLayer)
    {
        if (!_imageCache.TryGetImage(source, out var sourceImage) ||
            !_imageCache.TryGetImage(destination, out var destinationImage) ||
            sourceImage.Texture == 0 || destinationImage.Texture == 0)
        {
            return;
        }

        var sameSize =
            Math.Max(sourceImage.Shape.Width >> (int)sourceMip, 1) == Math.Max(destinationImage.Shape.Width >> (int)destinationMip, 1) &&
            Math.Max(sourceImage.Shape.Height >> (int)sourceMip, 1) == Math.Max(destinationImage.Shape.Height >> (int)destinationMip, 1);
        var averages = sourceImage.Shape.SampleCount > 1 && sameSize &&
            sourceImage.Shape.PixelFormat == destinationImage.Shape.PixelFormat && !IsIntegerFormat(sourceImage.Shape.PixelFormat);
        if (sourceImage.Shape.SampleCount > 1 && !averages && !IsIntegerFormat(sourceImage.Shape.PixelFormat))
        {
            // Documented deviation: a resolve between formats or sizes the resolve pass cannot
            // take copies sample zero, as this host did before it averaged.
            MetalV2Diagnostics.WarnOnce(
                "resolve-sample-zero",
                $"A multisample resolve between these images copies sample 0 instead of averaging: " +
                $"source={sourceImage.Shape.PixelFormat} destination={destinationImage.Shape.PixelFormat} sameSize={sameSize}.");
        }

        if (!averages)
        {
            // One sample per pixel: the resolve is a copy. An integer format resolves to
            // sample 0 on the CB, which the same copy gives.
            CopyTextureSubresource(
                sourceImage,
                destinationImage,
                new SubresourceRange(sourceMip, 1, sourceLayer, 1),
                new SubresourceRange(destinationMip, 1, destinationLayer, 1),
                new GpuExtent3D(
                    Math.Max(destinationImage.Shape.Width >> (int)destinationMip, 1),
                    Math.Max(destinationImage.Shape.Height >> (int)destinationMip, 1),
                    1));
            return;
        }

        EncodeResolvePass(sourceImage, sourceMip, sourceLayer, destinationImage, destinationMip, destinationLayer);
    }

    // The CB resolve (CB_COLOR_CONTROL MODE = RESOLVE) averages the samples of each pixel:
    // a pass with no draws whose attachment stores and resolves into the destination.
    // The caller sends only equal-format, equal-size, non-integer subresources here.
    private void EncodeResolvePass(
        MetalCachedImage source,
        uint sourceMip,
        uint sourceLayer,
        MetalCachedImage destination,
        uint destinationMip,
        uint destinationLayer)
    {
        var width = Math.Max(source.Shape.Width >> (int)sourceMip, 1);
        var height = Math.Max(source.Shape.Height >> (int)sourceMip, 1);

        _imageCache.PrepareImageWrite(destination);
        var context = ((IMetalImageCacheOwner)this).BeginTransfer(
            MetalTransferCause.ImageCopy, source.Texture, destination.Texture);
        destination.NoteContentChanged();
        var descriptor = _queue.NewRenderPass();
        try
        {
            var colors = MetalNative.Send(descriptor, SelColorAttachments);
            var attachment = MetalNative.SendAtIndex(colors, SelObjectAtIndex, 0);
            MetalNative.SendVoid(attachment, SelSetTexture, source.Texture);
            MetalV2Native.SendVoidValue(attachment, SelSetLevel, sourceMip);
            MetalV2Native.SendVoidValue(attachment, SelSetSlice, sourceLayer);
            MetalV2Native.SendVoidValue(attachment, SelSetLoadAction, Mtl.LoadActionLoad);
            MetalV2Native.SendVoidValue(attachment, SelSetStoreAction, Mtl.StoreActionStoreAndMultisampleResolve);
            MetalNative.SendVoid(attachment, SelSetResolveTexture, destination.Texture);
            MetalV2Native.SendVoidValue(attachment, SelSetResolveLevel, destinationMip);
            var volume = (ulong)MetalNative.Send(destination.Texture, SelTextureType) == Mtl.TextureType3D;
            MetalV2Native.SendVoidValue(attachment, volume ? SelSetResolveDepthPlane : SelSetResolveSlice, destinationLayer);
            MetalV2Native.SendVoidValue(descriptor, SelSetRenderTargetWidth, width);
            MetalV2Native.SendVoidValue(descriptor, SelSetRenderTargetHeight, height);
            var encoder = context.CommandBuffer.RenderEncoder(descriptor);
            MetalMemoryTelemetry.RenderEncoders.Add();
            if (encoder.IsNull)
            {
                throw Fatal($"A Metal multisample resolve pass could not be encoded: {width}x{height} samples={source.Shape.SampleCount}.");
            }

            WaitForPreviousEncoder(encoder, render: true);
            UpdateEncoderFence(encoder, render: true);
            encoder.EndEncoding();
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded($"image-resolve {width}x{height} samples={source.Shape.SampleCount}");
        }
    }

    private static readonly nint SelSetResolveTexture = MetalNative.Selector("setResolveTexture:");
    private static readonly nint SelSetResolveLevel = MetalNative.Selector("setResolveLevel:");
    private static readonly nint SelSetResolveSlice = MetalNative.Selector("setResolveSlice:");
    private static readonly nint SelSetResolveDepthPlane = MetalNative.Selector("setResolveDepthPlane:");

    public void CopyDepthStencilImage(
        ResourceSlotIdentifier source,
        ResourceSlotIdentifier destination,
        in SubresourceRange range,
        in GpuExtent3D extent,
        GpuImageAspect aspects)
    {
        _ = aspects;
        _imageCache.RefreshImage(source, readRole: "copy-source");
        _imageCache.RefreshImage(destination);
        if (!_imageCache.TryGetImage(source, out var sourceImage) ||
            !_imageCache.TryGetImage(destination, out var destinationImage) ||
            sourceImage.Texture == 0 || destinationImage.Texture == 0)
        {
            return;
        }

        CopyTextureSubresource(sourceImage, destinationImage, in range, in range, in extent);
        _imageCache.MarkGpuWritten(destination);
    }

    private void CopyTextureSubresource(
        MetalCachedImage source,
        MetalCachedImage destination,
        in SubresourceRange sourceRange,
        in SubresourceRange destinationRange,
        in GpuExtent3D extent)
    {
        _imageCache.PrepareImageWrite(destination);
        var context = ((IMetalImageCacheOwner)this).BeginTransfer(
            MetalTransferCause.ImageCopy, source.Texture, destination.Texture);
        // A copy rewrites the destination whether or not its caller marks it written.
        destination.NoteContentChanged();
        var encoder = PassProfileEnabled
            ? PassProfileOpenEncoder(context.CommandBuffer, MetalProfiledEncoder.Blit, "ImageCopy")
            : context.CommandBuffer.BlitEncoder();
        MetalMemoryTelemetry.BlitEncoders.Add();
        if (encoder.IsNull)
        {
            throw Fatal("A Metal blit encoder could not be created for an image copy.");
        }

        WaitForPreviousEncoder(encoder, render: false);
        try
        {
            var layers = ClampedCopyLayers(
                source, destination, in sourceRange, in destinationRange, in extent, out var size, out var sourceLevel, out var destinationLevel);
            for (var layer = 0u; layer < layers; layer++)
            {
                encoder.CopyTexture(
                    source.Texture,
                    sourceRange.BaseLayer + layer,
                    sourceLevel,
                    default,
                    size,
                    destination.Texture,
                    destinationRange.BaseLayer + layer,
                    destinationLevel,
                    default);
            }
        }
        finally
        {
            UpdateEncoderFence(encoder, render: false);
            encoder.EndEncoding();
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(
                $"image-copy extent={extent.Width}x{extent.Height}x{extent.Depth} " +
                $"layers={Math.Min(sourceRange.LayerCount, destinationRange.LayerCount)}");
        }
    }

    public bool IsMetadata(ulong address) => _imageCache.IsMetadata(address);

    public bool CoversMetadata(ulong address, ulong size) => _imageCache.CoversMetadata(address, size);

    public bool ClearMetadata(ulong address, uint? word = null, ulong size = 0) => _imageCache.ClearMetadata(address, word, size);

    public bool ClearRewrittenHtile(ulong address, ulong size) => _imageCache.ClearRewrittenHtile(address, size);

    public bool NoteHtileWritten(ulong address, ulong size = 0) => _imageCache.NoteHtileWritten(address, size);

    public void NoteHtileCleared(ulong address) => _imageCache.NoteHtileCleared(address);

    // The three stand-ins for a consumed fill or clear dispatch below log the bytes they take the clear of in the GPU write log
    // (no pending record: what owns them now is the image or the bytes written): a program resolution ahead of the dispatch
    // that read any of them is refused at its take (IConcurrentResolveHost.ImageClearWritesLogged).
    public bool TryClearImageFromBuffer(ulong address, ulong size, uint packedClear)
    {
        _ = EnsureCommandBuffer();
        return LogHostClear(_imageCache.TryClearImageFromBuffer(address, size, packedClear), address, size);
    }

    public bool TryAbsorbDccFill(ulong address, ulong size, uint fillValue) =>
        LogHostClear(_imageCache.TryAbsorbDccFill(address, size, fillValue), address, size);

    public bool TryFillDccMetadata(ulong address, ulong size, uint fillValue)
    {
        if (!_imageCache.OverlapsDccMetadata(address, size))
        {
            return false;
        }

        _imageCache.RecordDccFill(address, size, fillValue);
        FillGuestMemory(address, size, fillValue);
        _imageCache.NoteDccFillWritten(address, size, fillValue);
        NoteHtileFill(address, size, fillValue);
        return LogHostClear(true, address, size);
    }

    // A metadata clear changes what the image cache holds about the surface and writes no guest bytes; the ranges the
    // dispatch would have stored to are logged all the same, so a resolution that read any of them is made again.
    public void NoteConsumedWrites(ulong address, ulong size) => _ = LogHostClear(true, address, size);

    // SHARPEMU_PREFETCH_EXACT_CLEARS=0 (or off): the prefetch refuses every job resolved ahead of a consumed clear again
    // (ImageClearWritesLogged false), so the clears log nothing either, as before the log existed: no extra refusals and
    // no faster log wrap. Tests set it on one host.
    internal bool LogHostClears
    {
        get => _logHostClears ?? LiveSwitches.PrefetchExactClears.Value != 0;
        set => _logHostClears = value;
    }

    private bool? _logHostClears;

    private bool LogHostClear(bool taken, ulong address, ulong size)
    {
        if (taken && LogHostClears)
        {
            _gpuWrites.LogHostWrite(address, size);
        }

        return taken;
    }

    public void PrepareMemoryWritingDraw()
    {
        // A store-only draw needs no special setup on Metal: the open render pass
        // already has the window buffers resident and hazard-tracked. The ranges the
        // draw stores into were recorded when its storage buffers were bound, so a
        // later read of those bytes waits for this submission and a read of anything
        // else does not.
    }
}
