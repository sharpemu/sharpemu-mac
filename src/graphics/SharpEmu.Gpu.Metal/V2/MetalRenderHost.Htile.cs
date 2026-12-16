// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

// The HTile of depth Metal renders to (MetalImageCache.Htile.cs), as upstream's VulkanVideoPresenter marks and publishes it.
internal sealed partial class MetalRenderHost
{
    // The host keeps depth uncompressed and writes no HTile; the words of a depth target it renders to are generated from the
    // texture when the guest reads them. Multisampled targets and mips above 0 are not maintained and keep whatever the guest
    // left in them (upstream VulkanVideoPresenter.HtileIsMaintained).
    private static bool HtileIsMaintained(in DepthTargetResolution resolution) =>
        MetalImageCache.HtileIsMaintained(resolution.Samples, resolution.Request.View.BaseLevel) && resolution.HtileSize != 0;

    // A bind whose registers write depth or stencil leaves the HTile slices it renders to stale (upstream HtileMarkOf: the
    // register write aspects, not a load-as-clear).
    private void MarkHtileStaleForBind(in DepthAttachmentState depth, Libs.Gpu.Buffers.ResourceSlotIdentifier image)
    {
        var resolution = depth.Target.Target;
        if (!resolution.HasHtile || depth.Target.State.AttachmentWriteAspects(resolution.Format) == 0 ||
            !HtileIsMaintained(in resolution))
        {
            return;
        }

        var view = resolution.Request.View;
        var sliceSize = resolution.HtileSize / Math.Max(1u, resolution.Request.Description.Resources.Layers);
        _imageCache.MarkHtileStale(resolution.HtileAddress, view.BaseLayer, view.LayerCount, image, sliceSize,
            resolution.HtileSize, depth.Target.State.DepthClearValue, depth.Target.State.StencilClearValue);
    }

    // Before a masked HTILE depth clear dispatch: the shader reads the old HTile words before it replaces their depth
    // bits, so words still owed by a depth-writing bind are generated now, not after the dispatch overwrote half of them.
    public void PrepareMaskedHtileDepthClear(ulong address, ulong size) => _imageCache.PublishStaleHtiles(address, size);

    // The shared engine recognised a masked HTILE depth clear dispatch (RenderExecutor.DecodeMaskedHtileClear); the dispatch
    // itself ran. The depth surface behind that HTile is cleared to the dispatch's depth from here on.
    public void NoteMaskedHtileDepthClear(ulong address, ulong size, float depth) =>
        _imageCache.NoteMaskedHtileDepthClear(address, size, depth);
}
