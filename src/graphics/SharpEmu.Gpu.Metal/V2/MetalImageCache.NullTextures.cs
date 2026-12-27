// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// The one-texel images null descriptors bind (GetNullImage), kept by the render host by the shape of the binding
// (MetalRenderHost.NullTextures.cs).
internal sealed partial class MetalImageCache
{
    /// <summary>
    /// The stamp of a sampled null binding just acquired; false for an image that has guest memory. Only the image's own
    /// <see cref="MetalCachedImage.BindingVersion"/> and its slot can end it: it lies over no bytes, so no other image, stencil
    /// plane, write or DCC metadata has a part in what an acquire of it does.
    /// </summary>
    internal bool TryStampNullTexture(ResourceSlotIdentifier imageIdentifier, out TextureMemoStamp stamp)
    {
        using var held = _lock.Hold();
        stamp = default;
        if (_slots.TryGet(imageIdentifier) is not { } image || image.Texture == 0 || image.IsCpuDirty || image.IsGpuModified ||
            !ImageDescription.IsEmptyRange(image.Description.Data))
        {
            return false;
        }

        stamp = new TextureMemoStamp(image, image.BindingVersion, 0, 0, 0, _stencilOwnersVersion);
        return true;
    }

    /// <summary>
    /// <see cref="TryReacquireTextureViewHeld"/> for a binding of <see cref="TryStampNullTexture"/>. The use is noted once per
    /// submission: the image has no levels to fit, and nothing asks for the order of uses within one.
    /// </summary>
    internal bool TryReacquireNullTextureHeld(ResourceSlotIdentifier imageIdentifier, in TextureMemoStamp stamp, ulong serial)
    {
        var image = stamp.Image;
        if (image.BindingVersion != stamp.ImageVersion || !ReferenceEquals(_slots.TryGet(imageIdentifier), image))
        {
            return false;
        }

        if (image.LastUseSerial < serial)
        {
            TouchImage(image);
            image.NoteUse(serial);
        }

        return true;
    }

    /// <summary>The view a null binding gets, without the rest of an acquire (=verify).</summary>
    internal nint ViewOfNullTexture(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, out ulong resourceId)
    {
        using var held = _lock.Hold();
        return _slots[imageIdentifier].GetOrCreateView(request.View, out resourceId);
    }

    /// <summary>Drops the image from the cache, as the budget would (tests).</summary>
    internal void DropForTest(ResourceSlotIdentifier imageIdentifier)
    {
        using var held = _lock.Hold();
        ReleaseImage(imageIdentifier, MetalImageReleaseCause.Budget);
    }
}
