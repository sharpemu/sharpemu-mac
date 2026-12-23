// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A texture that holds guest contents over memory another image drew into since, laid out differently: another texel
/// size, extent, pitch or tiling (upstream's HandOverNewerImagesToTexture and HasNewerImageOfAnotherShape). Ghost of Yotei's
/// upscaler samples an R16F 1080p texture over the memory its R8 targets draw each frame. The texture reads those bytes as
/// the console does: what was drawn goes to guest memory and the texture loads it from there, once per draw.
///
/// Any other read through a layout the drawn bytes do not fit keeps skipping them (SynchronizeAliases): Demon's Souls binds
/// a shadow array over transients and never samples it. So it is only for colour images that start at one address, and only
/// for a texture the GPU did not write: one that was a target keeps the texels it gave up (MetalImageCache.AliasNoise.cs).
/// </summary>
internal sealed partial class MetalImageCache
{
    // Whether a read of this image takes the bytes of every colour image drawn over it, whatever their layouts: one of them
    // starts where it does. Two sizes of one surface hand over their shared rectangle instead (ResizeSiblings.cs). Caller
    // holds the lock.
    private bool TakesOtherLayouts(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image)
    {
        ref readonly var description = ref image.Description;
        if (image.IsGpuModified || image.NoiseRuns.Length != 0 || description.IsDepth || description.HasStencil)
        {
            return false;
        }

        foreach (var otherIdentifier in FindImagesInRange(description.Data.Address, 1, pageOverlap: false))
        {
            if (otherIdentifier != imageIdentifier && _slots.TryGet(otherIdentifier) is { IsGpuModified: true, IsCpuDirty: false } other &&
                !other.Description.IsDepth && other.Description.Data.Address == description.Data.Address &&
                !SameTexelLayout(in description, in other.Description) &&
                !IsResizeSibling(in description, in other.Description))
            {
                return true;
            }
        }

        return false;
    }
}
