// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

// A shader that clears a depth surface through its single-channel colour format (ImageFillDetector): every texel of the
// colour twin gets one value. Run as written it needs a texture of the colour format, whose contents are copied into the
// depth texture for the pass that draws over the clear, and copied back the next time the shader stores through the twin
// or a shader samples it. Unreal clears each shadow map so: two whole copies of the map a frame, and the depth pass
// loads what is one value everywhere.
//
// The clear is made to the depth texture instead, where it waits to be the next depth pass's load action
// (MetalRenderHost.ClearTextureDepthStencil). The colour twin has nothing left that anyone will read, so it is dropped,
// and the depth texture answers for the twin's samples from there on (MetalImageCache.DepthTwin.cs).
//
// Only a depth texture that has been a depth target is cleared this way. Any other storage image keeps its dispatch: a
// dispatch joins the compute encoder that is open, and a clear of a texture no pass is about to draw to needs a render
// pass of its own.
//
// SHARPEMU_METAL_V2_IMAGE_FILLS=0 runs every such shader as written.
internal sealed partial class MetalImageCache
{
    private bool? _imageFillsOverride;

    /// <summary>The live switch, or what a test set for this cache.</summary>
    internal bool ImageFillsEnabled
    {
        get => _imageFillsOverride ?? LiveSwitches.ImageFills.Value != 0;
        set => _imageFillsOverride = value;
    }

    // A twin the game also stores through by other shaders comes back after every drop, and each return is a new texture.
    // Past this many it is kept, stale, and handed the depth texture's contents when it is next used.
    private const int MaxFillTwinReleases = 4;

    private long _fillTwinReleases;

    /// <summary>Colour twins dropped by a clear of their depth texture since the last read.</summary>
    internal long TakeFillTwinReleases() => Interlocked.Exchange(ref _fillTwinReleases, 0);

    /// <summary>
    /// Clears the depth image that holds the bytes of this storage image to the value the shader stores in each of its
    /// texels, given as the float bits the store puts in the image's one channel. False, with the reason, leaves the
    /// shader to run.
    /// </summary>
    public bool TryClearDepthFromImageFill(in ImageRequest request, in ImageFillCandidate fill, uint texel, out string? fallback)
    {
        ref readonly var stored = ref request.Description;
        if (!DepthTwins || FillDepthFormat(in request) is not { } depthFormat)
        {
            fallback = "format";
            return false;
        }

        if (stored.Samples > 1 || stored.Resources.Levels != 1 || stored.HasMetadata || stored.Type != GuestImageType.Color2D ||
            request.View.BaseLevel != 0 || request.View.BaseLayer != 0 || !IsValidRange(stored.Data.Address, stored.Data.Size))
        {
            fallback = "shape";
            return false;
        }

        if (fill.Width < stored.Extent.Width || fill.Height < stored.Extent.Height ||
            Math.Min(fill.Layers, request.View.LayerCount) < stored.Resources.Layers)
        {
            fallback = "region";
            return false;
        }

        if (!TryExactDepth(depthFormat, texel, out var depth))
        {
            fallback = "value";
            return false;
        }

        using var held = _lock.Hold();
        var selected = ResourceSlotIdentifier.Invalid;
        var twins = new ImageQueryResults();
        foreach (var identifier in FindImagesInRange(stored.Data.Address, stored.Data.Size, pageOverlap: false))
        {
            if (_slots.TryGet(identifier) is not { } candidate || candidate.Description.Data.Address != stored.Data.Address)
            {
                continue;
            }

            if (candidate.Description.PixelFormat == depthFormat && candidate.Uses.DepthTarget && candidate.Texture != 0 &&
                candidate.FirstLevel == 0 && !candidate.IsWindowLinearView &&
                _transfer.SamplesAsDepthTwin(in candidate.Description, in stored))
            {
                if (selected.IsValid)
                {
                    fallback = "several";
                    return false;
                }

                selected = identifier;
            }
            else if (!candidate.Description.IsDepth)
            {
                twins.Add(identifier);
            }
        }

        if (!selected.IsValid)
        {
            fallback = "no-depth";
            return false;
        }

        var image = _slots[selected];
        if (SampleClearsDepthLocked(image) is not null)
        {
            // The next sample of the depth texture makes the HTILE clear that waits (MetalImageCache.SampledDepthClear.cs),
            // over this newer one. The shader leaves its value in a colour texture, which has no such clear.
            fallback = "htile-pending";
            return false;
        }

        DrainOverlappingDeferredRefreshesLocked(image);
        for (var index = 0; index < twins.Count && image.FillTwinReleases < MaxFillTwinReleases; index++)
        {
            if (_slots.TryGet(twins[index]) is { } twin && _transfer.SamplesAsDepthTwin(in image.Description, in twin.Description))
            {
                // The clear replaces every texel the twin holds: nothing of it is owed to guest memory.
                twin.ClearGpuModified();
                ReleaseImage(twins[index], MetalImageReleaseCause.SameAddressReplaced);
                image.FillTwinReleases++;
                _fillTwinReleases++;
            }
        }

        if (!TakeKernelWriteOwnershipLocked(selected, image))
        {
            fallback = "texture";
            return false;
        }

        var shape = image.Shape;
        var range = new SubresourceRange(0, 1, 0, shape.ArrayLength);
        _owner.ClearTextureDepthStencil(
            image.Texture, shape.PixelFormat, in range, shape.Width, shape.Height, depth, 0, clearDepth: true, clearStencil: false);
        CompleteKernelWriteLocked(image);
        image.NoteHoldsClear();
        fallback = null;
        return true;
    }

    // The depth format whose texels are this storage view's texels, bit for bit.
    private static GpuFormat? FillDepthFormat(in ImageRequest request) =>
        request.View.Format != request.Description.PixelFormat ? null : request.Description.PixelFormat switch
        {
            GpuFormat.R16Unorm => GpuFormat.D16Unorm,
            GpuFormat.R32Sfloat => GpuFormat.D32Sfloat,
            _ => null,
        };

    /// <summary>
    /// The clear depth that leaves in a depth texture of this format what storing these float bits in its colour twin
    /// leaves in the twin. Only a value the format holds exactly is taken: how a store rounds, clamps or keeps any other
    /// one is not something a clear has to repeat.
    /// </summary>
    internal static bool TryExactDepth(GpuFormat depthFormat, uint bits, out float depth)
    {
        depth = BitConverter.UInt32BitsToSingle(bits);
        if (bits != 0 && !(float.IsNormal(depth) && depth is > 0 and <= 1))
        {
            return false;
        }

        return depthFormat switch
        {
            GpuFormat.D16Unorm => (float)(Math.Round(depth * 65535.0) / 65535.0) == depth,
            GpuFormat.D32Sfloat => true,
            _ => false,
        };
    }
}
