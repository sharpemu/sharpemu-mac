// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

// One row of texels can be read as a 1D image and as a 2D image of height 1: the T# gives the image's type, the shader
// gives the view's, and the two need not agree. Metal has no 2D view of a 1D texture or the reverse, so the lookup
// released the cached image whenever the view's type changed and made one of the description's type again - which,
// when the description and the view disagree, does not serve the view either, so every lookup released and recreated
// it (a GPU-written one written back first, each dropped texture alive until its last submission finished). Upstream
// keeps an image of each type over the bytes, linked as dimension twins (7cf0ac568, GuestImageCache.Overlap.cs).
//
// Here the two are ordinary aliases over the same bytes, so SynchronizeAliases keeps them coherent as it does any
// pair: a GPU write through one leaves the other stale and the other is refreshed before it is next read, a CPU store
// marks both (each has its own page watch), and either is released alone. The link only remembers the pair; the
// lookup also finds the twin by its backing, so a twin left after its partner was released or evicted still serves.
// The two textures never copy into each other on the device: the copies MetalImageTransfer makes between aliases are
// blits and compute kernels of two-dimensional textures, so a twin's contents go through guest memory instead
// (TryPublishAliasOnDevice). A depth, block-compressed or multisampled image has no 1D texture and keeps the release.
//
// SHARPEMU_METAL_V2_DIMENSION_TWIN=0 releases and recreates the image on each change of view type again.
internal sealed partial class MetalImageCache
{
    private static readonly bool DimensionTwinsDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DIMENSION_TWIN") != "0";

    private long _dimensionTwinsCreated;
    private long _dimensionTwinsFound;

    /// <summary>Whether a 1D or 2D view of an image of the other type is served by a twin image (test hook; see above).</summary>
    internal bool DimensionTwins { get; set; } = DimensionTwinsDefault;

    /// <summary>Dimension twins made, and lookups an existing twin served, since the last read.</summary>
    public (long Created, long Found) TakeDimensionTwinCounters() =>
        (Interlocked.Exchange(ref _dimensionTwinsCreated, 0), Interlocked.Exchange(ref _dimensionTwinsFound, 0));

    // The guest type of an image that serves the view, for a 1D or 2D view of one flat row of single-sample texels a
    // 1D texture can hold; Color3D (no twin) for anything else.
    private static GuestImageType DimensionTwinType(in ImageDescription description, in ImageViewDescription view)
    {
        if (description.IsVolume || description.Extent.Height != 1 || description.Extent.Depth != 1 ||
            description.Samples != 1 || description.IsDepth || description.HasStencil || description.IsBlock)
        {
            return GuestImageType.Color3D;
        }

        return view.Type switch
        {
            GpuImageViewType.Type1D or GpuImageViewType.Type1DArray => GuestImageType.Color1D,
            GpuImageViewType.Type2D or GpuImageViewType.Type2DArray => GuestImageType.Color2D,
            _ => GuestImageType.Color3D,
        };
    }

    // A cached image with the request's backing in the other type, which serves the request's view. Linked to
    // `partner` when there is one. Caller holds the lock.
    private ResourceSlotIdentifier FindDimensionTwinLocked(
        in ImageQueryResults candidates, in ImageRequest request, MetalCachedImage? partner, bool exactFormat)
    {
        var type = DimensionTwinType(in request.Description, in request.View);
        if (!DimensionTwins || type == GuestImageType.Color3D)
        {
            return ResourceSlotIdentifier.Invalid;
        }

        var wanted = request.Description;
        wanted.Type = type;
        foreach (var candidate in candidates)
        {
            if (_slots.TryGet(candidate) is not { } twin || ReferenceEquals(twin, partner) ||
                twin.Description.Type != type || !twin.SupportsViewType(in request.View) ||
                !HasSameBacking(in twin.Description, in wanted, exactFormat))
            {
                continue;
            }

            if (partner is not null)
            {
                LinkDimensionTwins(partner, twin);
            }

            _dimensionTwinsFound++;
            return candidate;
        }

        return ResourceSlotIdentifier.Invalid;
    }

    // A twin beside `partner`, which the request's view type alone keeps from serving it: the partner's description in
    // the view's type, made as a new image of the request's role would be. Invalid when the pair is not one a twin can
    // serve; the caller then releases the partner as before. Caller holds the lock.
    private ResourceSlotIdentifier InsertDimensionTwinLocked(
        ResourceSlotIdentifier partnerIdentifier, in ImageRequest request, bool gpuContents)
    {
        var partner = _slots[partnerIdentifier];
        var type = DimensionTwinType(in partner.Description, in request.View);
        if (!DimensionTwins || type == GuestImageType.Color3D || type == partner.Description.Type ||
            DimensionTwinType(in request.Description, in request.View) != type)
        {
            return ResourceSlotIdentifier.Invalid;
        }

        var twinRequest = request;
        twinRequest.Description = partner.Description;
        twinRequest.Description.Type = type;
        var sampledOnly = request.Role == ImageRole.Texture;
        var twinIdentifier = InsertImage(
            twinRequest.Description, sampledOnly, request.Role,
            sampledOnly ? InsertFirstLevel(in twinRequest, gpuContents) : 0,
            lossyAllowed: sampledOnly && ViewKeepsLossy(in twinRequest));
        var twin = _slots[twinIdentifier];
        if (!twin.SupportsViewType(in request.View))
        {
            throw GpuFatal.Fatal(
                $"A dimension twin does not serve the view it was made for: view={request.View.Type} type={twin.Shape.TextureType} " +
                $"address=0x{twin.Description.Data.Address:X16}.");
        }

        // The partner may have been released by the insert's collection; a twin alone is still an image of its bytes.
        if (_slots.TryGet(partnerIdentifier) is { } live && ReferenceEquals(live, partner))
        {
            LinkDimensionTwins(partner, twin);
        }

        _dimensionTwinsCreated++;
        return twinIdentifier;
    }

    private static void LinkDimensionTwins(MetalCachedImage first, MetalCachedImage second)
    {
        UnlinkDimensionTwin(first);
        UnlinkDimensionTwin(second);
        first.DimensionTwin = second;
        second.DimensionTwin = first;
    }

    // Caller holds the lock; ReleaseImage calls it for every image it drops.
    private static void UnlinkDimensionTwin(MetalCachedImage image)
    {
        if (image.DimensionTwin is { } twin && ReferenceEquals(twin.DimensionTwin, image))
        {
            twin.DimensionTwin = null;
        }

        image.DimensionTwin = null;
    }
}
