// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// A depth-stencil surface bound for its stencil alone. The DB reads the depth plane only with a depth or bounds test and
// writes it only on a depth write or clear, so a bind that does none of these has no use for a depth plane guest memory
// has newer bytes of: the plane stays stale in the texture, and the image stays CPU-dirty for it. Ghost of Tsushima ends
// each frame with two 3840x2160 passes that only test and write stencil, over memory whose depth was written at 1920x2160:
// the whole surface came in for them (32 MiB of depth), and went out again at the next frame's first use of that memory.
//
// Such a bind leaves the depth bytes to whoever holds them: another image over them keeps what it owes, and this one is
// GPU-written and owes guest memory its stencil plane alone (MetalCachedImage.OwesStencilAlone), whether its depth plane is
// stale or not. So its writeback carries the stencil alone, and whatever needs the depth plane next - a depth test, a
// sample, a copy, the HTILE words - goes through SynchronizeAliases and RefreshFromGuest as for any CPU-dirty image, which
// bring the depth plane in beside the stencil the texture holds.
internal sealed partial class MetalImageCache
{
    /// <summary>
    /// SHARPEMU_METAL_V2_DEPTH_PLANE_IDLE=0 brings the depth plane in for a bind that uses only the stencil, and writes both
    /// planes back after it, as before. Tests switch it.
    /// </summary>
    internal bool DepthPlaneIdle { get; set; } = DepthPlaneIdleDefault;

    private static readonly bool DepthPlaneIdleDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DEPTH_PLANE_IDLE") != "0";

    private long _depthPlanesLeftStale;
    private long _depthPlanesLoadedAlone;
    private long _stencilAloneWritebacks;
    private long _stencilReadsAlone;

    /// <summary>
    /// The 2 s line's field: binds that left a stale depth plane, those of them that only read the stencil, planes loaded
    /// after all, stencil-only writebacks.
    /// </summary>
    public string TakeDepthPlaneIdleCounters() =>
        $" depth_idle=[left:{Interlocked.Exchange(ref _depthPlanesLeftStale, 0)},read:{Interlocked.Exchange(ref _stencilReadsAlone, 0)}," +
        $"loaded:{Interlocked.Exchange(ref _depthPlanesLoadedAlone, 0)},wb:{Interlocked.Exchange(ref _stencilAloneWritebacks, 0)}]";

    internal (long Left, long Loaded, long Writebacks) DepthPlaneIdleForTest =>
        (Interlocked.Read(ref _depthPlanesLeftStale), Interlocked.Read(ref _depthPlanesLoadedAlone),
            Interlocked.Read(ref _stencilAloneWritebacks));

    private bool CanOweStencilAlone(MetalCachedImage image) =>
        DepthPlaneIdle && StencilPlaneMovesAlone(image) && image.Description.TransferLayers == 1 &&
        image.Description.Data.Size <= TransferPieceBytes;

    // The depth bytes of a GPU-written image went to another image on the device, which owns them from here. The stencil its
    // passes wrote is still in its texture only. Caller holds the lock.
    private void GiveUpDepthPlaneLocked(MetalCachedImage image)
    {
        if (OwesStencilPlane(image) && CanOweStencilAlone(image))
        {
            image.GiveUpDepthPlane();
        }
        else
        {
            image.ClearGpuModified();
        }
    }

    // Whether the stale depth plane of an image comes from another image and not from guest memory. A copy of it on the device
    // makes the image current and brings no stencil, so a stale stencil cannot wait for one reload of both. Caller holds the
    // lock.
    private bool TakesDepthFromAnotherImageLocked(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image)
    {
        if (!image.IsCpuDirty || !CanOweStencilAlone(image))
        {
            return false;
        }

        foreach (var otherIdentifier in FindImagesInRange(image.Description.Data.Address, image.Description.Data.Size, pageOverlap: false))
        {
            if (otherIdentifier != imageIdentifier && _slots.TryGet(otherIdentifier) is { IsGpuModified: true, OwesStencilAlone: false })
            {
                return true;
            }
        }

        return false;
    }

    // A bind of the stencil plane alone: the stencil is brought up to date, and the depth bytes stay with whoever holds them,
    // stale in this texture or not. False leaves the bind to the whole sync and refresh. Caller holds the lock.
    private bool TryAcquireStencilAlone(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, bool writes)
    {
        if (!CanOweStencilAlone(image) || (image.IsGpuModified && !image.OwesStencilAlone))
        {
            return false;
        }

        SynchronizeStencilPlanes(imageIdentifier, image, takesGpuOwnership: writes);
        return !image.IsCpuDirty || TryLeaveDepthPlaneStale(image, writes);
    }

    // A sampled binding of the stencil plane (a stencil twin, MetalImageCache.StencilTwin.cs) needs nothing other images hold of
    // the depth plane. Bringing that in made this image one more holder of both planes, and each later read of the depth
    // through its R32 image copied it back: Ghost of Tsushima stores its depth and stencil in one dispatch and reads both in
    // the next two, which took three copies of a 1920x2160 plane that never changed in between. False leaves the binding to
    // the whole sync and refresh. Caller holds the lock.
    private bool TrySampleStencilAlone(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, in ImageRequest request)
    {
        if (request.Role != ImageRole.Texture || request.View.Format != GpuFormat.R8Uint ||
            !TryAcquireStencilAlone(imageIdentifier, image, writes: false))
        {
            return false;
        }

        if (image.IsCpuDirty)
        {
            Interlocked.Increment(ref _stencilReadsAlone);
        }

        return true;
    }

    // The part of TryAcquireStencilAlone for an image guest memory or another image has newer bytes of: the texture holds the
    // newest stencil afterwards, and its depth plane stays stale.
    private bool TryLeaveDepthPlaneStale(MetalCachedImage image, bool writes)
    {
        if (image.PendingStencilSource is { } source)
        {
            // Left by SynchronizeStencilPlanes for after the reload of the depth plane, which is not coming.
            if (!ReferenceEquals(_slots.TryGet(image.PendingStencilSourceSlot), source) ||
                !TryCopyStencilOnDevice(image, source, pending: true, leavesDepthStale: true))
            {
                return false;
            }

            image.PendingStencilSource = null;
        }
        else if (!image.IsGpuModified)
        {
            // The stencil the texture holds may be as old as its depth. A bind that writes none of it leaves nothing that
            // says it was loaded, and each one after it would load it again.
            if (!writes || !TryReloadStencilPlaneAloneLocked(image, leavesDepthStale: true))
            {
                return false;
            }
        }

        Interlocked.Increment(ref _depthPlanesLeftStale);
        return true;
    }

    // The depth plane of an image that owes its stencil alone, loaded from guest memory beside the stencil the texture holds,
    // which stays owed. False leaves it to the ordinary refresh. Caller holds the lock.
    private bool TryLoadDepthPlaneAlone(MetalCachedImage image)
    {
        if (!image.OwesStencilAlone || !image.IsCpuDirty)
        {
            return false;
        }

        ref readonly var description = ref image.Description;
        NoteUploadFromGuest(description.Data.Address, description.Data.Size);
        _owner.LandHeldCopies(description.Data.Address, description.Data.Size);
        var source = description.Data.Size <= TransferPieceBytes
            ? ResolveUploadSource(description.Data.Address, description.Data.Size)
            : default;
        if (!source.IsValid || source.Size < description.Data.Size)
        {
            return false;
        }

        EnsureSparseBacked(image);
        var context = _owner.BeginTransfer(MetalTransferCause.Upload, image.Texture);
        if (!EncodeUpload(
                context, in description, ResidentRange(image), source, default, image.Texture, 0, description.Data.Size))
        {
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("depth-plane-in", in description));
        }

        _uploadCauses[(int)image.DirtyCause]++;
        TraceTransfer("depth-in", image, 0, description.Data.Size, $"cause={image.DirtyCause}");
        image.RefreshComplete();
        Interlocked.Increment(ref _uploads);
        Interlocked.Increment(ref _depthPlanesLoadedAlone);
        return true;
    }

    // The writeback of an image that owes its stencil alone. False leaves it to the whole writeback, which loads a stale
    // depth plane first (RefreshBeforeWriteback). Caller holds the lock.
    private bool TryWriteBackStencilAlone(MetalCachedImage image, MetalWritebackCause cause)
    {
        if (!image.OwesStencilAlone)
        {
            return false;
        }

        // A plane another image took over is that image's to publish; one left to the guest is the guest's.
        if (!image.StencilPlaneStale && !image.StencilPlaneUnclaimed)
        {
            if (!TryPublishStencilPlaneAloneLocked(image, written: true, cause))
            {
                return false;
            }

            _writebackCauses[(int)cause]++;
            Interlocked.Increment(ref _writebacks);
        }

        image.ClearGpuModified();
        Interlocked.Increment(ref _stencilAloneWritebacks);
        return true;
    }
}
