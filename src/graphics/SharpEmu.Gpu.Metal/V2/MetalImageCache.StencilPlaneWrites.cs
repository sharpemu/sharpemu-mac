// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// GPU and command-processor writes into a depth image's stencil plane. Upstream keeps the plane as its own record in the
// page index (GuestImageCache.AssociateStencilRange), so a write finds it like any image: InvalidateMemoryFromGpu, called
// before the write is recorded, publishes the plane's pending stencil first (PublishPartlyWrittenImages ->
// TryDownloadStencilToBuffer), then takes the record's GPU ownership away and marks it buffer-modified, and the next bind
// that uses stencil uploads the plane again (RefreshStencilPlane). Metal keeps the plane inside the depth texture and the
// page index holds the depth plane only, so the write reaches the depth image through _stencilOwners here: a stencil the
// image still owes guest memory goes out before the write is recorded (no writeback can land over the write afterwards),
// and the plane in the texture is marked stale (StencilPlaneStale: the writebacks leave it, and the next bind that claims
// it reloads it from guest memory, SynchronizeStencilPlanes).
internal sealed partial class MetalImageCache
{
    private readonly record struct StencilPlaneSpan(ulong Begin, ulong End);

    // The planes of _stencilOwners, replaced whole under the lock whenever an owner or its plane changes, so the GPU-write
    // paths test them without the lock (most writes are nowhere near a stencil plane).
    private StencilPlaneSpan[] _stencilPlaneSpans = [];

    private long _stencilPlaneWritePublishes;
    private long _stencilPlanesOverwritten;
    private long _stencilPlaneWritesUnordered;
    private long _stencilPlaneWritePublishesFailed;

    /// <summary>Depth images whose pending stencil went out because a GPU or CP write into the plane was about to be recorded.</summary>
    public long TakeStencilPlaneWritePublishes() => Interlocked.Exchange(ref _stencilPlaneWritePublishes, 0);

    /// <summary>Stencil planes a GPU or CP write made stale in their depth texture (reloaded at the next stencil bind).</summary>
    public long TakeStencilPlanesOverwritten() => Interlocked.Exchange(ref _stencilPlanesOverwritten, 0);

    /// <summary>
    /// Writes into a plane whose depth image still owed it once the write was recorded (a write path that did not call
    /// <see cref="PublishUnderGpuWrite"/> first): the pending stencil is dropped there.
    /// </summary>
    public long TakeStencilPlaneWritesUnordered() => Interlocked.Exchange(ref _stencilPlaneWritesUnordered, 0);

    /// <summary>Pending stencil planes a write could not publish first (the writeback recorded nothing); dropped.</summary>
    public long TakeStencilPlaneWritePublishesFailed() => Interlocked.Exchange(ref _stencilPlaneWritePublishesFailed, 0);

    private long _stencilPlaneCpuStoresOverOwed;

    /// <summary>CPU stores into a plane whose depth image still owed it when they landed: that stencil is dropped.</summary>
    public long TakeStencilPlaneCpuStoresOverOwed() => Interlocked.Exchange(ref _stencilPlaneCpuStoresOverOwed, 0);

    // Caller holds the lock.
    private void RebuildStencilPlaneSpansLocked()
    {
        var spans = new List<StencilPlaneSpan>(_stencilOwners.Count);
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is { } depth && depth.Description.HasStencil &&
                IsValidRange(depth.Description.Stencil.Address, depth.Description.Stencil.Size))
            {
                spans.Add(new StencilPlaneSpan(depth.Description.Stencil.Address, depth.Description.Stencil.End));
            }
        }

        Volatile.Write(ref _stencilPlaneSpans, spans.ToArray());
    }

    // Lock-free; the range is valid. A plane added after this answer is added by a bind on the submission thread, which is
    // the thread that records the write.
    private bool MayHaveStencilPlane(ulong address, ulong size)
    {
        var spans = Volatile.Read(ref _stencilPlaneSpans);
        var end = address + size;
        foreach (var span in spans)
        {
            if (span.Begin < end && address < span.End)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Lock-free: whether a depth image's stencil plane may cover part of the range.</summary>
    public bool MayHaveStencilPlaneUnder(ulong address, ulong size) =>
        IsValidRange(address, size) && MayHaveStencilPlane(address, size);

    // Before a bind takes the lock. A command-processor store that the CPU makes when its submission completes
    // (RecordCommandProcessorWrite's completion path) made the images and stencil planes under it stale when it was
    // recorded (InvalidateMemoryFromGpu, PublishUnderGpuWrite), so this bind may reload the image from guest
    // memory, and on the PS5 the store lands before any later packet of its stream reads the bytes. The reload has to read
    // the store, so it waits for that completion here, outside the lock the completion's InvalidateMemory takes. Upstream
    // makes the store on the CPU at the packet, before the bind (GpuCommandInterpreter.WriteBytes); a GPU-copied store is
    // ordered by the stream and LandHeldCopies instead.
    // The same before a transfer, a flip or a resolve that refreshes the image by its identifier, outside the lock: a
    // copy source or destination, a display surface, the target of a resolve or a depth copy.
    /// <summary>
    /// Stores queued for a completion to land and not landed yet (the host counts them, MetalRenderHost.OweCompletionStore;
    /// MetalImageCache.CompletionStores.cs): a field, so an acquire with none pending pays one read.
    /// </summary>
    internal int PendingCompletionStores;

    private void LandCompletionStoresUnder(ResourceSlotIdentifier imageIdentifier)
    {
        if (Volatile.Read(ref PendingCompletionStores) != 0 && TryGetImage(imageIdentifier, out var image))
        {
            LandCompletionStoresUnder(in image.Description);
        }
    }

    private void LandCompletionStoresUnder(in ImageDescription description)
    {
        if (Volatile.Read(ref PendingCompletionStores) == 0)
        {
            return;
        }

        if (IsValidRange(description.Data.Address, description.Data.Size))
        {
            _owner.LandCompletionStores(description.Data.Address, description.Data.Size);
        }

        if (description.HasStencil && IsValidRange(description.Stencil.Address, description.Stencil.Size))
        {
            _owner.LandCompletionStores(description.Stencil.Address, description.Stencil.Size);
        }
    }

    /// <summary>
    /// Called before a GPU or command-processor write into the range is recorded (a fill, a copy or DMA destination, a
    /// WRITE_DATA, a report): what the host still owes guest memory under the write goes out now, ahead of the write in
    /// the stream, so it cannot land over the write later. That is the HTile words of depth a pass rendered (generated
    /// from the depth texture, MetalImageCache.Htile.cs; upstream publishes them ahead of a raw write,
    /// GuestImageCache.PublishImagesUnderRawWrite), the stencil a pass wrote into a plane, whose texture then goes
    /// stale, and the pixels of an image that will give up its whole texture to the write (it cannot keep the rest of it
    /// and go stale over the written bytes alone, InvalidateImagesUnderGpuWriteLocked). Off a stale HTile, a plane and
    /// every image's pages and HTile this is four lock-free tests.
    /// </summary>
    public void PublishUnderGpuWrite(ulong address, ulong size) => PublishUnderGpuWrite(address, size, imagePixels: true);

    // imagePixels: false leaves the images' own pixels to a caller that writes every image back whole.
    private void PublishUnderGpuWrite(ulong address, ulong size, bool imagePixels)
    {
        // On the PS5 the DB wrote the words while the pass ran, and the write lands over them. Left stale, they would be
        // generated at the next read, over the write that has landed by then.
        PublishStaleHtiles(address, size);
        if (!IsValidRange(address, size))
        {
            return;
        }

        var planes = MayHaveStencilPlane(address, size);
        var images = imagePixels && _pageOwners.MayHaveOwners(address, size);
        var htile = MayHaveHtile(address, size);
        if (!planes && !images && !htile)
        {
            return;
        }

        using var held = _lock.Hold();
        if (htile)
        {
            EndHtileFillsLocked(address, size);
        }

        if (planes)
        {
            PublishStencilPlanesLocked(address, size, written: true, MetalWritebackCause.GuestCopy, replaced: true);
        }

        if (images)
        {
            foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
            {
                if (_slots.TryGet(imageIdentifier) is { IsGpuModified: true } image &&
                    !ReplacesWholeImage(image, address, size) && !KeepsGpuOwnershipOverGpuWrite(image, address, size))
                {
                    // The write stores every byte of its range: the block rows it cuts go out, not the image.
                    var (start, end) = image.OverlapWithin(address, size);
                    if (TryGiveUpReplacedRun(image, start, end, start, end, MetalWritebackCause.GuestCopy))
                    {
                        continue;
                    }

                    // A writeback that records nothing is counted and warned; the write then drops those pixels.
                    _ = WriteBackToGuest(image, MetalWritebackCause.GuestCopy);
                }
            }
        }
    }

    // A write of every byte the image holds leaves none of its pixels to publish.
    private static bool ReplacesWholeImage(MetalCachedImage image, ulong address, ulong size)
    {
        ref readonly var description = ref image.Description;
        return !description.HasStencil && address <= description.Data.Address &&
            description.Data.Size <= size && description.Data.Address - address <= size - description.Data.Size;
    }

    // The stencil planes under an access of the range: a plane whose depth image owes guest memory its stencil (a pass
    // claimed and wrote it, nothing published it since) goes out now. As upstream, a write that stores every byte of its
    // range (replaced) publishes only a plane it covers in part and drops one it covers whole; a written binding, which
    // need not write every byte it names, publishes either way (FlushGpuWrites). A written access then marks the plane stale.
    // True when a plane was published. Caller holds the lock.
    private bool PublishStencilPlanesLocked(
        ulong address, ulong size, bool written, MetalWritebackCause cause, bool replaced = false)
    {
        var published = false;
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is not { } depth || !depth.Description.HasStencil ||
                !GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, address, size))
            {
                continue;
            }

            if (replaced && OwesStencilPlane(depth) && ReplacesStencilPlane(depth, address, size))
            {
                // Every byte of the plane is stored next (a fill clears it): the pending stencil is gone either way.
                Interlocked.Increment(ref _replacedPlanes);
            }
            else if (OwesStencilPlane(depth))
            {
                if (TryPublishStencilPlaneAloneLocked(depth, written, cause))
                {
                    // The depth plane stays owed by the texture; the stencil is guest memory's from here (stale below).
                    published = true;
                    Interlocked.Increment(ref _stencilPlaneWritePublishes);
                }
                else if (WriteBackToGuest(depth, cause) == MetalWritebackOutcome.Failed)
                {
                    // Nothing was recorded (warned and counted inside): the stencil the pass wrote is only in the texture. A
                    // read leaves it there; a write is about to replace guest memory under it, and upstream drops a record
                    // it cannot copy the same way (PublishPartlyWrittenImages: "contents that cannot be copied are lost").
                    if (written)
                    {
                        Interlocked.Increment(ref _stencilPlaneWritePublishesFailed);
                    }
                }
                else
                {
                    published = true;
                    if (written)
                    {
                        Interlocked.Increment(ref _stencilPlaneWritePublishes);
                    }
                }
            }

            if (written)
            {
                MarkStencilPlaneOverwrittenLocked(depth);
            }
        }

        return published;
    }

    // After a GPU or CP write into the range was recorded (InvalidateMemoryFromGpu). Every write path publishes the planes
    // under it before it records the write; one that still finds a plane owed lost the ordering, and publishing it now
    // would land over the write, so the pending stencil is dropped there, loudly. Caller holds the lock.
    private void NoteStencilPlanesWrittenLocked(ulong address, ulong size)
    {
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is not { } depth || !depth.Description.HasStencil ||
                !GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, address, size))
            {
                continue;
            }

            if (OwesStencilPlane(depth))
            {
                Interlocked.Increment(ref _stencilPlaneWritesUnordered);
                MetalV2Diagnostics.WarnOnce(
                    "stencil-plane-write-unordered",
                    "A GPU write into a stencil plane was recorded before the plane's pending stencil was published; the " +
                    $"pending stencil is dropped there: write=0x{address:X16}+0x{size:X} " +
                    $"plane=0x{depth.Description.Stencil.Address:X16}+0x{depth.Description.Stencil.Size:X}.");
            }

            MarkStencilPlaneOverwrittenLocked(depth);
        }
    }

    // A store the CPU makes into the range: a command-processor write landed by its completion (its publish was recorded
    // with the write, PublishUnderGpuWrite), a posted or host store, a guest store. Upstream's plane record is
    // an image like any other there (InvalidateAliases -> InvalidateCpuWrite: CPU-dirty, GPU ownership dropped), so the next
    // stencil bind uploads the plane: here the plane goes stale. A plane still owed at that point (a stencil pass recorded
    // after the write, before its completion; a guest store whose publish fell back) loses that stencil, as upstream's
    // record does; counted. Caller holds the lock.
    private void NoteStencilPlanesCpuWrittenLocked(ulong address, ulong size)
    {
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is not { } depth || !depth.Description.HasStencil ||
                !GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, address, size))
            {
                continue;
            }

            if (OwesStencilPlane(depth))
            {
                Interlocked.Increment(ref _stencilPlaneCpuStoresOverOwed);
            }

            MarkStencilPlaneOverwrittenLocked(depth);
        }
    }

    // A bind that uses stencil claims its plane. Upstream has one record per plane, which AssociateStencilRange
    // re-associates with whichever depth image binds it, so only the last binder's stencil is ever owed and the next bind
    // sees it. Metal keeps the plane in each depth texture: another depth image whose plane covers the same bytes and that
    // still holds it claimed (it bound with stencil after this image last did) publishes what it owes now, ahead of this
    // bind and of any later write, and goes stale (it reloads at its own next stencil bind); this image then reloads its
    // plane from guest memory (SynchronizeStencilPlanes, StencilPlaneStale). So two images never owe the same bytes, and
    // a writeback cannot put an older pass's stencil over a newer one's. Caller holds the lock.
    private void ClaimSharedStencilPlaneLocked(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image)
    {
        if (Volatile.Read(ref _stencilPlaneSpans).Length < 2)
        {
            return;
        }

        var stencil = image.Description.Stencil;
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (ownerIdentifier == imageIdentifier || _slots.TryGet(ownerIdentifier) is not { } other ||
                !other.Description.HasStencil || other.StencilPlaneStale || other.StencilPlaneUnclaimed ||
                !GuestRangeOverlap.Bytes(other.Description.Stencil.Address, other.Description.Stencil.Size, stencil.Address, stencil.Size))
            {
                continue;
            }

            if (other.IsGpuModified && WriteBackToGuest(other, MetalWritebackCause.ImageOverlap) != MetalWritebackOutcome.Failed)
            {
                _stencilPlanePublishes++;
            }

            other.StencilPlaneStale = true;
            image.StencilPlaneStale = true;
            _sharedStencilPlaneClaims++;
        }
    }

    private long _sharedStencilPlaneClaims;

    /// <summary>Stencil binds that took a plane over from another depth image over the same bytes (both reload it).</summary>
    public long TakeSharedStencilPlaneClaims()
    {
        using var held = _lock.Hold();
        var claims = _sharedStencilPlaneClaims;
        _sharedStencilPlaneClaims = 0;
        return claims;
    }

    // The guest unmapped the range. Upstream's Unregister drops the plane's record there with its GPU ownership, unpublished;
    // the depth image's own record stays. Here the plane goes stale: no writeback carries it into whatever is mapped there
    // next, and the next stencil bind reloads it from that memory. A depth plane outside the range is still owed. Caller
    // holds the lock.
    private void ForgetStencilPlanesLocked(ulong address, ulong size)
    {
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is { } depth && depth.Description.HasStencil &&
                GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, address, size))
            {
                depth.StencilPlaneStale = true;
            }
        }
    }

    // Whether a depth image owes guest memory the stencil of a plane over the range. Caller holds the lock.
    private bool OwesStencilPlaneInRangeLocked(ulong address, ulong size)
    {
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is { } depth && depth.Description.HasStencil && OwesStencilPlane(depth) &&
                GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, address, size))
            {
                return true;
            }
        }

        return false;
    }

    // The texture holds stencil the guest wrote over since; a depth plane still owed stays owed.
    private static bool OwesStencilPlane(MetalCachedImage depth) =>
        depth.IsGpuModified && !depth.StencilPlaneStale && !depth.StencilPlaneUnclaimed;

    private void MarkStencilPlaneOverwrittenLocked(MetalCachedImage depth)
    {
        if (!depth.StencilPlaneStale)
        {
            depth.StencilPlaneStale = true;
            Interlocked.Increment(ref _stencilPlanesOverwritten);
        }
    }
}
