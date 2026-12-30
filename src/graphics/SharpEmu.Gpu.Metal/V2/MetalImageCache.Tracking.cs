// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

// Registration in the page owner index, page watches, CPU-write invalidation,
// eviction under memory pressure, and the surface metadata (DCC and HTile) state.
internal sealed partial class MetalImageCache
{
    private void AddToIndex(ResourceSlotIdentifier imageIdentifier)
    {
        var image = _slots[imageIdentifier];
        if (image.Registered)
        {
            return;
        }

        if (!MetalImagePageOwners.TryGetPageRange(
                image.Description.Data.Address, image.Description.Data.Size, out _, out _))
        {
            throw GpuFatal.Fatal(
                $"The image registration is outside the guest address space: address=0x{image.Description.Data.Address:X16} " +
                $"size=0x{image.Description.Data.Size:X}.");
        }

        // Counted before anything can find the image or arm its watch: a CPU write that
        // reads no owner without the lock must never have an image over its bytes.
        _pageOwners.Add(image.Description.Data.Address, image.Description.Data.Size, imageIdentifier);
        // Chunks another texture holds the guest copy of are no longer that texture's alone.
        SingleCopy?.OnImageRegistered(image.Description.Data.Address, image.Description.Data.Size);
        if (image.Description.HasStencil)
        {
            _stencilOwners.Add(imageIdentifier);
            _stencilOwnersVersion++;
            RebuildStencilPlaneSpansLocked();
        }

        image.Registered = true;
        image.CountedBytes = image.AllocatedBytes;
        _totalUsedMemory += image.CountedBytes;
    }

    // The image's texture was replaced (window view promoted, usage widened): the total follows
    // the new texture's real size. Caller holds the lock.
    private void RecountAllocatedLocked(MetalCachedImage image)
    {
        image.AllocatedBytes = TextureAllocatedBytes(image);
        if (!image.Registered)
        {
            return;
        }

        _totalUsedMemory -= Math.Min(image.CountedBytes, _totalUsedMemory);
        image.CountedBytes = image.AllocatedBytes;
        _totalUsedMemory += image.CountedBytes;
    }

    private void RemoveFromIndex(ResourceSlotIdentifier imageIdentifier)
    {
        var image = _slots.TryGet(imageIdentifier);
        if (image is null || !image.Registered)
        {
            return;
        }

        // The watch goes first and the count last, once no lookup can find the image.
        UnwatchImage(imageIdentifier);
        _pageOwners.Remove(image.Description.Data.Address, image.Description.Data.Size, imageIdentifier);
        if (_stencilOwners.Remove(imageIdentifier))
        {
            _stencilOwnersVersion++;
            RebuildStencilPlaneSpansLocked();
        }

        _totalUsedMemory -= Math.Min(image.CountedBytes, _totalUsedMemory);
        image.CountedBytes = 0;
        image.Registered = false;
    }

    // Publishes a GPU-written image back into guest memory, then drops it. Guest
    // memory is the single source of truth, so nothing is lost by dropping a texture.
    private void ReleaseImage(ResourceSlotIdentifier imageIdentifier, MetalImageReleaseCause cause)
    {
        _releaseCauses[(int)cause]++;
        if (_slots.TryGet(imageIdentifier) is not { } image)
        {
            return;
        }

        if (TracedImageAddress != 0 && image.Description.Data.Address == TracedImageAddress)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] release 0x{image.Description.Data.Address:X} cause={cause} gpuModified={image.IsGpuModified} " +
                $"cpuDirty={image.IsCpuDirty} tex=0x{image.Texture:X} slot={imageIdentifier.Index}{Environment.NewLine}{Environment.StackTrace}");
        }

        NoteImageSetChanged(image.Description.Data);
        NoteReleasedForTelemetry(image, cause);
        // Chunks whose guest copy the texture holds get their bytes back before it goes.
        SingleCopy?.OnImageReleased(image, cause);

        ForgetDeferredRefreshesLocked(image);

        if (image.IsWindowLinearView)
        {
            Interlocked.Decrement(ref _linearViews);
        }

        if (image.IsGpuModified)
        {
            WriteBackToGuest(image, MetalWritebackCause.Release);
            // The retile reads the texture in the command buffer being recorded: the texture
            // outlives that submission whatever bound it last.
            image.NoteUse(_owner.CurrentSerial);
        }

        NoteRefusedEnded(image, released: true);

        if (image.Description.HasMetadata)
        {
            var metadataAddress = image.Description.Metadata.Range.Address;
            // A written HTILE outlives the image released over it: transient memory reuse
            // releases an older depth image that shares the HTILE of the one in use, and that one
            // registering again must not start cleared - the frame after Black Myth: Wukong moved
            // its material depth lost every Nanite material this way.
            if (_surfaceMetadata.TryGetValue(metadataAddress, out var released) &&
                released.Kind == SurfaceMetadataKind.HTile && (released.ClearMask == 0 || released.StoredMask != 0))
            {
                NoteUnregisteredHtileStoreLocked(metadataAddress);
            }

            if (released is { Kind: SurfaceMetadataKind.HTile } && cause != MetalImageReleaseCause.Unmapped)
            {
                ReleaseHtileLocked(metadataAddress, released);
            }

            _surfaceMetadata.Remove(metadataAddress);
        }

        ForgetImageBookkeepingLocked(imageIdentifier, image);
        NoteDroppedLocked(image, cause);
        RemoveFromIndex(imageIdentifier);
        _slots.Erase(imageIdentifier);
        RetireImage(image);
        image.Epochs = null;
        Epochs.NoteBindingChanged();
    }

    // What the cache keeps about an image outside its slot: claims on its DCC slices, clears
    // deferred for it, and a pending linear publication. Keyed by the slot identifier, they
    // would otherwise outlive it until the metadata happened to be rewritten.
    private void ForgetImageBookkeepingLocked(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image)
    {
        _unpublishedLinearWrites.Remove(image);
        ForgetDccRunMarkersLocked(imageIdentifier, 0, ulong.MaxValue);
        if (_materializedDccSlices.Count != 0)
        {
            var removed = _materializedDccSlices.RemoveWhere(entry =>
            {
                if (entry.Image != imageIdentifier)
                {
                    return false;
                }

                UnindexDccClaim(entry.Address);
                UnstandDccClaimLocked(entry.Image, entry.Address);
                _coloredDccClears.Remove((entry.Image, entry.Address));
                return true;
            });
            if (removed != 0)
            {
                Epochs.NoteDccChanged();
            }
        }

        if (_deferredDccSlices.Count != 0)
        {
            List<(ResourceSlotIdentifier, ulong)>? stale = null;
            foreach (var key in _deferredDccSlices.Keys)
            {
                if (key.Image == imageIdentifier)
                {
                    (stale ??= []).Add(key);
                }
            }

            if (stale is not null)
            {
                foreach (var key in stale)
                {
                    _deferredDccSlices.Remove(key);
                }

                Epochs.NoteDccChanged();
            }
        }
    }

    // A command buffer names a texture through an argument buffer, which holds a
    // gpuResourceID that Metal does not retain: releasing the texture while a
    // recorded-but-unfinished submission still names it leaves the GPU driver
    // messaging freed memory. So an evicted image's Metal objects wait for the
    // submission that last bound them, and the slot is free either way.
    private void RetireImage(MetalCachedImage image)
    {
        if (image.LastUseSerial <= _owner.CompletedSerial)
        {
            image.Dispose();
            return;
        }

        _retiring.Add((image.LastUseSerial, image));
    }

    // Drops the Metal objects of every evicted image the GPU has finished with.
    private void DrainRetiredImages()
    {
        if (_retiring.Count == 0)
        {
            return;
        }

        var completed = _owner.CompletedSerial;
        var kept = 0;
        for (var index = 0; index < _retiring.Count; index++)
        {
            var entry = _retiring[index];
            if (entry.Serial <= completed)
            {
                entry.Image.Dispose();
                continue;
            }

            _retiring[kept++] = entry;
        }

        _retiring.RemoveRange(kept, _retiring.Count - kept);
    }

    private void WatchImage(ResourceSlotIdentifier imageIdentifier) => WatchImageLocked(_slots[imageIdentifier]);

    private void WatchImageLocked(MetalCachedImage image)
    {
        // A window view reads guest memory in place: a store to it needs no notice.
        if (_watchingStopped || !image.Registered || image.IsWindowLinearView ||
            ImageDescription.IsEmptyRange(image.Description.Data))
        {
            return;
        }

        // The bytes the texture's levels read: the whole image, or for a texture held from
        // its BASE_LEVEL only the coarser levels', so the guest reusing the finer levels'
        // pages costs this image nothing.
        var begin = image.Description.Data.Address + image.ResidentStart;
        var end = image.Description.Data.Address + image.ResidentEnd;
        if (image.UnwatchedLayers is { Any: true } unwatched)
        {
            WatchLayersLocked(image, unwatched);
        }

        if (begin == image.WatchBegin && end == image.WatchEnd)
        {
            return;
        }

        if (image.IsWatched)
        {
            UnwatchImageLocked(image);
        }

        // A CPU store while nothing watched went unseen: only guest memory has it, whatever was noise there before.
        image.ForgetNoise(0, ulong.MaxValue);
        image.WatchBegin = begin;
        image.WatchEnd = end;
        _pages.AddWatch(begin, end - begin, blockReads: false);
    }

    private void UnwatchImage(ResourceSlotIdentifier imageIdentifier)
    {
        if (_slots.TryGet(imageIdentifier) is { } image)
        {
            UnwatchImageLocked(image);
        }
    }

    private void UnwatchImageLocked(MetalCachedImage image)
    {
        if (!image.IsWatched)
        {
            return;
        }

        var address = image.WatchBegin;
        var size = image.WatchEnd - image.WatchBegin;
        image.WatchBegin = 0;
        image.WatchEnd = 0;
        if (image.UnwatchedLayers is { Any: true } unwatched)
        {
            UnwatchRemainingLayersLocked(image, unwatched);
        }
        else if (size != 0)
        {
            _pages.RemoveWatch(address, size, blockReads: false);
        }
    }

    // The owners in one owner list that the range overlaps and this query has not seen yet.
    private void CollectOwners(List<ResourceSlotIdentifier>? owners, ulong address, ulong size, bool pageOverlap, uint queryEpoch,
        ref ImageQueryResults result)
    {
        if (owners is null)
        {
            return;
        }

        for (var index = 0; index < owners.Count; index++)
        {
            var imageIdentifier = owners[index];
            var image = _slots.TryGet(imageIdentifier);
            if (image is null || image.QueryEpoch == queryEpoch)
            {
                continue;
            }

            image.QueryEpoch = queryEpoch;
            if (image.Overlaps(address, size, pageOverlap))
            {
                result.Add(imageIdentifier);
            }
        }
    }

    // Caller holds the lock; the query epoch marks each image at most once.
    private ImageQueryResults FindImagesInRange(ulong address, ulong size, bool pageOverlap)
    {
        var result = new ImageQueryResults();
        if (!MetalImagePageOwners.TryGetPageRange(address, size, out var first, out var lastExclusive))
        {
            return result;
        }

        var queryEpoch = ++_queryEpoch;
        if (queryEpoch == 0)
        {
            _slots.ForEach(static (_, image) => image.QueryEpoch = 0);
            queryEpoch = ++_queryEpoch;
        }

        for (var page = first; page < lastExclusive; page++)
        {
            CollectOwners(_pageOwners.Find(page), address, size, pageOverlap, queryEpoch, ref result);
            var fine = _pageOwners.FineMask(page);
            if (fine != 0)
            {
                // Only the fine pages of this owner page that the range covers and that list an owner.
                var bits = fine & MetalImagePageOwners.FineBitsCovered(page, address, size);
                var firstFine = page << (MetalImagePageOwners.PageBits - MetalImagePageOwners.FinePageBits);
                while (bits != 0)
                {
                    var index = System.Numerics.BitOperations.TrailingZeroCount(bits);
                    bits &= bits - 1;
                    CollectOwners(_pageOwners.FindFine(firstFine + (ulong)index), address, size, pageOverlap, queryEpoch, ref result);
                }
            }
        }

        return result;
    }

    // A CPU write on the faulting thread. Most writes (command building, labels)
    // touch no image page, and the live-owner counts answer those without the lock.
    bool IGuestImageStore.MarkCpuWrite(ulong address, ulong size) => MarkCpuWrite(address, size, publish: true);

    bool IGuestImageStore.MarkMapped(ulong address, ulong size) => MarkCpuWrite(address, size, publish: true, mapped: true);

    // The write is in guest memory already, so no GPU bytes may be put under it.
    bool IGuestImageStore.MarkCpuWriteLanded(ulong address, ulong size)
    {
        NoteStoreSample(address, size, "gpu:store-landed");
        return MarkCpuWrite(address, size, publish: false);
    }

    private bool MarkCpuWrite(ulong address, ulong size, bool publish, bool mapped = false)
    {
        if (!IsValidRange(address, size))
        {
            return false;
        }

        // A writeback still in flight over the page lands first; the store waits for it. Not a write that is in
        // memory already (publish false): waiting could not put it over the writeback any more, and the thread that
        // reports it is often the one that reads the guest's records, whose stop would never be read behind the wait.
        var fenced = publish && Volatile.Read(ref _fencedWritebackCount) != 0 && WaitForFencedWritebacks(address, size);

        // A cached staged copy over the page is stale from here; the store may land once its watch is gone.
        var stagedHit = StagedRanges is { } staged && staged.MayCover(address, size) &&
            (publish
                ? staged.OnCpuWrite(address, size)
                : staged.OnPreciseCpuWrite(address, size, _guestMemory.IsBacked(address, size)));
        var mayOwn = _pageOwners.MayHaveOwners(address, size);
        // A depth image's stencil plane is not in the page index (MetalImageCache.StencilPlaneWrites.cs).
        var planes = MayHaveStencilPlane(address, size);
        if (!mayOwn && !planes && !MayReachMetadataWatch(address, size, faulted: publish) &&
            !_dccKeyFills.MayTouchPages(address, size))
        {
            return stagedHit | fenced;
        }

        CountLockedCpuWrite(mayOwn);
        // A fault names a page, so every image on the page is taken as written. A write that has landed names the bytes
        // it wrote, and an image that only shares their page still holds what the GPU drew: dropping that here, where
        // nothing may be published any more, would lose it. Demon's Souls keeps a pool of labels in the page its video
        // planes start in, and each label took the planes' pixels with it.
        var exact = !publish && _guestMemory.IsBacked(address, size);
        var told = !publish && IsToldStoreLanding(address, size);
        StoreFallback? fallback = null;
        bool hit;
        using (_lock.Hold())
        {
            if ((mayOwn || planes) && publish && !(mapped && KeepsGpuWritesOverMappedLocked(address, size)))
            {
                // A GPU-written image's bytes reach guest memory before the store lands over them
                // (MetalImageCache.CpuStores.cs).
                fallback = PublishBeforeCpuStoreLocked(address, size, managedWrite: false, exact: false);
            }

            if (planes)
            {
                NoteStencilPlanesCpuWrittenLocked(address, size);
            }

            var metadataHit = OnMetadataCpuWriteLocked(address, size, exact);
            var imageHit = mayOwn && !told && InvalidatePreciseWrite(address, size, exact, mapped);
            CountOwnerCpuWriteOutcome(mayOwn, imageHit);
            hit = imageHit | metadataHit;
        }

        ReportStoreFallback(fallback);
        return hit | stagedHit | fenced;
    }

    // A managed write of exactly these bytes. Unlike a fault it names the bytes it
    // changes, so an image is marked stale over those bytes alone.
    bool IGuestImageStore.MarkPreciseCpuWrite(ulong address, ulong size)
    {
        if (!IsValidRange(address, size))
        {
            return false;
        }

        NoteStoreSample(address, size, "gpu:store-enter");

        // A writeback still in flight over these bytes lands first, as it does under a
        // faulting store; this write lands as soon as it returns, not on a retry.
        if (Volatile.Read(ref _fencedWritebackCount) != 0)
        {
            WaitForFencedWritebacksUnder(address, size);
        }

        var hit = MarkPreciseCpuWriteUnfenced(address, size);

        // Asked again once the cache has been read. A writeback is fenced inside the hold of the
        // cache lock that records it, and before its image leaves the page owners; one recorded
        // for another store after the question above - while this write waited for that lock, or
        // just before it found the pages unowned - is still in flight, and by then its image was
        // no longer GPU-written, so nothing so far has made this write wait for it. Demon's Souls
        // read an animation file into a reused render target's memory that way and Havok loaded
        // the target's texels. (A faulting store needs no second question: the fence keeps its
        // page watched, so its retry faults again and asks then.)
        if (Volatile.Read(ref _fencedWritebackCount) != 0)
        {
            WaitForFencedWritebacksUnder(address, size);
        }

        NoteStoreSample(address, size, "gpu:store-return");
        return hit;
    }

    private bool MarkPreciseCpuWriteUnfenced(ulong address, ulong size)
    {
        var stagedHit = false;
        if (StagedRanges is { } staged && staged.MayCover(address, size))
        {
            stagedHit = staged.OnPreciseCpuWrite(address, size, _guestMemory.IsBacked(address, size));
        }

        var mayOwn = _pageOwners.MayHaveOwners(address, size);
        var planes = MayHaveStencilPlane(address, size);
        if (!mayOwn && !planes && !MayReachMetadataWatch(address, size, faulted: false) &&
            !_dccKeyFills.MayTouchPages(address, size))
        {
            return stagedHit;
        }

        CountLockedCpuWrite(mayOwn);
        var backed = _guestMemory.IsBacked(address, size);
        // A store the cache was told of at its packet has nothing left to publish or to mark (LandToldStore).
        var told = IsToldStoreLanding(address, size);
        StoreFallback? fallback = null;
        bool hit;
        using (_lock.Hold())
        {
            if ((mayOwn || planes) && !told)
            {
                // The write has not landed yet: the GPU's bytes go under it first, for the
                // images it invalidates (every one on its pages, unless it is backed), and for a
                // stencil plane a depth image still owes.
                fallback = PublishBeforeCpuStoreLocked(address, size, managedWrite: true, exact: backed);
            }

            if (planes)
            {
                NoteStencilPlanesCpuWrittenLocked(address, size);
            }

            var metadataHit = OnMetadataCpuWriteLocked(address, size, backed);
            var imageHit = mayOwn && !told && InvalidatePreciseWrite(address, size, backed);
            CountOwnerCpuWriteOutcome(mayOwn, imageHit);
            hit = imageHit | metadataHit;
        }

        ReportStoreFallback(fallback);
        return hit | stagedHit;
    }

    [ThreadStatic]
    private static ulong t_storeWaitedSerial;

    // SHARPEMU_GPU_WRITE_RING=1: what guest memory holds under a managed write as this cache
    // takes it and as it lets it land, with the submission the write last waited for.
    private void NoteStoreSample(ulong address, ulong size, string kind)
    {
        if (!SharpEmu.HLE.GpuWriteRing.Enabled ||
            size < SharpEmu.HLE.GpuWriteRing.SampleOffset + SharpEmu.HLE.GpuWriteRing.SampleLength)
        {
            return;
        }

        Span<byte> sample = stackalloc byte[SharpEmu.HLE.GpuWriteRing.SampleLength];
        if (!_guestMemory.TryPeek(address + SharpEmu.HLE.GpuWriteRing.SampleOffset, sample))
        {
            sample.Clear();
        }

        SharpEmu.HLE.GpuWriteRing.RecordSample(
            address, size, _owner.CompletedSerial, kind, sample,
            $"waited={t_storeWaitedSerial} fenced={Volatile.Read(ref _fencedWritebackCount)}");
        t_storeWaitedSerial = 0;
    }

    /// <summary>The host wrote exactly <c>[address, address + size)</c> of guest memory.</summary>
    public void InvalidateMemory(ulong address, ulong size)
    {
        if (!IsValidRange(address, size))
        {
            return;
        }

        StagedRanges?.OnHostWrite(address, size);
        var backed = _guestMemory.IsBacked(address, size);
        var planes = MayHaveStencilPlane(address, size);
        using var held = _lock.Hold();
        ForgetHtileWordsLocked(address, size);
        EndHtileFillsLocked(address, size);
        InvalidatePreciseWrite(address, size, backed);
        if (planes)
        {
            NoteStencilPlanesCpuWrittenLocked(address, size);
        }
    }

    /// <summary>
    /// A store the CPU made when its submission completed, whose images were already told of it when it was recorded
    /// (<see cref="PublishUnderCompletionStore"/>, or as a GPU-copied store for a replay): staged copies and HTile words over the bytes are dropped
    /// and stencil planes under them go stale, as for any host store, but no image is refreshed from guest memory again.
    /// The record-time note left the written bytes dirty in each image, and a refresh of the whole image now would drop
    /// what the GPU rendered into the rest of it since and never published. No upload
    /// read the bytes before the store landed: every reader is ordered after it (MetalRenderHost.NoteUploadOverCompletionStores
    /// counts one that was not).
    /// </summary>
    public void NoteCompletionLandedStore(ulong address, ulong size)
    {
        if (!IsValidRange(address, size))
        {
            return;
        }

        StagedRanges?.OnHostWrite(address, size);
        var planes = MayHaveStencilPlane(address, size);
        using var held = _lock.Hold();
        ForgetHtileWordsLocked(address, size);
        if (planes)
        {
            NoteStencilPlanesCpuWrittenLocked(address, size);
        }
    }

    // A write of known bytes through the backing never meets the page watch, so the
    // watch can stay and keeps catching the guest's own stores to the rest of the image:
    // a watched image that holds nothing the GPU wrote is stale over the written bytes
    // and nowhere else, and an image that only shares a page with them is not stale at
    // all. Re-uploading the whole image instead - and dropping its watch, to take it
    // again on the next use - is what a packet-sized host fill next to a texture cost,
    // hundreds of times a frame, each upload ending the render pass it fell in.
    // A write that goes through the guest mapping needs the watch gone first, and an
    // image already without one, or with bytes only its texture holds, is handled as a
    // fault is: the whole image is refreshed.
    private bool InvalidatePreciseWrite(ulong address, ulong size, bool backed, bool mapped = false)
    {
        if (!backed)
        {
            return InvalidateAliases(address, size, mapped);
        }

        var covered = false;
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is not { } image)
            {
                continue;
            }

            covered = true;
            var (start, end) = image.OverlapWithin(address, size);
            if (image.IsWatched && !image.IsGpuModified)
            {
                image.MarkCpuDirty(MetalImageDirtyCause.CpuWrite, start, end);
                continue;
            }

            image.InvalidateCpuWrite(address, size);
            UnwatchImage(imageIdentifier);
        }

        return covered;
    }

    private bool InvalidateAliases(ulong address, ulong size, bool mapped = false)
    {
        var covered = false;
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: true))
        {
            if (_slots.TryGet(imageIdentifier) is not { } image)
            {
                continue;
            }

            covered = true;
            if (TryInvalidateLayersLocked(image, address, size) || (mapped && TryTakeMappedLayersLocked(image, address, size)))
            {
                continue;
            }

            image.InvalidateCpuWrite(address, size);
            UnwatchImage(imageIdentifier);
        }

        return covered;
    }

    // The guest unmapped the range: drop its metadata and its images without a writeback.
    void IGuestImageStore.Unregister(ulong address, ulong size)
    {
        if (!IsValidRange(address, size))
        {
            return;
        }

        _owner.BeforeGuestUnmap(address, size);
        StagedRanges?.OnUnmap(address, size);
        _guestMemory.OnGuestUnmap(address, size);
        SingleCopy?.OnGuestUnmap(address, size);
        using var held = _lock.Hold();
        var end = address + size;
        var stale = new List<ulong>();
        foreach (var metadataAddress in _surfaceMetadata.Keys)
        {
            if (metadataAddress >= address && metadataAddress < end)
            {
                stale.Add(metadataAddress);
            }
        }

        foreach (var metadataAddress in stale)
        {
            _surfaceMetadata.Remove(metadataAddress);
        }

        // Host key fills and masked HTILE clears over the range describe the old surfaces: a surface the guest places in the
        // reused memory owes neither (upstream GuestImageCache.Tracking Unregister). A kept fill record would date that
        // surface's first GPU-written keys as late and skip their clear.
        _dccKeyFills.Forget(address, size);
        ForgetMaskedHtileDepthClearsLocked(address, size);
        ForgetReleasedHtilesLocked(address, size);
        ForgetCmasksLocked(address, size);
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is not { } image)
            {
                continue;
            }

            if (TryKeepOtherLayersLocked(image, address, size))
            {
                continue;
            }

            // The pages are gone; there is nowhere to write the contents back to.
            image.ClearGpuModified();
            ReleaseImage(imageIdentifier, MetalImageReleaseCause.Unmapped);
        }

        // The page index holds depth planes only; a stencil plane in the range is dropped through its depth image.
        if (MayHaveStencilPlane(address, size))
        {
            ForgetStencilPlanesLocked(address, size);
        }
    }

    /// <summary>
    /// Releases every page watch and takes no new ones. The runtime frees the page
    /// guard as soon as the guest has left, and it refuses to be freed while a watch
    /// is outstanding, so this runs from the shutting-down thread rather than waiting
    /// for the GPU worker to notice.
    /// </summary>
    public void StopWatching()
    {
        StagedRanges?.StopWatching();
        SingleCopy?.StopWatching();
        using var held = _lock.Hold();
        _watchingStopped = true;
        ReleaseAllFencedWritebacks();
        foreach (var (watchBegin, watchSize) in _metadataWatches)
        {
            _pages.RemoveWatch(watchBegin, watchSize, blockReads: false);
        }

        _metadataWatches.Clear();
        _openedMetadata.Clear();
        Volatile.Write(ref _openedMetadataCount, 0);
        PublishMetadataWatchesLocked();
        var watched = new List<ResourceSlotIdentifier>();
        _slots.ForEach((imageIdentifier, image) =>
        {
            if (image.IsWatched)
            {
                watched.Add(imageIdentifier);
            }
        });
        foreach (var imageIdentifier in watched)
        {
            UnwatchImage(imageIdentifier);
        }
    }

    /// <summary>Marks a presented frame: images used since the previous mark stay resident.</summary>
    public void MarkFrame()
    {
        using var held = _lock.Hold();
        _secondPreviousFrameStartTick = _previousFrameStartTick;
        _previousFrameStartTick = _frameStartTick;
        _frameStartTick = _collectionTick;
        _idleClock.MarkFrame(_collectionTick);
    }

    /// <summary>
    /// Advances the collection tick, re-reads the budget when it is due, retires images past
    /// the retirement age and evicts stale images over the budget. Returns whether it did anything a program
    /// resolution running on another thread may have read (ParallelProgramPrefetch.NoteCollect).
    /// </summary>
    /// <remarks>
    /// A resolution reads guest bytes, the ownership answers (registered GPU-modified images, pending GPU writes, the
    /// overlays, queued writes) and pending copies. What each step can change, and whether it counts:
    /// - the collection tick and the access clock, the idle clock sample, the budget evaluation and the expiry of
    ///   recently dropped images: least-recently-used and budget bookkeeping the worker reads when it creates, evicts
    ///   or overlaps images, never a resolution; not an effect;
    /// - pruning completed fenced writebacks: the fences only hold guest CPU stores until a writeback's submission
    ///   completes, and none is consulted by a resolution's reads or ownership tests; not an effect;
    /// - an image released (housekeeping's retirement or staleness, budget eviction): it changes the image set and
    ///   ownership, may write the image back into guest memory and may restore single-copy chunks, which a re-check of
    ///   the answers alone can miss (owned and released again since the read); an effect, seen as a moved ImageSetVersion;
    /// - retired images disposed: only the Metal views and texture of an image already unregistered (its release
    ///   moved ImageSetVersion then, and its slot is gone), which no resolution reads; not an effect;
    /// - single-copy arming, emptying, punch bookkeeping and unwatching (MetalSingleCopy.Tick): they change what guest
    ///   memory backs and how a resolution's compares answer; an effect.
    /// </remarks>
    public bool Collect()
    {
        using var held = _lock.Hold();
        var imageSet = ImageSetVersion;
        var gpuModified = Epochs.GpuModified;
        _collectionTick++;
        if (SharpEmu.Logging.MemoryTelemetry.Enabled)
        {
            Volatile.Write(ref MetalCachedImage.AccessClock, System.Diagnostics.Stopwatch.GetTimestamp());
        }

        DrainRetiredImages();
        PruneFencedWritebacks();
        var now = _clock();
        _idleClock.Sample(now, _collectionTick);
        MaybeEvaluateBudgetLocked(now);
        HousekeepLocked(now);
        CollectIfOverBudget(now);
        var singleCopyWork = SingleCopy?.Tick(this, now) == true;
        return singleCopyWork || ImageSetVersion != imageSet || Epochs.GpuModified != gpuModified;
    }

    private void CollectIfOverBudget() => CollectIfOverBudget(_clock());

    // Eviction under memory pressure: the least recently used images outside the working set
    // go first, and a GPU-modified image is written back before its texture is dropped. When
    // the working set alone is over the budget the cache runs over rather than thrashing.
    private void CollectIfOverBudget(long now)
    {
        if (_totalUsedMemory <= _memoryBudgetBytes)
        {
            return;
        }

        var candidates = new List<(ulong Tick, ResourceSlotIdentifier Image)>();
        _slots.ForEach((imageIdentifier, image) =>
        {
            if (IsBudgetEvictableLocked(image, now))
            {
                candidates.Add((image.LastAccessTick, imageIdentifier));
            }
        });
        candidates.Sort(static (left, right) => left.Tick.CompareTo(right.Tick));
        var target = _memoryBudgetBytes - _memoryBudgetBytes / 8;
        foreach (var (_, imageIdentifier) in candidates)
        {
            if (_totalUsedMemory <= target)
            {
                break;
            }

            ReleaseImage(imageIdentifier, MetalImageReleaseCause.Budget);
            Interlocked.Increment(ref _evictions);
        }

        if (_totalUsedMemory > _memoryBudgetBytes)
        {
            MetalV2Diagnostics.InfoOnce(
                "image-budget",
                $"The image cache is over its budget with no evictable image: used={_totalUsedMemory / MiB}MB " +
                $"budget={_memoryBudgetBytes / MiB}MB in_use={_inUseBytes / MiB}MB images={_slots.Count}.");
        }
    }

    // Metadata slices whose clear has already been applied, by image, slice address and
    // clear code. This is the only record of it: guest memory is never marked, because
    // transient aliasing reuses a metadata range as live data (Poppy Playtime keeps
    // indirect-dispatch counters there) and a sentinel written into it is read back as
    // that data. Keyed on the code so a different clear colour at the same metadata is a
    // new clear, and on the image so a second image over the same bytes is its own.
    // A rewrite of the metadata by the guest, by the GPU or by a CPU store removes the
    // claims over it, so a guest that clears every frame still gets one clear per clear
    // while the same surface looked up 24 times between clears (The Oregon Trail) is
    // cleared once.
    private readonly HashSet<(ResourceSlotIdentifier Image, ulong Address, byte Code)> _materializedDccSlices = new();

    // The claims above, counted by the 4 KiB page their slice starts on. Every GPU store the
    // stream records (each command-processor write, each writable buffer binding) re-arms
    // the claims over its bytes, and walking every claim for each one cost the worker a
    // scan per store; a store whose pages hold no claim start skips the walk. Exact: a
    // claim is removed only when its slice start lies in the stored range, and that start
    // is then on one of the range's pages. SHARPEMU_METAL_V2_DCC_CLAIM_INDEX=0 walks every
    // claim on every store, as before.
    private readonly Dictionary<ulong, int> _dccClaimPages = new();
    private static readonly bool DccClaimIndexEnabled = MetalV2Diagnostics.DccClaimPageIndex;
    private const int DccClaimPageShift = 12;
    private const ulong DccClaimIndexMaxPages = 64;

    // The same starts by 2 MiB block, asked first: a store over more pages than are looked up one by one (an arena a shader
    // writes, bound by hundreds of dispatches a frame) walked every claim each time.
    private readonly MetalStartBlocks _dccClaimBlocks = new();

    // Caller holds the lock.
    private void IndexDccClaim(ulong address)
    {
        _dccClaimBlocks.Add(address);
        System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(
            _dccClaimPages, address >> DccClaimPageShift, out _)++;
    }

    // Caller holds the lock.
    private void UnindexDccClaim(ulong address)
    {
        var page = address >> DccClaimPageShift;
        ref var count = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrNullRef(_dccClaimPages, page);
        if (System.Runtime.CompilerServices.Unsafe.IsNullRef(ref count))
        {
            return;
        }

        _dccClaimBlocks.Remove(address);
        if (--count <= 0)
        {
            _dccClaimPages.Remove(page);
        }
    }

    // Whether a claim may start in the range; false only when none does. Caller holds the lock.
    private bool MayHoldDccClaimStart(ulong address, ulong size)
    {
        if (!DccClaimIndexEnabled)
        {
            return true;
        }

        if (size == 0)
        {
            return false;
        }

        if (address + (size - 1) < address)
        {
            return true;
        }

        if (!_dccClaimBlocks.MayHold(address, address + (size - 1)))
        {
            return false;
        }

        var first = address >> DccClaimPageShift;
        var last = (address + (size - 1)) >> DccClaimPageShift;
        if (last - first >= DccClaimIndexMaxPages)
        {
            return true;
        }

        for (var page = first; page <= last; page++)
        {
            if (_dccClaimPages.ContainsKey(page))
            {
                return true;
            }
        }

        return false;
    }

    // The claims above that still stand without a look at their bytes, by image and slice
    // address, with the code each was claimed for. A slice found here is a repeat with no
    // pending-write query and no read of the metadata: the full scan would read the code
    // the claim was taken for and reach the same repeat.
    //
    // An entry is added when a claim is taken (after a settled scan, or from a recorded fill
    // whose code is what lands) and again when a settled scan finds its claim standing. It
    // goes with the claim, at every re-arm of the metadata (a CPU store into the watched
    // range, a recorded GPU store, a fill, ClearMetadata) and when the image is released.
    // It also goes, keeping the claim, wherever recorded work stores into guest memory
    // without re-arming claims: image writebacks and alias publications, staged-storage
    // writebacks, kernel fills and copies, end-of-pipe labels and unbounded stores. Those
    // slices take the full path again, which is what notices whether their bytes changed.
    // Writes through the raw backing (TryWriteBacking) reach no hook; the full path sees
    // them only by re-reading, which SHARPEMU_METAL_V2_DCC_CLAIM_FIRST_VERIFY reports.
    private readonly Dictionary<(ResourceSlotIdentifier Image, ulong Address), byte> _standingDccClaims = new();

    /// <summary>SHARPEMU_METAL_V2_DCC_CLAIM_FIRST: a standing claim settles its slice unread.</summary>
    internal bool DccClaimFirst { get; set; } = MetalV2Diagnostics.DccClaimFirst;

    /// <summary>The full path runs for every slice, and a standing claim it disagrees with is reported.</summary>
    internal bool DccClaimFirstVerify { get; set; } = MetalV2Diagnostics.DccClaimFirstVerify;

    private long _dccClaimFirstMismatches;
    private const int DccClaimFirstMismatchLines = 64;

    /// <summary>Standing claims the full path disagreed with, under the verify mode.</summary>
    internal long TakeDccClaimFirstMismatches() => Interlocked.Exchange(ref _dccClaimFirstMismatches, 0);

    /// <summary>
    /// Recorded work stores into guest memory without re-arming the claims there: the
    /// slices starting in the range take the full path until a settled scan finds them
    /// unchanged. Callable with or without the cache lock held: a writeback encoded under it
    /// can end the encoders and record the staged stores, which land here.
    /// </summary>
    public void ForgetStandingDccClaims(ulong address, ulong size)
    {
        if (Volatile.Read(ref _standingDccClaimCount) == 0)
        {
            return;
        }

        if (_lock.IsHeldByCurrentThread)
        {
            ForgetStandingDccClaimsLocked(address, size);
            return;
        }

        using var held = _lock.Hold();
        ForgetStandingDccClaimsLocked(address, size);
    }

    // A writeback or alias publication this cache records into guest memory: the store
    // does not re-arm claims, so the slices it reaches stop standing.
    private void NoteOwnGuestWrite(ulong address, ulong size)
    {
        ForgetStandingDccClaims(address, size);
        _owner.NoteGuestWrite(address, size);
    }

    /// <summary>As above, for a store that names no range: every slice takes the full path.</summary>
    public void ForgetAllStandingDccClaims()
    {
        if (Volatile.Read(ref _standingDccClaimCount) == 0)
        {
            return;
        }

        if (_lock.IsHeldByCurrentThread)
        {
            _standingDccClaims.Clear();
            Volatile.Write(ref _standingDccClaimCount, 0);
            return;
        }

        using var held = _lock.Hold();
        _standingDccClaims.Clear();
        Volatile.Write(ref _standingDccClaimCount, 0);
    }

    /// <summary>Test probe: the images whose bytes overlap the range.</summary>
    internal MetalCachedImage[] ImagesOverForTest(ulong address, ulong size)
    {
        using var hold = _lock.Hold();
        var images = new List<MetalCachedImage>();
        foreach (var identifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(identifier) is { } image && image.Overlaps(address, size))
            {
                images.Add(image);
            }
        }

        return [.. images];
    }

    /// <summary>Test probe: the clear code a recorded fill left for these keys, or null.</summary>
    internal byte? RecordedDccFillForTest(ulong address, ulong size)
    {
        using var hold = _lock.Hold();
        return TryFindRecordedDccFillLocked(address, size, out var code) ? code : null;
    }

    /// <summary>Runs <paramref name="body"/> under the cache lock, as a writeback encoded inside a lookup does.</summary>
    internal void RunLockedForTest(Action body)
    {
        using var held = _lock.Hold();
        body();
    }

    // _standingDccClaims.Count, for the callers above to skip the lock when there is none.
    // Entries are added by lookups on the GPU worker, which is also what records stores.
    private int _standingDccClaimCount;

    /// <summary>Caller holds the lock.</summary>
    private void StandDccClaimLocked(ResourceSlotIdentifier image, ulong address, byte code)
    {
        _standingDccClaims[(image, address)] = code;
        Volatile.Write(ref _standingDccClaimCount, _standingDccClaims.Count);
    }

    /// <summary>Caller holds the lock.</summary>
    private void UnstandDccClaimLocked(ResourceSlotIdentifier image, ulong address)
    {
        if (_standingDccClaims.Remove((image, address)))
        {
            Volatile.Write(ref _standingDccClaimCount, _standingDccClaims.Count);
        }
    }

    /// <summary>Caller holds the lock.</summary>
    private void ForgetStandingDccClaimsLocked(ulong address, ulong size)
    {
        if (_standingDccClaims.Count == 0 || !MayHoldDccClaimStart(address, size))
        {
            return;
        }

        // Removing the current entry leaves the enumeration valid.
        foreach (var key in _standingDccClaims.Keys)
        {
            if (key.Address >= address && key.Address - address < size)
            {
                _standingDccClaims.Remove(key);
            }
        }

        Volatile.Write(ref _standingDccClaimCount, _standingDccClaims.Count);
    }

    // Whether an image the GPU has modified holds bytes of the slice. Caller holds the lock.
    private bool GpuModifiedImageOverlapsLocked(ulong address, ulong size)
    {
        if (!_pageOwners.MayHaveOwners(address, size))
        {
            return false;
        }

        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is { } image && image.GpuOverlaps(address, size))
            {
                return true;
            }
        }

        return false;
    }

    // Whether any recorded fill reaches the slice. Caller holds the lock.
    private bool RecordedDccFillOverlapsLocked(ulong address, ulong size)
    {
        if (!MayHoldRecordedDccFill(address, size))
        {
            return false;
        }

        foreach (var (start, fill) in _recordedDccFills)
        {
            if (address < start + fill.Size && start < address + size)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Marks in <paramref name="standing"/> the slices of one lookup whose claim stands, with
    /// the code it stands for in <paramref name="codes"/>, all under one hold of the lock. A
    /// slice a recorded fill still reaches is left to the full path, which settles the fill,
    /// and so is one under a GPU-modified image: rendering into it records no guest write, so
    /// the claim outlives it, and the full path's pending query defers the slice until the
    /// image's bytes are written back. Returns how many were marked.
    /// </summary>
    private int ProbeStandingDccClaims(
        ResourceSlotIdentifier imageIdentifier, GpuFormat format, ulong firstAddress, ulong sliceSize, uint count,
        Span<bool> standing, Span<byte> codes)
    {
        if (Volatile.Read(ref _standingDccClaimCount) == 0)
        {
            return 0;
        }

        var found = 0;
        using var held = _lock.Hold();
        for (var slice = 0u; slice < count; slice++)
        {
            var address = firstAddress + sliceSize * slice;
            if (!_standingDccClaims.TryGetValue((imageIdentifier, address), out var code) ||
                IsClearedAsAnotherClassLocked(imageIdentifier, address, code, format) ||
                (_recordedDccFills.Count != 0 && RecordedDccFillOverlapsLocked(address, sliceSize)) ||
                GpuModifiedImageOverlapsLocked(address, sliceSize))
            {
                continue;
            }

            standing[(int)slice] = true;
            codes[(int)slice] = code;
            found++;
            if (!DccClaimFirstVerify && _deferredDccSlices.Count != 0)
            {
                // What the claimed repeat of the full path does with a deferral.
                RemoveDccDeferralLocked(imageIdentifier, address);
            }
        }

        return found;
    }

    private void ReportDccClaimFirstMismatch(
        ResourceSlotIdentifier imageIdentifier, ulong address, byte claimed, string full)
    {
        if (Interlocked.Increment(ref _dccClaimFirstMismatches) <= DccClaimFirstMismatchLines)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][DCC][VERIFY] a standing claim disagrees with the full path: image={imageIdentifier} " +
                $"meta=0x{address:X} claimed=0x{claimed:X2} full={full}");
        }
    }

    private long _dccRepeatsSkipped;
    private long _dccSlicesCoalesced;

    // Page-watched metadata ranges, 4 KiB aligned, address to size. A CPU store into
    // one re-arms the claims over it and releases the watch; the next claim watches it
    // again.
    private readonly Dictionary<ulong, ulong> _metadataWatches = new();

    // The watched ranges as the CPU-write fast path reads them, without the lock: sorted
    // by Begin and disjoint, because a watch that would overlap another is merged into
    // it. Replaced whole, never edited, so a reader sees one consistent set. Republished
    // under the lock whenever _metadataWatches changes, before a new watch reaches the
    // page guard, so a store that faults on a metadata page always finds it here.
    private MetadataWatchSpan[] _metadataWatchSnapshot = [];

    // Reused under the lock by the watch scans and the snapshot build.
    private readonly List<(ulong Begin, ulong Size)> _metadataWatchScratch = [];
    private readonly List<MetadataWatchSpan> _metadataWatchSorted = [];

    internal readonly record struct MetadataWatchSpan(ulong Begin, ulong End);

    // CPU writes that took the cache lock in this window: because an image may own the
    // page, or because the write reached a watched metadata range.
    private long _cpuWritesLockedForOwner;
    private long _cpuWritesLockedForMetadata;

    // Of the writes locked because an image may own the page, those that found an image
    // over their bytes and those that found none: the second is lock traffic the owner
    // index could have answered without the lock.
    private long _cpuWritesOwnerFound;
    private long _cpuWritesOwnerNone;

    public (long Owner, long Metadata, long OwnerFound, long OwnerNone) TakeLockedCpuWrites() =>
        (Interlocked.Exchange(ref _cpuWritesLockedForOwner, 0),
         Interlocked.Exchange(ref _cpuWritesLockedForMetadata, 0),
         Interlocked.Exchange(ref _cpuWritesOwnerFound, 0),
         Interlocked.Exchange(ref _cpuWritesOwnerNone, 0));

    private void CountOwnerCpuWriteOutcome(bool mayOwn, bool imageHit)
    {
        if (!mayOwn)
        {
            return;
        }

        if (imageHit)
        {
            Interlocked.Increment(ref _cpuWritesOwnerFound);
        }
        else
        {
            Interlocked.Increment(ref _cpuWritesOwnerNone);
        }
    }

    private void CountLockedCpuWrite(bool mayOwn)
    {
        if (mayOwn)
        {
            Interlocked.Increment(ref _cpuWritesLockedForOwner);
        }
        else
        {
            Interlocked.Increment(ref _cpuWritesLockedForMetadata);
        }
    }

    /// <summary>
    /// Whether <c>[address, address + size)</c> meets a watched metadata range. Lock free:
    /// it reads the published snapshot, so a CPU write that reaches no metadata need not
    /// wait for the cache lock however many other ranges are watched.
    /// </summary>
    internal bool MetadataWatchOverlaps(ulong address, ulong size) =>
        AnySpanOverlaps(Volatile.Read(ref _metadataWatchSnapshot), address, size);

    /// <summary>Whether one of <paramref name="spans"/>, sorted by Begin and disjoint, holds <c>[begin, end)</c> whole.</summary>
    internal static bool SpanCovers(ReadOnlySpan<MetadataWatchSpan> spans, ulong begin, ulong end)
    {
        // The last span that begins at or before the range.
        int low = 0, high = spans.Length - 1, found = -1;
        while (low <= high)
        {
            var middle = low + ((high - low) >> 1);
            if (spans[middle].Begin <= begin)
            {
                found = middle;
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        return found >= 0 && spans[found].End >= end;
    }

    /// <summary>Whether a range meets any of <paramref name="spans"/>, sorted by Begin and disjoint.</summary>
    internal static bool AnySpanOverlaps(ReadOnlySpan<MetadataWatchSpan> spans, ulong address, ulong size)
    {
        if (spans.Length == 0 || size == 0)
        {
            return false;
        }

        // The last span that begins before the range ends. Spans are disjoint and sorted,
        // so their ends ascend too: if that one ends at or before the range, all do.
        var end = address + size;
        int low = 0, high = spans.Length - 1, found = -1;
        while (low <= high)
        {
            var middle = low + ((high - low) >> 1);
            if (spans[middle].Begin < end)
            {
                found = middle;
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        return found >= 0 && spans[found].End > address;
    }

    /// <summary>Caller holds the lock.</summary>
    private void PublishMetadataWatchesLocked()
    {
        if (_metadataWatches.Count == 0)
        {
            Volatile.Write(ref _metadataWatchSnapshot, []);
            return;
        }

        // Adjacent watches are published as one span: the snapshot answers whether a range meets
        // any watch, which their union answers alike, and an image's consecutive DCC slices are
        // separate watches. Published whole per change, Black Myth: Wukong's thousands of
        // watches made a large object each time, and those were its full collections.
        var sorted = _metadataWatchSorted;
        sorted.Clear();
        foreach (var (watchBegin, watchSize) in _metadataWatches)
        {
            sorted.Add(new MetadataWatchSpan(watchBegin, watchBegin + watchSize));
        }

        sorted.Sort(static (left, right) => left.Begin.CompareTo(right.Begin));
        var merged = 0;
        for (var index = 0; index < sorted.Count; index++)
        {
            if (merged != 0 && sorted[merged - 1].End >= sorted[index].Begin)
            {
                sorted[merged - 1] = sorted[merged - 1] with { End = Math.Max(sorted[merged - 1].End, sorted[index].End) };
            }
            else
            {
                sorted[merged++] = sorted[index];
            }
        }

        var spans = new MetadataWatchSpan[merged];
        sorted.CopyTo(0, spans, 0, merged);
        Volatile.Write(ref _metadataWatchSnapshot, spans);
    }

    /// <summary>Materializations skipped because the clear was already applied.</summary>
    public long TakeDccRepeatsSkipped() => Interlocked.Exchange(ref _dccRepeatsSkipped, 0);

    /// <summary>DCC slice clears that rode along in another slice's pass since the last call.</summary>
    public long TakeDccSlicesCoalesced() => Interlocked.Exchange(ref _dccSlicesCoalesced, 0);

    private bool TryClaimMaterializedDccLocked(ResourceSlotIdentifier image, ulong address, ulong size, byte code)
    {
        if (!_materializedDccSlices.Add((image, address, code)))
        {
            return false;
        }

        // A loaded frame state says which clears were taken, not by which image (LoadFrameState).
        var taken = _loadedDccClaims && _materializedDccSlices.Contains((ResourceSlotIdentifier.Invalid, address, code));
        StandDccClaimLocked(image, address, code);
        IndexDccClaim(address);
        WatchMetadataLocked(address, size);
        Epochs.NoteDccChanged();
        return !taken;
    }

    private ulong _reArmAddress;
    private ulong _reArmSize;
    private Predicate<(ResourceSlotIdentifier Image, ulong Address, byte Code)>? _reArmPredicate;

    private bool RemoveClaimInReArmRange((ResourceSlotIdentifier Image, ulong Address, byte Code) entry)
    {
        if (entry.Address < _reArmAddress || entry.Address - _reArmAddress >= _reArmSize)
        {
            return false;
        }

        UnindexDccClaim(entry.Address);
        UnstandDccClaimLocked(entry.Image, entry.Address);
        _coloredDccClears.Remove((entry.Image, entry.Address));
        return true;
    }

    // The form without the shared predicate, for SHARPEMU_WORKER_SCRATCH_REUSE=0.
    private int RemoveClaimsInRangeAllocating(ulong address, ulong size) =>
        _materializedDccSlices.RemoveWhere(entry =>
        {
            if (entry.Address < address || entry.Address - address >= size)
            {
                return false;
            }

            UnindexDccClaim(entry.Address);
            UnstandDccClaimLocked(entry.Image, entry.Address);
            _coloredDccClears.Remove((entry.Image, entry.Address));
            return true;
        });

    private void ReArmMaterializedDccLocked(ulong address, ulong size)
    {
        if (_materializedDccSlices.Count != 0 && MayHoldDccClaimStart(address, size))
        {
            // The predicate captured the range, which allocated a closure on entry (even when
            // nothing was claimed) and a delegate each time; the range sits in fields for one
            // predicate made once. The caller holds the cache lock, as the fields need.
            int removed;
            if (SharpEmu.ShaderCompiler.WorkerScratch.Enabled)
            {
                _reArmAddress = address;
                _reArmSize = size;
                removed = _materializedDccSlices.RemoveWhere(_reArmPredicate ??= RemoveClaimInReArmRange);
            }
            else
            {
                removed = RemoveClaimsInRangeAllocating(address, size);
            }
            if (removed != 0)
            {
                ForgetDccRunMarkersLocked(null, address, size);
                Epochs.NoteDccChanged();
            }

            if (DccTraceActive && removed != 0 && DccTraceCovers(address, size) && Interlocked.Increment(ref _dccTraceLines) <= DccTraceMax)
            {
                Console.Error.WriteLine($"[METAL-V2][DCC] re-arm range=0x{address:X}+0x{size:X} claims={removed}");
            }
        }

        // A new clear of the metadata starts a new deferral: what was drawn before it is
        // what the new clear is meant to wipe.
        if (_deferredDccSlices.Count != 0)
        {
            foreach (var key in _deferredDccSlices.Keys)
            {
                if (key.Address >= address && key.Address - address < size && _deferredDccSlices.Remove(key))
                {
                    Epochs.NoteDccChanged();
                }
            }
        }
    }

    // Slices whose clear a lookup met while recorded work was still writing the metadata,
    // by image and slice address, with the image's GPU-write sequence at that lookup. The
    // clear could not be applied then, and the target was then drawn: per draw the colour
    // target lookup skips the slice and the draw lands on the uncleared image. Applying the
    // clear once the metadata settles — at the next draw's lookup or at the texture lookup
    // that samples the result — would wipe those draws, which is what made The Oregon
    // Trail's menu art flicker black. A clear the image has been written past since it was
    // deferred is dropped instead. Keyed per slice, not per image, so drawing one layer of
    // an array does not cost the next layer its clear.
    private readonly Dictionary<(ResourceSlotIdentifier Image, ulong Address), DccDeferral> _deferredDccSlices = new();

    // Drawn: a lookup that writes the surface through these keys was among the deferred ones, so a write since may be its.
    private readonly record struct DccDeferral(long WriteSequence, bool Drawn);

    // The first deferral's write sequence stands. Caller holds the lock.
    private void DeferDccSliceLocked(ResourceSlotIdentifier image, ulong address, ulong size, long writeSequence, ImageRole role)
    {
        var drawn = role is ImageRole.ColorTarget or ImageRole.StorageImage;
        ref var deferral = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(
            _deferredDccSlices, (image, address), out var known);
        if (known)
        {
            deferral = deferral with { Drawn = deferral.Drawn || drawn };
            return;
        }

        deferral = new DccDeferral(writeSequence, drawn);
        ForgetDccRunMarkersLocked(image, address, size);
        Epochs.NoteDccChanged();
    }

    // An expansion of key 0x10 that could not be made gives its claims back: the keys still say what they said, and the
    // next lookup makes it, unless the surface is drawn with them before.
    private void DeferFailedExpansion(ResourceSlotIdentifier image, in DccClearRun run, long writeSequence, ImageRole role)
    {
        using var held = _lock.Hold();
        for (var slice = 0u; slice < run.Count; slice++)
        {
            var address = run.Keys + (run.KeyBytes * slice);
            if (_materializedDccSlices.Remove((image, address, NativeColorClear.DccBlockFirstElementCode)))
            {
                UnindexDccClaim(address);
                UnstandDccClaimLocked(image, address);
                DeferDccSliceLocked(image, address, run.KeyBytes, writeSequence, role);
            }
        }
    }

    private long _dccClearsDropped;

    // Runs of slices a settled scan found claimed whole, by image and first slice address, with
    // each slice's code. A later scan of the run with nothing pending over it whose first bytes
    // still read those codes would meet the same claimed repeats slice by slice (or a code its
    // view does not decode as a clear, which does nothing either): one hold and one lookup settle
    // it instead. Black Myth: Wukong scans its 64-plane volumes some 95,000 slices a second
    // between clears. A marker goes wherever a claim over it goes (a re-arm of its range, the
    // image's release) and where a deferral or a recorded fill lands on it, so the full path is
    // what meets those; each of them also moves _dccRunMarkerGeneration, so a scan that saw one
    // happen while it ran takes no marker. SHARPEMU_METAL_V2_DCC_RUN_MARKERS=0 turns them off.
    private readonly Dictionary<(ResourceSlotIdentifier Image, ulong Address), DccRunMarker> _dccRunMarkers = new();
    private const int MaxDccRunMarkers = 4096;
    private int _dccRunMarkerCount;
    private long _dccRunMarkerGeneration;
    private long _dccRunMarkerHits;
    internal bool DccRunMarkers { get; set; } = MetalV2Diagnostics.DccRunMarkers;

    /// <summary>DCC scans a run marker settled; reported and reset.</summary>
    public long TakeDccRunMarkerHits() => Interlocked.Exchange(ref _dccRunMarkerHits, 0);

    private sealed class DccRunMarker(ulong sliceSize, byte[] codes)
    {
        public readonly ulong SliceSize = sliceSize;
        public readonly byte[] Codes = codes;
    }

    // The markers of this image (or of any, for null) over the range go. Caller holds the lock.
    private void ForgetDccRunMarkersLocked(ResourceSlotIdentifier? image, ulong address, ulong size)
    {
        _dccRunMarkerGeneration++;
        if (_dccRunMarkers.Count == 0)
        {
            return;
        }

        // In place, not over a copy: removing the current entry leaves the enumeration valid.
        foreach (var (key, marker) in _dccRunMarkers)
        {
            if ((image is null || key.Image == image.Value) &&
                key.Address < address + size && address < key.Address + marker.SliceSize * (ulong)marker.Codes.Length)
            {
                _dccRunMarkers.Remove(key);
            }
        }

        Volatile.Write(ref _dccRunMarkerCount, _dccRunMarkers.Count);
    }

    // Whether the run's marker stands with these codes.
    private bool DccRunMarkerHolds(ResourceSlotIdentifier image, GpuFormat format, ulong address, ulong sliceSize, ReadOnlySpan<byte> codes)
    {
        using var held = _lock.Hold();
        if (!_dccRunMarkers.TryGetValue((image, address), out var marker) ||
            marker.SliceSize != sliceSize || !codes.SequenceEqual(marker.Codes))
        {
            return false;
        }

        for (var slice = 0; _coloredDccClears.Count != 0 && slice < codes.Length; slice++)
        {
            if (IsClearedAsAnotherClassLocked(image, address + (sliceSize * (ulong)slice), codes[slice], format))
            {
                return false;
            }
        }

        return true;
    }

    // A scan found every slice of the run a settled claimed repeat with these codes. Taken only
    // when nothing that would forget the marker happened since the scan began.
    private void TakeDccRunMarker(
        ResourceSlotIdentifier image, ulong address, ulong sliceSize, ReadOnlySpan<byte> codes, long generation)
    {
        using var held = _lock.Hold();
        if (_dccRunMarkerGeneration != generation || _slots.TryGet(image) is null)
        {
            return;
        }

        if (_dccRunMarkers.Count >= MaxDccRunMarkers)
        {
            _dccRunMarkers.Clear();
        }

        _dccRunMarkers[(image, address)] = new DccRunMarker(sliceSize, codes.ToArray());
        Volatile.Write(ref _dccRunMarkerCount, _dccRunMarkers.Count);
    }

    /// <summary>Deferred DCC clears dropped because the image was drawn to since.</summary>
    public long TakeDccClearsDropped() => Interlocked.Exchange(ref _dccClearsDropped, 0);

    // The metadata settled to something that is not a clear: there is no deferred clear left.
    private void ForgetDeferredDccSlice(ResourceSlotIdentifier image, ulong address)
    {
        if (_deferredDccSlices.Count == 0)
        {
            return;
        }

        using var held = _lock.Hold();
        RemoveDccDeferralLocked(image, address);
    }

    /// <summary>A lookup found the keys settled, with no clear due. Caller holds the lock.</summary>
    private void RemoveDccDeferralLocked(ResourceSlotIdentifier image, ulong address)
    {
        if (_deferredDccSlices.Remove((image, address)))
        {
            Epochs.NoteDccSettled();
        }
    }

    // Clear-code fills of DCC metadata that run as recorded GPU work, by metadata address.
    // While such a fill is still in flight its bytes cannot be read back, so a lookup
    // would defer the clear and the draws that follow land on the uncleared surface —
    // which is how OCTOPATH TRAVELER II's separate translucency kept every frame's
    // particles and drew them as trails across the traveler map. The fill is recorded
    // in submission order before the lookup, so the code it stores is the metadata's
    // content by the time the clear executes. A record lasts until any other store
    // reaches its range; AwaitingOwnWrite lets the fill's own dispatch, bound right
    // after it was absorbed, through.
    private readonly Dictionary<ulong, RecordedDccFill> _recordedDccFills = new();

    private struct RecordedDccFill
    {
        public ulong Size;
        public byte Code;
        public bool AwaitingOwnWrite;
    }

    // The recorded fills by the 4 KiB page their start is on, and the largest one ever recorded: a store
    // reaches a fill only if the fill starts less than that size below the store's first byte, or inside
    // the store, so a store over pages none of those starts is on reaches none, without the walk over every
    // fill that each GPU store and each slice lookup made (a frame leaves hundreds). The sizes only grow,
    // so the bound only loosens. SHARPEMU_METAL_V2_DCC_CLAIM_INDEX=0 walks them all, as before.
    private readonly Dictionary<ulong, int> _recordedDccFillPages = new();
    private readonly MetalStartBlocks _recordedDccFillBlocks = new();
    private ulong _recordedDccFillMaxSize;

    // Caller holds the lock.
    private void SetRecordedDccFillLocked(ulong address, RecordedDccFill fill)
    {
        if (_recordedDccFills.ContainsKey(address))
        {
            UnindexRecordedDccFillLocked(address);
        }

        _recordedDccFills[address] = fill;
        _recordedDccFillBlocks.Add(address);
        System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(
            _recordedDccFillPages, address >> DccClaimPageShift, out _)++;
        _recordedDccFillMaxSize = Math.Max(_recordedDccFillMaxSize, fill.Size);
    }

    // Caller holds the lock.
    private void RemoveRecordedDccFillLocked(ulong address)
    {
        if (_recordedDccFills.Remove(address))
        {
            UnindexRecordedDccFillLocked(address);
        }
    }

    private void UnindexRecordedDccFillLocked(ulong address)
    {
        var page = address >> DccClaimPageShift;
        ref var count = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrNullRef(_recordedDccFillPages, page);
        _recordedDccFillBlocks.Remove(address);
        if (!System.Runtime.CompilerServices.Unsafe.IsNullRef(ref count) && --count <= 0)
        {
            _recordedDccFillPages.Remove(page);
        }
    }

    // Whether a recorded fill may reach the range; false only when none does. Caller holds the lock.
    private bool MayHoldRecordedDccFill(ulong address, ulong size)
    {
        if (_recordedDccFills.Count == 0)
        {
            return false;
        }

        if (!DccClaimIndexEnabled || size == 0 || address + (size - 1) < address)
        {
            return true;
        }

        var lowestStart = address >= _recordedDccFillMaxSize ? address - (_recordedDccFillMaxSize - 1) : 0;
        if (!_recordedDccFillBlocks.MayHold(lowestStart, address + (size - 1)))
        {
            return false;
        }

        var first = lowestStart >> DccClaimPageShift;
        var last = (address + (size - 1)) >> DccClaimPageShift;
        if (last - first >= DccClaimIndexMaxPages)
        {
            return true;
        }

        for (var page = first; page <= last; page++)
        {
            if (_recordedDccFillPages.ContainsKey(page))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Caller holds the lock.</summary>
    private void RecordDccFillLocked(ulong address, ulong size, byte code, bool record, bool awaitsOwnWrite = true)
    {
        CutRecordedDccFillsLocked(address, size);
        if (record)
        {
            ForgetDccRunMarkersLocked(null, address, size);
            SetRecordedDccFillLocked(address, new RecordedDccFill { Size = size, Code = code, AwaitingOwnWrite = awaitsOwnWrite });
            Epochs.NoteDccChanged();
        }
    }

    /// <summary>
    /// A recorded GPU store reached this range. The store a fill's own dispatch makes
    /// keeps that fill; every other one replaces whatever the fill stored there, and nothing around it.
    ///
    /// Caller holds the lock.
    /// </summary>
    private void NoteRecordedDccStoreLocked(ulong address, ulong size)
    {
        if (!MayHoldRecordedDccFill(address, size))
        {
            return;
        }

        // Enumerated in place, not over a copy: this runs for every GPU store. Removing the
        // current entry and writing a value through its reference leave the enumeration valid.
        foreach (var (start, fill) in _recordedDccFills)
        {
            if (address >= start + fill.Size || start >= address + size)
            {
                continue;
            }

            if (fill.AwaitingOwnWrite && address >= start && address + size <= start + fill.Size)
            {
                System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrNullRef(_recordedDccFills, start).AwaitingOwnWrite = false;
                Epochs.NoteDccChanged();
                continue;
            }

            CutRecordedDccFillsLocked(address, size);
            return;
        }
    }

    // Ends what recorded fills leave in the range; what they leave around it stays recorded. settled: a lookup found their work
    // completed; otherwise something was stored over them. Caller holds the lock.
    private void CutRecordedDccFillsLocked(ulong address, ulong size, bool settled = false)
    {
        if (!MayHoldRecordedDccFill(address, size))
        {
            return;
        }

        var end = address + size;
        List<(ulong Address, RecordedDccFill Fill)>? around = null;
        foreach (var (start, fill) in _recordedDccFills)
        {
            var fillEnd = start + fill.Size;
            if (address >= fillEnd || start >= end)
            {
                continue;
            }

            if (start < address)
            {
                (around ??= []).Add((start, fill with { Size = address - start }));
            }

            if (fillEnd > end)
            {
                (around ??= []).Add((end, fill with { Size = fillEnd - end }));
            }

            RemoveRecordedDccFillLocked(start);
            if (settled)
            {
                Epochs.NoteDccSettled();
            }
            else
            {
                Epochs.NoteDccChanged();
            }
        }

        foreach (var (start, fill) in around ?? [])
        {
            SetRecordedDccFillLocked(start, fill);
        }
    }

    /// <summary>
    /// The host wrote a metadata fill recorded with <see cref="RecordDccFill"/>: the next store there is not the fill's own.
    /// What the fill left is recorded again. The host's store counts as the CPU's, which ends the record of keys a lookup
    /// watches; yet a shader with a table of device addresses may write anywhere and names no range, so a lookup after one
    /// finds the keys pending, and the record is all that says what they hold.
    /// </summary>
    public void NoteDccFillWritten(ulong address, ulong size, uint fillValue)
    {
        var code = (byte)fillValue;
        if (!IsValidRange(address, size) || !IsDccClearFill(fillValue))
        {
            return;
        }

        using var held = _lock.Hold();
        RecordDccFillLocked(address, size, code, record: true, awaitsOwnWrite: false);
        WatchMetadataLocked(address, size);
    }

    private static bool IsDccClearFill(uint fillValue) =>
        (byte)fillValue is var code && fillValue == code * 0x01010101u &&
        (code is 0x00 or 0x20 or 0x40 or 0x80 or 0xc0 || NativeColorClear.IsBlockFirstElement(code, cmask: false));

    /// <summary>
    /// The clear code a recorded fill leaves in one metadata slice whose bytes are still
    /// being written.
    ///
    /// Caller holds the lock.
    /// </summary>
    private bool TryFindRecordedDccFillLocked(ulong address, ulong size, out byte code)
    {
        code = 0;
        if (!MayHoldRecordedDccFill(address, size))
        {
            return false;
        }

        foreach (var (start, fill) in _recordedDccFills)
        {
            if (address >= start && address + size <= start + fill.Size)
            {
                code = fill.Code;
                return true;
            }
        }

        return false;
    }

    private enum DccClearDecision
    {
        Apply,
        Repeat,
        Drop,
        Late,
    }

    /// <summary>
    /// Claims a uniform clear for this slice and decides what becomes of it: applied,
    /// already applied, or dropped because the image was written after the clear was
    /// deferred. A dropped clear stays claimed, so later lookups do not apply it either.
    /// The scan around it runs outside the cache lock — it reads guest backing — so the
    /// claim takes the lock itself.
    /// </summary>
    private DccClearDecision DecideDccClear(
        ResourceSlotIdentifier image, ulong address, ulong size, byte code, long imageWriteSequence, long layerWriteSequence,
        ImageRole role, bool expands, GpuFormat format, uint layer)
    {
        using var held = _lock.Hold();
        var deferred = _deferredDccSlices.Remove((image, address), out var deferredAt);
        if (deferred)
        {
            Epochs.NoteDccSettled();
        }

        if (!TryClaimMaterializedDccLocked(image, address, size, code))
        {
            return IsClearOfAnotherClassDueLocked(image, address, code, format, layer) ? DccClearDecision.Apply : DccClearDecision.Repeat;
        }

        // A fast clear stands for the surface as it was when its keys were written. When the host wrote them and the GPU
        // wrote this layer after that, the lookup comes late: the clear was due before those writes, and applying it now
        // would erase them (a G-buffer written by a prepass after its keys were filled). The keys are consumed (the claim
        // stands) without the clear (upstream 3b5896ee4, GuestImageCache.Metadata MaterializeDccClear).
        var keys = _dccKeyFills.Count == 0 ? -1 : _dccKeyFills.Newest(address, size);
        // Not key 0x10: its colour is what those writes stored, whichever came first (upstream has no such rule for it).
        var late = keys >= 0 && layerWriteSequence > keys && !expands;
        // The claim consumes the keys and their record; a display surface keeps the record for its next lookup.
        if (keys >= 0 && role != ImageRole.DisplaySurface)
        {
            _dccKeyFills.Forget(address, size);
        }

        if (late)
        {
            MetalImageEpochs.NoteOwnChangeSettled();
            return DccClearDecision.Late;
        }

        // The same for a deferral, unless the surface was drawn with these keys since: that draw changed them on the console.
        if (deferred && imageWriteSequence > deferredAt.WriteSequence && (!expands || deferredAt.Drawn))
        {
            MetalImageEpochs.NoteOwnChangeSettled();
            return DccClearDecision.Drop;
        }

        return DccClearDecision.Apply;
    }

    // The clear keys host fills wrote (RecordDccFill, TryAbsorbDccFill) that no lookup has consumed, with the GPU write
    // sequence current then. A record lasts until a lookup consumes its keys, a newer fill replaces it, or a CPU write ends
    // it; keys the CPU wrote have none. Caller holds the lock, except for MayTouchPages.
    private readonly DccKeyFillRanges _dccKeyFills = new();
    private long _dccLateClearsSkipped;

    /// <summary>Host-filled DCC clears not applied because the GPU wrote the surface after the fill.</summary>
    public long TakeDccLateClearsSkipped() => Interlocked.Exchange(ref _dccLateClearsSkipped, 0);

    private void NoteDccKeyFillLocked(ulong address, ulong size) =>
        _dccKeyFills.Note(address, size, MetalCachedImage.CurrentGpuWriteSequence);

    // A CPU write over keys a host fill wrote makes them the CPU's, so their clear is current at the next lookup. The
    // write leaves its unit writable without another notification, so the records end on that unit.
    private void ForgetDccKeyFillsForCpuWriteLocked(ulong address, ulong size)
    {
        if (_dccKeyFills.Count == 0)
        {
            return;
        }

        var (first, end) = MetadataReach(address, Math.Max(size, 1UL), exact: true);
        _dccKeyFills.Forget(first, end - first);
    }

    private void WatchMetadataLocked(ulong address, ulong size)
    {
        if (_watchingStopped || size == 0 || address > ulong.MaxValue - size - MetadataUnitBytes)
        {
            return;
        }

        var (begin, end) = MetadataReach(address, size, exact: true);
        // Pages the watches already cover, as one watch or several side by side, are watched: a
        // claim taken again over a slice whose watch stands no longer scans every watch for one
        // that holds it whole.
        if (SpanCovers(_metadataWatchSnapshot, begin, end))
        {
            return;
        }

        // The snapshot is the union of the watches, republished under the lock at every change:
        // a range it misses meets no watch, and the dictionary is scanned only when it does.
        // The scans collect into a reused list instead of copying the dictionary: a copy per
        // call was a large object, and with OnMetadataCpuWriteLocked's Black Myth: Wukong
        // collected garbage twice as often.
        if (AnySpanOverlaps(_metadataWatchSnapshot, begin, end - begin))
        {
            var scratch = _metadataWatchScratch;
            scratch.Clear();
            foreach (var (watchBegin, watchSize) in _metadataWatches)
            {
                if (watchBegin <= begin && end <= watchBegin + watchSize)
                {
                    return;
                }

                if (watchBegin < end && begin < watchBegin + watchSize)
                {
                    scratch.Add((watchBegin, watchSize));
                }
            }

            // A watch the new range partly overlaps is replaced by the union, so each page
            // carries at most one count from here. Watches are disjoint, so only those that
            // meet the new range can meet the union.
            foreach (var (watchBegin, watchSize) in scratch)
            {
                _pages.RemoveWatch(watchBegin, watchSize, blockReads: false);
                _metadataWatches.Remove(watchBegin);
                begin = Math.Min(begin, watchBegin);
                end = Math.Max(end, watchBegin + watchSize);
            }
        }

        _metadataWatches[begin] = end - begin;
        // Published before the page guard takes the watch: a store that faults on it
        // must see the range, or the fast path would turn the fault away.
        PublishMetadataWatchesLocked();
        _pages.AddWatch(begin, end - begin, blockReads: false);
    }

    // A CPU store reached a watched metadata range: the claims over it are forgotten
    // and the watch is released so the store can land. An exact store lands without the
    // page being opened; any other opens it, for the watches beside it too
    // (MetalImageCache.MetadataPages.cs).
    private bool OnMetadataCpuWriteLocked(ulong address, ulong size, bool exact)
    {
        ForgetDccKeyFillsForCpuWriteLocked(address, size);
        if (_metadataWatches.Count == 0 || size == 0)
        {
            return false;
        }

        var (writtenBegin, writtenEnd) = MetadataReach(address, size, exact: true);
        var (begin, end) = MetadataReach(address, size, exact);
        var hit = false;
        // The union snapshot answers a store that meets no watch; the rest scan the dictionary
        // into the reused list (see WatchMetadataLocked).
        if (!AnySpanOverlaps(_metadataWatchSnapshot, begin, end - begin))
        {
            return false;
        }

        var scratch = _metadataWatchScratch;
        scratch.Clear();
        foreach (var (watchBegin, watchSize) in _metadataWatches)
        {
            if (watchBegin < end && begin < watchBegin + watchSize)
            {
                scratch.Add((watchBegin, watchSize));
            }
        }

        foreach (var (watchBegin, watchSize) in scratch)
        {
            hit = true;
            if (watchBegin >= writtenEnd || writtenBegin >= watchBegin + watchSize)
            {
                OpenMetadataWatchLocked(watchBegin, watchSize, begin, end);
                continue;
            }

            EndMetadataWatchLocked(watchBegin, watchSize);
        }

        if (hit)
        {
            PublishMetadataWatchesLocked();
            // A target that is drawn to again without a lookup would miss a clear.
            Epochs.NoteDccChanged();
        }

        return hit;
    }

    private void RegisterDccMetadata(in ImageDescription description)
    {
        var address = description.Metadata.Range.Address;
        if (!_surfaceMetadata.TryGetValue(address, out var metadata))
        {
            metadata = new SurfaceMetadata { Kind = SurfaceMetadataKind.Dcc };
            _surfaceMetadata.Add(address, metadata);
            var bytes = Math.Max(description.DccSliceSize * description.TransferLayers, 1);
            if (MayHaveHtile(address, bytes))
            {
                // The words are a colour surface's keys from here on.
                ForgetReleasedHtilesLocked(address, bytes);
            }
        }
        else if (metadata.Kind == SurfaceMetadataKind.PendingDcc)
        {
            metadata.Kind = SurfaceMetadataKind.Dcc;
        }
        else if (metadata.Kind != SurfaceMetadataKind.Dcc)
        {
            return;
        }

        metadata.Size = Math.Max(metadata.Size, description.DccSliceSize * description.TransferLayers);
        WatchMetadataLocked(address, metadata.Size);
    }

    // imageLayer: the layer of the image slice 0 of the words belongs to (a surface that starts partway into a cached array).
    private void RegisterHtileMetadata(in ImageDescription description, ResourceSlotIdentifier image, uint imageLayer, uint imageLayers)
    {
        var address = description.Metadata.Range.Address;
        if (!_surfaceMetadata.TryGetValue(address, out var metadata))
        {
            var registered = new SurfaceMetadata
            {
                Kind = SurfaceMetadataKind.HTile,
                ClearMask = RegisteredHtileClearMaskLocked(address, in description, "none"),
                Size = description.Metadata.Range.Size,
                SliceCount = description.Resources.Layers,
                HasStencil = description.HasStencil,
            };
            _surfaceMetadata.Add(address, registered);
            NoteHtileImageLocked(address, registered, registered: true, image, imageLayer, imageLayers);
            NoteHtileClearPendingLocked();
            ApplyMaskedHtileDepthClearLocked(address, registered);
            return;
        }

        // Transient memory reused: metadata another surface registered here (a colour target's
        // DCC) is this depth target's HTILE now, and the clear state it carried is not this one's.
        var reused = metadata.Kind != SurfaceMetadataKind.HTile;
        if (metadata.Kind != SurfaceMetadataKind.HTile)
        {
            metadata.ClearMask = RegisteredHtileClearMaskLocked(address, in description, metadata.Kind.ToString());
            metadata.Kind = SurfaceMetadataKind.HTile;
            metadata.FillValue = 0xffffffff;
            metadata.FillSize = 0;
            // Nor is the depth clear value of the last bind (MetalImageCache.SampledDepthClear.cs).
            metadata.HasDepthClearValue = false;
            NoteHtileClearPendingLocked();
        }

        if (metadata.Kind == SurfaceMetadataKind.HTile)
        {
            metadata.Size = description.Metadata.Range.Size;
            metadata.SliceCount = description.Resources.Layers;
            metadata.HasStencil = description.HasStencil;
            NoteHtileImageLocked(address, metadata, reused, image, imageLayer, imageLayers);
            ApplyMaskedHtileDepthClearLocked(address, metadata);
        }
    }

    public bool IsMetadata(ulong address)
    {
        using var held = _lock.Hold();
        return _surfaceMetadata.TryGetValue(address, out var found) && found.Kind != SurfaceMetadataKind.PendingDcc;
    }

    /// <summary>
    /// Whether a binding of <paramref name="size"/> bytes at the address spans the metadata
    /// surface registered there. A surface whose size is not known is answered by its
    /// address alone, as <see cref="IsMetadata"/> does.
    /// </summary>
    public bool CoversMetadata(ulong address, ulong size)
    {
        using var held = _lock.Hold();
        return _surfaceMetadata.TryGetValue(address, out var found) && found.Kind != SurfaceMetadataKind.PendingDcc &&
            (found.Size == 0 || size >= found.Size);
    }

    public bool IsMetadataCleared(ulong address, uint slice, out uint fillValue)
    {
        using var held = _lock.Hold();
        return IsMetadataClearedLocked(address, slice, out fillValue);
    }

    /// <summary>As above, for a caller that already holds the lock.</summary>
    private bool IsMetadataClearedLocked(ulong address, uint slice, out uint fillValue)
    {
        fillValue = 0;
        // An HTILE tracks every slice of a deep array; other metadata covers 32.
        if (!_surfaceMetadata.TryGetValue(address, out var found) ||
            found.Kind == SurfaceMetadataKind.PendingDcc || (slice >= 32 && found.Kind != SurfaceMetadataKind.HTile))
        {
            return false;
        }

        fillValue = found.FillValue;
        return found.IsSliceClear(slice);
    }

    public bool IsMetadataCleared(ulong address, uint slice) => IsMetadataCleared(address, slice, out _);

    public bool SetMetadataSlice(ulong address, uint slice, bool isClear)
    {
        using var held = _lock.Hold();
        return SetMetadataSliceLocked(address, slice, isClear);
    }

    /// <summary>As above, for a caller that already holds the lock.</summary>
    private bool SetMetadataSliceLocked(ulong address, uint slice, bool isClear)
    {
        if (!_surfaceMetadata.TryGetValue(address, out var found) ||
            found.Kind == SurfaceMetadataKind.PendingDcc || (slice >= 32 && found.Kind != SurfaceMetadataKind.HTile))
        {
            return false;
        }

        found.SetSliceClear(slice, isClear);
        if (isClear && found.Kind == SurfaceMetadataKind.HTile)
        {
            NoteHtileClearPendingLocked();
        }

        if (slice == 0 && found.Kind == SurfaceMetadataKind.HTile)
        {
            // Taken or replaced: a masked clear does not come back at the next registration (MetalImageCache.Htile.cs).
            _maskedHtileDepthClears.Remove(address);
        }

        return true;
    }

    // Whether an HTile word shows the tile as cleared, by its ZMask (bits 0-3): 0 is the clear code, 13 an expanded tile that
    // holds the clear value. 15 is an expanded tile whose depth is in memory, and the others say how a tile is compressed.
    private static bool HtileReadsAsClear(uint word) => (word & 0xF) is 0 or 13;

    // A broad clear applies to CMask, FMask and HTile; DCC needs a validated fill value. An HTile fill with a word that is no
    // clear is refused: it has to be made, and NoteHtileWritten then drops the marks of earlier clears. With its size, an HTile
    // fill clears the slices it covers whole and no others.
    public bool ClearMetadata(ulong address, uint? word = null, ulong size = 0)
    {
        using var held = _lock.Hold();
        // A broad clear of DCC metadata is the guest clearing it again, whether or not
        // the clear can be applied here.
        ReArmMaterializedDccLocked(
            address, _surfaceMetadata.TryGetValue(address, out var existing) ? Math.Max(existing.Size, 1) : 1);
        if (!_surfaceMetadata.TryGetValue(address, out var found) ||
            found.Kind is SurfaceMetadataKind.PendingDcc or SurfaceMetadataKind.Dcc ||
            (found.Kind == SurfaceMetadataKind.HTile && word is { } stored && !HtileReadsAsClear(stored)))
        {
            return false;
        }

        if (found is { Kind: SurfaceMetadataKind.HTile, SliceSize: not 0 } && size != 0)
        {
            return ClearHtileSlicesLocked(address, size, filled: word is not null, stencil: (word & HtileStencilField) == 0);
        }

        var newlyClear = found.ClearMask != uint.MaxValue;
        found.ClearMask = uint.MaxValue;
        _maskedHtileDepthClears.Remove(address);
        if (newlyClear && found.Kind == SurfaceMetadataKind.HTile)
        {
            NoteHtileClearPendingLocked();
            NoteImageSetMoved();
        }

        return true;
    }

    /// <summary>
    /// A dispatch read and rewrote the HTile words at [address, address + size) in place so that every tile's ZMask is zero:
    /// the depth surface behind them loads as cleared at its next bind, with the clear value its target has then. Not for a
    /// surface with stencil, whose words say more than the depth, and not for a fill that leaves some of the words.
    /// </summary>
    public bool ClearRewrittenHtile(ulong address, ulong size)
    {
        using var held = _lock.Hold();
        if (!_surfaceMetadata.TryGetValue(address, out var found) || found.Kind != SurfaceMetadataKind.HTile)
        {
            // No depth target named it yet, and the dispatch's own store was just noted as data: the surface that registers
            // starts cleared if these are all of its words (RegisteredHtileClearMaskLocked).
            if (_unregisteredHtileStores.TryGetValue(address, out var store))
            {
                _unregisteredHtileStores[address] = store with { ClearedBytes = size };
            }

            ClearReleasedHtilesLocked(address, size, keepStencil: true);
            return false;
        }

        if (found.Invalidated || found.HasStencil || found.Size == 0 || size < found.Size)
        {
            return false;
        }

        return ClearHtileSlicesLocked(address, size, filled: true, stencil: false);
    }

    /// <summary>
    /// A dispatch stored into the HTILE registered at the address. Whatever it wrote is
    /// what the hardware reads, not a clear: UE5's Nanite depth export writes the material
    /// depth and its HTILE after a memset of that HTILE was taken for a clear, and the
    /// mark left by the memset loaded the material depth as zero. Every slice under the bytes stored
    /// (all from the address on, when <paramref name="size"/> is 0) drops its mark, also when the store
    /// names the slice by its own address; DCC keeps its own tracking.
    /// </summary>
    public bool NoteHtileWritten(ulong address, ulong size = 0)
    {
        using var held = _lock.Hold();
        if (!_surfaceMetadata.TryGetValue(address, out var found) || found.Kind != SurfaceMetadataKind.HTile)
        {
            // Not an HTILE (yet): a depth target may still name it one before the frame is out.
            NoteUnregisteredHtileStoreLocked(address);
            var layerDropped = NoteHtileSlicesWrittenLocked(address, size);
            if (SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile && _everHtileAddresses.Contains(address))
            {
                Console.Error.WriteLine($"[METAL-V2][HTILE] store-unregistered htile=0x{address:X16} kind={(found is null ? "none" : found.Kind.ToString())}");
            }

            return layerDropped;
        }

        // The guest's words replace whatever the host would generate (MetalImageCache.Htile.cs).
        _maskedHtileDepthClears.Remove(address);
        return NoteHtileSlicesWrittenLocked(address, size);
    }

    /// <summary>
    /// A dispatch stored clear codes into the buffer at the address: whatever it held before,
    /// a surface registered over it now starts cleared, as one registered fresh does.
    /// </summary>
    public void NoteHtileCleared(ulong address)
    {
        using var held = _lock.Hold();
        _unregisteredHtileStores.Remove(address);
        ClearReleasedHtilesLocked(address, size: null, keepStencil: false);
        if (_surfaceMetadata.TryGetValue(address, out var found) && found.Kind == SurfaceMetadataKind.HTile)
        {
            found.ClearStale(uint.MaxValue);
        }
        if (SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile && _everHtileAddresses.Contains(address))
        {
            Console.Error.WriteLine($"[METAL-V2][HTILE] clear-codes htile=0x{address:X16}");
        }
    }

    // Every address an HTILE was registered at (SHARPEMU_TRACE_HTILE only).
    private readonly HashSet<ulong> _everHtileAddresses = new();

    // Buffers a running dispatch stored data into before any depth target registered metadata
    // there, by address, stamped with the order of the stores. UE5's RDG places the material
    // depth at a new transient address now and then, and its Nanite depth export writes that
    // depth's HTILE before the material pass registers it: registered as cleared, the frame lost
    // every Nanite material (Black Myth: Wukong's trunks, rocks and ground blinking out). Only
    // the last stores count, so one long before cannot vouch for a surface placed there since.
    private readonly Dictionary<ulong, UnregisteredHtileStore> _unregisteredHtileStores = new();

    // ClearedBytes: the last of them zeroed every tile's ZMask in place over this many bytes (ClearRewrittenHtile), or 0. Filled:
    // it was a fill of one clear word (NoteHtileFill), which leaves nothing of the old words for a surface with stencil either.
    private readonly record struct UnregisteredHtileStore(long Stamp, ulong ClearedBytes, bool Filled);

    private readonly HashSet<ulong> _loggedWrittenHtileRegistrations = new();
    private long _unregisteredHtileStoreCount;
    private const long UnregisteredHtileStoreWindow = 8192;

    // The clear state an HTILE starts with when a depth target first names it: cleared, as a
    // fresh surface is, unless one of the last dispatches stored data there.
    private uint RegisteredHtileClearMaskLocked(ulong address, in ImageDescription description, string replaced)
    {
        if (SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile)
        {
            _everHtileAddresses.Add(address);
        }

        if (!_unregisteredHtileStores.Remove(address, out var store) ||
            _unregisteredHtileStoreCount - store.Stamp >= UnregisteredHtileStoreWindow ||
            ((store.Filled || !description.HasStencil) && description.Metadata.Range.Size != 0 && store.ClearedBytes >= description.Metadata.Range.Size))
        {
            if (SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile)
            {
                Console.Error.WriteLine($"[METAL-V2][HTILE] registered cleared htile=0x{address:X16} replaced={replaced}");
            }

            return description.HtileClearMask;
        }

        if (_loggedWrittenHtileRegistrations.Add(address) || SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][INFO] An HTILE a dispatch wrote before any depth target named it starts as written: " +
                $"htile=0x{address:X16} replaced={replaced}.");
        }

        return 0;
    }

    private void NoteUnregisteredHtileStoreLocked(ulong address)
    {
        var stamp = ++_unregisteredHtileStoreCount;
        _unregisteredHtileStores[address] = new UnregisteredHtileStore(stamp, 0, false);
        if (_unregisteredHtileStores.Count <= 2 * UnregisteredHtileStoreWindow)
        {
            return;
        }

        var stale = new List<ulong>();
        foreach (var (candidate, at) in _unregisteredHtileStores)
        {
            if (stamp - at.Stamp >= UnregisteredHtileStoreWindow)
            {
                stale.Add(candidate);
            }
        }

        foreach (var candidate in stale)
        {
            _unregisteredHtileStores.Remove(candidate);
        }
    }

    public bool OverlapsDccMetadata(ulong address, ulong size)
    {
        using var held = _lock.Hold();
        foreach (var (start, metadata) in _surfaceMetadata)
        {
            if (metadata.Kind == SurfaceMetadataKind.Dcc && metadata.Size != 0 &&
                address < start + metadata.Size && start < address + size)
            {
                return true;
            }
        }

        foreach (var (start, metadataSize) in _adoptedDccMetadata)
        {
            if (address < start + metadataSize && start < address + size)
            {
                return true;
            }
        }

        return false;
    }

    // The DCC metadata ranges images took with their size, by address. Adoption takes such
    // metadata out of _surfaceMetadata — its slices are read for a clear instead — so this
    // is what still knows the range is metadata when the guest fills it again. Entries
    // outlive their images: a stale one only lets a later fill of those bytes run on the
    // host with its code recorded, which writes the same bytes a dispatch would.
    private readonly Dictionary<ulong, ulong> _adoptedDccMetadata = new();

    /// <summary>
    /// A fill of known DCC metadata that runs on the host, by the CPU or a blit. Its code
    /// is what the metadata holds once the fill lands, so a lookup that meets the bytes
    /// still in flight takes the clear from here instead of deferring it — a deferred
    /// clear is dropped once the target is drawn, which left Demon's Souls' UI layer
    /// holding whatever the overlapping HDR target had put in its memory.
    /// </summary>
    public void RecordDccFill(ulong address, ulong size, uint fillValue)
    {
        if (!IsValidRange(address, size))
        {
            return;
        }

        using var held = _lock.Hold();
        ReArmMaterializedDccLocked(address, size);
        RecordDccFillLocked(address, size, (byte)fillValue, IsDccClearFill(fillValue));
        NoteDccKeyFillLocked(address, size);
    }

    public bool TryAbsorbDccFill(ulong address, ulong size, uint fillValue)
    {
        if (!IsValidRange(address, size))
        {
            return false;
        }

        // A DCC fill repeats one byte code; only the known deferred-clear codes count as clear.
        var code = (byte)fillValue;
        var dccClearMask = fillValue != code * 0x01010101u ? 0u : code switch
        {
            0x00 or 0x20 or 0x40 or 0x80 or 0xc0 => uint.MaxValue,
            _ => 0u,
        };
        using var held = _lock.Hold();
        // A guest fill of this metadata is the guest asking for the clear again.
        ReArmMaterializedDccLocked(address, size);
        NoteDccKeyFillLocked(address, size);
        _surfaceMetadata.TryGetValue(address, out var found);
        // Only a fill this returns false for runs as written; one tracked here never does.
        RecordDccFillLocked(
            address, size, code, IsDccClearFill(fillValue) && (found is null || found.Kind == SurfaceMetadataKind.PendingDcc));
        if (found is null)
        {
            // The fill may precede color-target discovery; a pending entry stays
            // invisible to the metadata queries until the target classifies it.
            _surfaceMetadata.Add(address, new SurfaceMetadata
            {
                Kind = SurfaceMetadataKind.PendingDcc,
                ClearMask = dccClearMask,
                FillValue = fillValue,
                FillSize = size,
            });
            return false;
        }

        if (found.Kind == SurfaceMetadataKind.PendingDcc)
        {
            found.ClearMask = dccClearMask;
            found.FillValue = fillValue;
            found.FillSize = size;
            return false;
        }

        if (found.Kind == SurfaceMetadataKind.Dcc)
        {
            found.ClearMask = dccClearMask;
            found.FillValue = fillValue;
            found.FillSize = size;
            return true;
        }

        return false;
    }

    /// <summary>
    /// The image takes the DCC metadata a request names, in the lookup's own hold. True
    /// when its slices are then to be scanned for a clear by MaterializeDccClear, with
    /// the image's GPU write sequence as it stood before that scan. Caller holds the lock.
    /// </summary>
    private bool AdoptDccMetadataLocked(
        ResourceSlotIdentifier imageIdentifier, in ImageRequest request, out long imageWriteSequence, ref Span<long> layerWrites)
    {
        imageWriteSequence = 0;
        var buffer = layerWrites;
        layerWrites = default;
        if (request.Description.Metadata.Kind != MetadataKind.Dcc ||
            _slots.TryGet(imageIdentifier) is not { } found)
        {
            return false;
        }

        ref readonly var description = ref request.Description;
        var range = description.Metadata.Range;
        // Taken before this lookup clears anything: its own clears are not draws.
        imageWriteSequence = found.GpuWriteSequence;
        if (!MetalImageEpochs.SameMetadata(in found.Description.Metadata, in description.Metadata))
        {
            found.Description.Metadata = description.Metadata;
            found.BumpBindingVersion();
            Epochs.NoteShapeChanged();
        }
        if (range.Size == 0 || description.Resources.Levels != 1 || found.Description.Resources.Levels != 1)
        {
            return false;
        }

        // Each scanned slice's GPU write order (a view layer, or a depth slice of a volume viewed whole) before the scan
        // clears anything, for the late rule (DecideDccClear; upstream MaterializeDccClear writtenBefore). Taken on every
        // scan, as upstream: a fill noted between this hold and the scan still finds its slice's own order. Into the
        // caller's stack buffer: no allocation on the lookup path unless a request scans more slices than it holds.
        var volume = description.IsVolume && request.View.Type == GpuImageViewType.Type3D;
        var firstSlice = volume ? 0u : request.View.BaseLayer;
        var slices = volume ? description.Extent.Depth : request.View.LayerCount;
        if (slices != 0)
        {
            layerWrites = slices <= buffer.Length ? buffer[..(int)slices] : new long[slices];
            for (var index = 0u; index < slices; index++)
            {
                layerWrites[(int)index] = found.LayerWriteSequence(firstSlice + index);
            }
        }

        _surfaceMetadata.Remove(range.Address);
        _adoptedDccMetadata[range.Address] = Math.Max(
            range.Size, _adoptedDccMetadata.TryGetValue(range.Address, out var adopted) ? adopted : 0);
        return true;
    }

    /// <summary>
    /// A uniform DCC key over a whole slice means the surface is logically cleared to
    /// one color. The texture takes that color and the metadata becomes uncompressed,
    /// which is what makes the following draws and texture reads see the clear.
    /// </summary>
    private void MaterializeDccClear(
        ResourceSlotIdentifier imageIdentifier, in ImageRequest request, uint metadataBaseLayer, long imageWriteSequence,
        ReadOnlySpan<long> layerWrites = default)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.DccClearScan);
        ref readonly var description = ref request.Description;
        var range = description.Metadata.Range;
        var layers = description.TransferLayers;
        const ulong MetadataBlockSize = 0x1000;
        if (!ImageDescription.IsValidRange(range) || range.Address % MetadataBlockSize != 0 || layers == 0 ||
            range.Size % layers != 0 || (range.Size / layers) % MetadataBlockSize != 0)
        {
            MetalV2Diagnostics.WarnOnce(
                "dcc-slices",
                $"DCC metadata is not aligned 4 KiB slices; the deferred clear is ignored: address=0x{range.Address:X16} " +
                $"size=0x{range.Size:X} layers={layers}.");
            return;
        }

        var view = request.View;
        var volume = description.IsVolume && view.Type == GpuImageViewType.Type3D;
        var first = volume ? 0u : metadataBaseLayer;
        var imageFirst = volume ? 0u : view.BaseLayer;
        var count = volume ? description.Extent.Depth : view.LayerCount;
        if (first >= layers || count == 0 || count > layers - first)
        {
            return;
        }

        WatchOpenedMetadata(range.Address, range.Size);
        var sliceSize = range.Size / layers;
        // Slices whose claim stands are repeats before anything is read: no pending-write
        // query and no read of their bytes (see _standingDccClaims). Under the verify mode
        // they take the full path too, and its answer is compared with the claim's.
        const int StackSlices = 256;
        Span<bool> standing = count <= StackSlices ? stackalloc bool[StackSlices] : new bool[count];
        Span<byte> standingCodes = count <= StackSlices ? stackalloc byte[StackSlices] : new byte[count];
        standing = standing[..(int)count];
        standing.Clear();
        var standingCount = DccClaimFirst
            ? ProbeStandingDccClaims(imageIdentifier, request.ColorMetadataFormat, range.Address + sliceSize * first, sliceSize, count, standing, standingCodes)
            : 0;
        var verify = standingCount != 0 && DccClaimFirstVerify;
        if (standingCount != 0 && !verify)
        {
            Interlocked.Add(ref _dccRepeatsSkipped, standingCount);
            if (DccTraceActive)
            {
                for (var slice = 0u; slice < count; slice++)
                {
                    if (standing[(int)slice])
                    {
                        TraceDcc(imageIdentifier, in request, range.Address + sliceSize * (first + slice), sliceSize,
                            $"claim-standing code=0x{standingCodes[(int)slice]:X2}");
                    }
                }
            }

            if (standingCount == count)
            {
                return;
            }
        }

        // Which slices recorded work may still be writing, in one walk of the pending writes: Black
        // Myth: Wukong scans thousands of slices a second, and a query per slice walked them all.
        var runStart = range.Address + sliceSize * first;
        Span<bool> pendingSlices = count <= StackSlices ? stackalloc bool[StackSlices] : new bool[count];
        pendingSlices = pendingSlices[..(int)count];
        var anyPending = _owner.MarkPendingGpuWrites(runStart, sliceSize, pendingSlices);

        // A run a settled scan found claimed whole is settled by its marker while its first bytes
        // read the same codes (see _dccRunMarkers). The codes read for it serve the scan otherwise.
        Span<byte> codes = count <= StackSlices ? stackalloc byte[StackSlices] : new byte[count];
        codes = codes[..(int)count];
        var markable = DccRunMarkers && !anyPending && !DccClaimFirst && !DccTraceActive;
        var markerGeneration = markable ? Interlocked.Read(ref _dccRunMarkerGeneration) : 0;
        var codesRead = false;
        if (markable && Volatile.Read(ref _dccRunMarkerCount) != 0)
        {
            codesRead = ReadDccCodes(runStart, sliceSize, codes);
            if (codesRead && DccRunMarkerHolds(imageIdentifier, request.ColorMetadataFormat, runStart, sliceSize, codes))
            {
                Interlocked.Add(ref _dccRepeatsSkipped, count);
                Interlocked.Increment(ref _dccRunMarkerHits);
                return;
            }
        }

        var claimedSettled = 0u;

        // Rented on the first slice that is scanned whole.
        byte[]? buffer = null;
        // Adjacent slices that take the same clear are cleared together, as one pass over
        // all of their layers or depth planes. A volume the game clears whole through its
        // metadata is otherwise one pass per plane: UE4's 64-plane translucency volumes are
        // hundreds of passes a frame, each costing far more than its pixels.
        var run = default(DccClearRun);
        try
        {
            Span<byte> firstByte = stackalloc byte[1];
            for (var slice = 0u; slice < count; slice++)
            {
                var claimStands = standing[(int)slice];
                if (claimStands && !verify)
                {
                    continue;
                }

                var address = range.Address + sliceSize * (first + slice);
                // The metadata may still be being written by recorded work; scanning it
                // now reads half-written data, and claiming it would hide the real clear.
                // The deferral is remembered, so a draw that lands before it settles is not
                // wiped by applying it later.
                var pending = pendingSlices[(int)slice];
                // Settled metadata says what it holds through its guest bytes; the first one
                // is read before the lock, which the backing does not need.
                var readable = !pending && (codesRead || _backing.TryReadBacking(address, firstByte));
                byte code;
                var recorded = false;
                var expands = false;
                var clear = default(GpuClearColor);
                string? clearRefusal;
                using (var held = _lock.Hold())
                {
                    if (!pending)
                    {
                        // A slice whose bytes have settled has no further use for a recorded
                        // fill: from then on the guest bytes are what count.
                        CutRecordedDccFillsLocked(address, sliceSize, settled: true);
                        if (!readable)
                        {
                            TraceDcc(imageIdentifier, in request, address, sliceSize, "unreadable");
                            continue;
                        }

                        code = codesRead ? codes[(int)slice] : firstByte[0];
                        codes[(int)slice] = code;
                    }
                    else if (TryFindRecordedDccFillLocked(address, sliceSize, out code))
                    {
                        recorded = true;
                    }
                    else
                    {
                        DeferDccSliceLocked(imageIdentifier, address, sliceSize, imageWriteSequence, request.Role);
                        TraceDcc(imageIdentifier, in request, address, sliceSize, "pending-deferred");
                        continue;
                    }

                    // DCC describes the surface's texel, which a storage binding can reach through an integer view
                    // (upstream ImageRequest.ColorMetadataFormat): the clear is decoded and applied in that format.
                    clearRefusal = FixedDccClearRefusalLocked(imageIdentifier, request.ColorMetadataFormat, code);
                    if (clearRefusal is null &&
                        !PackedClearValue.TryDecodeDccColor(
                            request.ColorMetadataFormat,
                            code * 0x01010101u,
                            description.Metadata,
                            allowClearToRegister: request.Role == ImageRole.ColorTarget,
                            out clear) &&
                        !(expands = NativeColorClear.IsBlockFirstElement(code, cmask: false)))
                    {
                        RemoveDccDeferralLocked(imageIdentifier, address);
                        if (claimStands)
                        {
                            ReportDccClaimFirstMismatch(
                                imageIdentifier, address, standingCodes[(int)slice], $"not-a-clear code=0x{code:X2}");
                        }

                        if (DccTraceActive)
                        {
                            TraceDcc(imageIdentifier, in request, address, sliceSize, $"not-a-clear code=0x{code:X2} recorded={recorded}");
                        }

                        continue;
                    }

                    // A slice already cleared with this code is settled without scanning it
                    // again: every rewrite of the metadata removes the claim, so a claim that
                    // stands means the bytes still hold the clear it was taken for. This is
                    // the repeat DecideDccClear would reach after the scan, deferral and all.
                    if (_materializedDccSlices.Contains((imageIdentifier, address, code)) &&
                        !IsClearOfAnotherClassDueLocked(imageIdentifier, address, code, request.ColorMetadataFormat, imageFirst + slice))
                    {
                        RemoveDccDeferralLocked(imageIdentifier, address);
                        Interlocked.Increment(ref _dccRepeatsSkipped);
                        if (claimStands && code != standingCodes[(int)slice])
                        {
                            ReportDccClaimFirstMismatch(
                                imageIdentifier, address, standingCodes[(int)slice], $"claimed-repeat code=0x{code:X2}");
                        }

                        if (!recorded)
                        {
                            // Read settled and found claimed: from here the claim settles
                            // the slice alone again.
                            StandDccClaimLocked(imageIdentifier, address, code);
                            claimedSettled++;
                        }

                        if (DccTraceActive)
                        {
                            TraceDcc(imageIdentifier, in request, address, sliceSize, $"claimed-repeat code=0x{code:X2} recorded={recorded}");
                        }

                        continue;
                    }

                }

                if (claimStands)
                {
                    // The full path is about to scan a slice the claim would have settled.
                    ReportDccClaimFirstMismatch(
                        imageIdentifier, address, standingCodes[(int)slice], $"unclaimed code=0x{code:X2} recorded={recorded}");
                }

                buffer ??= System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)Math.Min(sliceSize, 64 * 1024)));
                if (!recorded && !IsUniformSlice(address, sliceSize, code, buffer))
                {
                    if (DccTraceEnabled)
                    {
                        TraceDcc(imageIdentifier, in request, address, sliceSize,
                            $"not-uniform code=0x{code:X2} {DescribeDccSlice(address, sliceSize, code)}");
                    }

                    ForgetDeferredDccSlice(imageIdentifier, address);
                    continue;
                }

                if (clearRefusal is not null)
                {
                    ForgetDeferredDccSlice(imageIdentifier, address);
                    ReportFixedDccClearRefused(in request.Description, request.ColorMetadataFormat, address, code, clearRefusal);
                    continue;
                }

                if (expands && NativeColorClear.BlockFirstElementRefusal(in request) is { } refusal)
                {
                    // The keys and the image stay as they are, unclaimed: a lookup that can apply them still does.
                    ForgetDeferredDccSlice(imageIdentifier, address);
                    ReportBlockExpansionRefused(in request.Description, address, refusal);
                    continue;
                }

                // Nothing marks the metadata once it is materialized, so the lookups that
                // follow see the same clear code again — in The Oregon Trail twenty-four
                // times a frame, two render-pass teardowns apiece. The claim remembers
                // what has been done; a rewrite of the metadata re-arms it, so a surface
                // the game clears every frame keeps working.
                var decision = DecideDccClear(imageIdentifier, address, sliceSize, code, imageWriteSequence,
                    slice < layerWrites.Length ? layerWrites[(int)slice] : imageWriteSequence, request.Role, expands,
                    request.ColorMetadataFormat, imageFirst + slice);
                if (DccTraceActive)
                {
                    TraceDcc(imageIdentifier, in request, address, sliceSize, $"decision={decision} code=0x{code:X2} recorded={recorded}");
                }

                if (decision == DccClearDecision.Repeat)
                {
                    Interlocked.Increment(ref _dccRepeatsSkipped);
                    continue;
                }

                if (decision == DccClearDecision.Drop)
                {
                    Interlocked.Increment(ref _dccClearsDropped);
                    continue;
                }

                if (decision == DccClearDecision.Late)
                {
                    Interlocked.Increment(ref _dccLateClearsSkipped);
                    continue;
                }

                if (run.Count != 0 && !run.Extends(imageFirst + slice, in clear, expands))
                {
                    TakeDccRun(imageIdentifier, in view, in request, in run, imageWriteSequence);
                    run = default;
                }

                if (run.Count == 0)
                {
                    run = new DccClearRun(imageFirst + slice, 0, clear, expands) { Keys = address, KeyBytes = sliceSize };
                }

                run.Count++;
            }

            if (run.Count != 0)
            {
                TakeDccRun(imageIdentifier, in view, in request, in run, imageWriteSequence);
            }

            if (markable && claimedSettled == count)
            {
                TakeDccRunMarker(imageIdentifier, runStart, sliceSize, codes, markerGeneration);
            }
        }
        finally
        {
            if (buffer is not null)
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
            }
        }
    }

    // The first byte of each slice: what a settled scan reads to know the slice's code.
    private bool ReadDccCodes(ulong address, ulong sliceSize, Span<byte> codes)
    {
        for (var slice = 0; slice < codes.Length; slice++)
        {
            if (!_backing.TryReadBacking(address + sliceSize * (ulong)slice, codes.Slice(slice, 1)))
            {
                return false;
            }
        }

        return true;
    }

    // Consecutive slices of one image that a DCC scan decided to clear to one colour.
    // Expands: to the first element of each 256-byte block instead (MetalImageCache.BlockFirstElement.cs).
    private struct DccClearRun(uint first, uint count, GpuClearColor clear, bool expands = false)
    {
        public readonly uint First = first;
        public uint Count = count;
        public readonly GpuClearColor Clear = clear;
        public readonly bool Expands = expands;

        // The metadata of the first slice, and the bytes of each.
        public ulong Keys;
        public ulong KeyBytes;

        // The colour is compared by its bits: the decoded value is what the pass loads.
        public readonly bool Extends(uint slice, in GpuClearColor clear, bool expands = false) =>
            slice == First + Count && expands == Expands &&
            clear.Uint32_0 == Clear.Uint32_0 && clear.Uint32_1 == Clear.Uint32_1 &&
            clear.Uint32_2 == Clear.Uint32_2 && clear.Uint32_3 == Clear.Uint32_3;
    }

    private void TakeDccRun(
        ResourceSlotIdentifier imageIdentifier, in ImageViewDescription view, in ImageRequest request, in DccClearRun run, long imageWriteSequence)
    {
        if (!run.Expands)
        {
            ClearDccRun(imageIdentifier, in view, request.ColorMetadataFormat, in run);
            return;
        }

        MetalImageEpochs.NoteOwnClear();
        Interlocked.Add(ref _dccSlicesCoalesced, run.Count - 1);
        if (!ExpandFirstElements(imageIdentifier, run.First, run.Count))
        {
            DeferFailedExpansion(imageIdentifier, in run, imageWriteSequence, request.Role);
        }
    }

    private void ClearDccRun(ResourceSlotIdentifier imageIdentifier, in ImageViewDescription view, GpuFormat clearFormat, in DccClearRun run)
    {
        using var held = _lock.Hold();
        if (_slots.TryGet(imageIdentifier) is null)
        {
            return;
        }

        Interlocked.Add(ref _dccSlicesCoalesced, run.Count - 1);
        ClearImageRange(
            imageIdentifier,
            clearFormat,
            new SubresourceRange(view.BaseLevel, view.LevelCount, run.First, run.Count),
            in run.Clear);
        for (var slice = 0u; slice < run.Count; slice++)
        {
            NoteDccClearedLocked(imageIdentifier, run.Keys + (run.KeyBytes * slice), clearFormat, run.First + slice, in run.Clear);
        }
    }

    private bool IsUniformSlice(ulong address, ulong size, byte code, byte[] buffer)
    {
        for (var position = 0UL; position < size;)
        {
            var span = buffer.AsSpan(0, (int)Math.Min(size - position, (ulong)buffer.Length));
            if (!_backing.TryReadBacking(address + position, span) || span.IndexOfAnyExcept(code) >= 0)
            {
                return false;
            }

            position += (ulong)span.Length;
        }

        return true;
    }

    /// <summary>
    /// Clears one subresource range of an image to a color, in the format of the view
    /// the clear was decoded for, and takes GPU ownership.
    ///
    /// Caller holds the lock.
    /// </summary>
    private void ClearImageRange(
        ResourceSlotIdentifier imageIdentifier,
        GpuFormat viewFormat,
        in SubresourceRange range,
        in GpuClearColor clear)
    {
        var image = _slots[imageIdentifier];
        if (image.Texture == 0)
        {
            return;
        }

        MetalImageEpochs.NoteOwnClear();
        PromoteLinearView(image);
        if (image.Shape.TextureType != Mtl.TextureType3D)
        {
            MapSparseLayers(image, range.BaseLayer, range.LayerCount);
        }
        var shape = image.Shape;
        var volume = shape.TextureType == Mtl.TextureType3D;
        var layers = volume ? Math.Max(shape.Depth >> (int)range.BaseLevel, 1) : shape.ArrayLength;
        var fullImage = range.BaseLevel == 0 && range.LevelCount >= shape.MipLevels &&
            range.BaseLayer == 0 && range.LayerCount >= layers;
        WatchImage(imageIdentifier);
        // The clear is a write like any pass's, and the newest one to these bytes: an alias
        // the GPU wrote earlier hands them over now, as it would to a pass binding the image.
        // Left GPU-modified, it still looked like the owner when the cleared image bound as
        // a target next, and the bytes it published were reloaded over the clear. That is
        // how the scene's 1440p transients drew bands across Demon's Souls' 4K HUD layer,
        // which a DCC fast clear empties every frame over memory they reuse.
        // A clear of the whole image replaces every byte of it, the padding of its blocks as well: the guest set the metadata
        // of every block, and the slice was found to hold nothing but the clear code. So nothing under it is published
        // first. A digging game's 1424x800 targets, laid out 1536 texels wide, had 21 MiB a frame of older transients
        // written back for their clears.
        DrainOverlappingDeferredRefreshesLocked(image);
        var replaces = fullImage && image.FirstLevel == 0;
        SynchronizeAliases(imageIdentifier, takesGpuOwnership: true, replaces: replaces, replacesPadding: replaces);
        if (!fullImage)
        {
            // Taking GPU ownership drops the image's dirty state, so guest bytes not yet
            // in the texture are uploaded first; otherwise the slices this clear leaves
            // alone would keep stale contents and later be written back over the guest's.
            RefreshFromGuest(image);
        }

        // The clear colour was decoded for the view's format. A reinterpreting view of
        // the one subresource carries it there when the texture's own format differs —
        // an sRGB target over a UNORM image would otherwise store the unencoded value.
        // A volume has no 2D view of one plane, so it is cleared in its own format, and
        // only a colour-renderable view format is worth a view a render pass can clear.
        // An integer view's clear is an integer, which the texture's own format would take for a colour.
        var reinterprets = !volume && PackedClearValue.SupportsDccFixedColor(viewFormat) &&
            MetalV2Formats.PixelFormat(viewFormat) != shape.PixelFormat;
        var layerCount = Math.Max(range.LayerCount, 1);
        var clearView = new ImageViewDescription(
            viewFormat,
            layerCount == 1 ? GpuImageViewType.Type2D : GpuImageViewType.Type2DArray,
            GpuImageAspect.ColorBit,
            range.BaseLevel,
            1,
            range.BaseLayer,
            layerCount,
            default,
            GpuImageUsage.ColorAttachmentBit);
        if (reinterprets)
        {
            EnsureViewUsageLocked(image, in clearView);
        }

        var texture = image.Texture;
        var pixelFormat = shape.PixelFormat;
        var clearRange = range;
        if (reinterprets)
        {
            var view = image.GetOrCreateView(clearView);
            if (view != image.Texture)
            {
                texture = view;
                pixelFormat = MetalV2Formats.PixelFormat(viewFormat);
                clearRange = new SubresourceRange(0, 1, 0, layerCount);
            }
        }

        var width = Math.Max(image.Description.Extent.Width >> (int)range.BaseLevel, 1);
        var height = Math.Max(image.Description.Extent.Height >> (int)range.BaseLevel, 1);
        _owner.ClearTextureColor(texture, pixelFormat, in clearRange, width, height, in clear);
        NoteRefusedRewrite(image, fullImage);
        image.RefreshComplete();
        image.MarkGpuModified();
        // A clear of some layers (a volume's depth planes) dates those alone (upstream TakeGpuOwnership(image, firstLayer,
        // layerCount), CachedImage.NoteLayerWrite).
        if (volume)
        {
            image.NoteDepthSliceWrite(range.BaseLayer, layerCount);
        }
        else
        {
            image.NoteLayerWrite(range.BaseLayer, layerCount);
        }

        if (fullImage)
        {
            image.NoteHoldsClear();
        }

        NoteLinearGpuWrite(image);
        image.GpuWriteSerial = _owner.CurrentSerial;
    }

    /// <summary>
    /// A guest fill whose range is exactly one cached image clears that image on the
    /// GPU instead of writing its bytes: the clear is what the title meant, and the
    /// image stays resident.
    /// </summary>
    public bool TryClearImageFromBuffer(ulong address, ulong size, uint packedClear)
    {
        if (!IsValidRange(address, size))
        {
            return false;
        }

        using var held = _lock.Hold();
        // A colour target's mask is read back from its bytes, so its fill is written there, not kept in an image over it.
        if (IsCmaskLocked(address, size))
        {
            return false;
        }

        var selected = ResourceSlotIdentifier.Invalid;
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is not { } candidate ||
                candidate.Description.Data.Address != address || candidate.Description.Data.Size != size ||
                candidate.Texture == 0)
            {
                continue;
            }

            if (selected.IsValid && selected != imageIdentifier)
            {
                return false;
            }

            selected = imageIdentifier;
        }

        if (!selected.IsValid)
        {
            return false;
        }

        var image = _slots[selected];
        ref readonly var description = ref image.Description;
        var depth = 0f;
        var color = default(GpuClearColor);
        if (description.IsDepth
                ? !PackedClearValue.TryDecodeDepth(description.PixelFormat, packedClear, out depth)
                : !PackedClearValue.TryDecodeBufferColor(description.PixelFormat, packedClear, out color))
        {
            return false;
        }

        // The fill is a write of every byte in the range, the newest one to them: every other image over those bytes
        // gives them up now, as it does to a pass binding this image as a target (ClearImageRange, TakeKernelWrite-
        // OwnershipLocked). Cleared in the texture alone, an alias the GPU wrote earlier in the frame still owned its
        // run, and the next image bound over the range took that alias's bytes instead of the clear: Demon's Souls
        // zeroes its froxel array this way every frame before additively injecting into it, and once its first layer
        // was bound as an image of its own, that layer loaded the R32Uint transient beneath it (red and blue half-float
        // NaN, a magenta fog region for the rest of the session).
        // An attachment still waiting for its upload over these bytes is resolved first, so the alias sync sees it.
        DrainOverlappingDeferredRefreshesLocked(image);
        if (!TakeKernelWriteOwnershipLocked(selected, image))
        {
            // No texture to clear after the promotion. The fill then runs as the dispatch it is, which writes the same
            // bytes; said out loud because nothing selects an image without a texture today.
            MetalV2Diagnostics.WarnOnce(
                $"buffer-clear-no-texture:{description.PixelFormat}:{description.Extent.Width}x{description.Extent.Height}",
                "A buffer fill over exactly one image was not taken as a clear because the image has no texture after " +
                $"promotion: {description.PixelFormat} {description.Extent.Width}x{description.Extent.Height} " +
                $"0x{description.Data.Address:X16}+0x{description.Data.Size:X}; the fill runs as a dispatch.");
            return false;
        }

        if (description.IsDepth && description.HasStencil)
        {
            // The clear leaves the stencil plane alone, and taking ownership dropped what the image still owed it.
            RefreshFromGuest(image);
        }

        var range = new SubresourceRange(0, image.Shape.MipLevels, 0, image.Shape.ArrayLength);
        if (description.IsDepth)
        {
            _owner.ClearTextureDepthStencil(
                image.Texture,
                image.Shape.PixelFormat,
                in range,
                description.Extent.Width,
                description.Extent.Height,
                depth,
                0,
                clearDepth: true,
                clearStencil: false);
        }
        else
        {
            _owner.ClearTextureColor(
                image.Texture,
                image.Shape.PixelFormat,
                in range,
                description.Extent.Width,
                description.Extent.Height,
                in color);
        }

        // Every level and layer (the range above).
        CompleteKernelWriteLocked(image);
        if (!description.HasStencil)
        {
            image.NoteHoldsClear();
        }

        return true;
    }

    /// <summary>
    /// The deferred clear a DCC attachment should load, decoded from the metadata
    /// state; consuming it hands the clear to the render pass.
    /// </summary>
    public bool TryConsumeDccAttachmentClear(
        in ImageRequest request,
        in ColorTargetResolution resolution,
        out GpuClearColor clearValue)
    {
        clearValue = default;
        if (request.Description.Metadata.Kind != MetadataKind.Dcc || request.Description.Metadata.Range.Size != 0)
        {
            return false;
        }

        // The clear state is kept per slice of the target's own surface, whose metadata this is (the guest's fills and
        // RegisterDccMetadata number it so, as FindImage's metadataBaseLayer does): a target that starts partway into
        // a cached array views a layer of that array, its placement on top of its own layer.
        var view = request.View;
        var first = request.SurfaceBaseLayer;
        var metadataAddress = request.Description.Metadata.Range.Address;
        if (!IsMetadataCleared(metadataAddress, first, out var metadataValue) ||
            !TryDecodeDccClear(
                in request,
                (byte)metadataValue,
                resolution.MetadataClearSupported,
                resolution.MetadataFixedClearSupported,
                resolution.ColorClearValue,
                out clearValue))
        {
            return false;
        }

        for (var layer = 1u; layer < view.LayerCount; layer++)
        {
            if (!IsMetadataCleared(metadataAddress, first + layer))
            {
                return false;
            }
        }

        // Consume only after every layer of the view can be materialized together.
        for (var layer = 0u; layer < view.LayerCount; layer++)
        {
            _ = SetMetadataSlice(metadataAddress, first + layer, false);
        }

        return true;
    }

    private bool TryDecodeDccClear(
        in ImageRequest request,
        byte code,
        bool registerClearSupported,
        bool fixedClearSupported,
        in GpuClearColor registerClear,
        out GpuClearColor clearValue)
    {
        clearValue = default;
        var format = request.ColorMetadataFormat;
        if (FixedDccClearRefusal(format, code) is { } refusal)
        {
            ReportFixedDccClearRefused(in request.Description, format, request.Description.Metadata.Range.Address, code, refusal);
            return false;
        }

        switch (code)
        {
            case 0x00:
                return true;
            case 0x20:
                clearValue = registerClear;
                return registerClearSupported;
            case 0x40 or 0x80 or 0xc0:
                // As a lookup of the surface decodes them: which channels a format keeps, and what one is in it.
                return PackedClearValue.TryDecodeDccColor(
                    format, code * 0x01010101u, request.Description.Metadata, allowClearToRegister: false, out clearValue) && fixedClearSupported;
            default:
                return false;
        }
    }
}
