// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// Stores the CPU lands when their submission completes (MetalCommandStream.CompletionStore): a WRITE_DATA the GPU could
// not make, an end-of-pipe label or clock owed by a completion, an end-of-pipe GDS store and an end-of-pipe atomic add.
//
// The completion thread lands them, and it may not wait for a writeback (MetalImageCache.WritebackFence.cs,
// LandsAheadOfFences), so no writeback over their bytes may be in flight when they land. "Recorded after the store" does
// not make a writeback's bytes newer: a target rendered before a label and released after it was written back in a later
// submission, and its old texels went over the label the guest was waiting for. So the store's packet settles it:
//
//   While a completion store is owed, no image is GPU-modified over its bytes.
//
//   1. At the packet (PublishUnderCompletionStore) every GPU-modified image over the bytes is written back whole, in the
//      submission whose completion lands the store or an earlier one, so ahead of the store; and it gives up ownership,
//      so its release or its next overlap records no writeback. A stencil plane and stale HTile words go out the same way.
//   2. No image becomes GPU-modified over the bytes before the store has landed: everything that acquires an image lands
//      the stores over the request and over the whole image first (LandCompletionStoresUnder), on the worker and without
//      the cache lock.
//
// What a writeback holds over the bytes is then either older than the store and already in guest memory when it lands, or
// rendered after it landed. A writeback recorded over an owed store breaks 1 or 2 and is reported where it is recorded
// (FenceWriteback, IMetalImageCacheOwner.NoteWritebackRecorded), and one found in flight by the landing store there
// (LandsAheadOfFences).
//
// A store the GPU writes itself, labels included, needs only the stream's order: its bytes go stale in the images over
// them, and a later writeback of one that kept the rest of its texture reads the store back first (RefreshBeforeWriteback).
internal sealed partial class MetalImageCache
{
    // Set while this thread writes a store the cache was told of at its packet.
    [ThreadStatic]
    private static bool t_landingToldStore;

    /// <summary>
    /// The packet of a store a completion will land in these bytes, before its completion is queued: what the images over
    /// them hold goes to guest memory now, ahead of the store, and none of them owns its bytes afterwards.
    /// </summary>
    public void PublishUnderCompletionStore(ulong address, ulong size)
    {
        PublishUnderGpuWrite(address, size, imagePixels: false);
        if (!IsValidRange(address, size) || !_pageOwners.MayHaveOwners(address, size))
        {
            return;
        }

        // A store into memory with no backing alias lands through the guest mapping, and takes every image on its pages. Rule
        // 2 orders later acquires against those whole pages too (MetalCommandStream.CompletionStore.Low, High).
        var backed = _guestMemory.IsBacked(address, size);
        using var held = _lock.Hold();
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: !backed))
        {
            if (_slots.TryGet(imageIdentifier) is not { IsGpuModified: true } image)
            {
                continue;
            }

            if (WriteBackToGuest(image, MetalWritebackCause.GuestCopy) == MetalWritebackOutcome.Failed)
            {
                // Nothing was recorded (warned and counted inside), so only the texture holds these pixels. Left GPU-modified,
                // a later writeback would put them over the store.
                MetalV2Diagnostics.WarnOnce(
                    "completion-store-publish-failed",
                    $"An image under a store that a completion lands could not be written back ahead of it; what the GPU " +
                    $"wrote into the image is dropped: store=0x{address:X16}+0x{size:X} " +
                    $"image=0x{image.Description.Data.Address:X16}+0x{image.Description.Data.Size:X}.");
                image.ClearGpuModified();
                image.MarkCpuDirty(MetalImageDirtyCause.GpuWrite);
            }
        }

        InvalidateImagesUnderGpuWriteLocked(address, size, held: true, keepWatch: true);
    }

    /// <summary>
    /// A label the GPU writes itself was recorded into these bytes, after <see cref="PublishUnderGpuWrite"/>: the images over
    /// them go stale over it, as for any GPU store.
    /// </summary>
    public void InvalidateImagesUnderGpuLabel(ulong address, ulong size)
    {
        if (!IsValidRange(address, size) || !_pageOwners.MayHaveOwners(address, size))
        {
            return;
        }

        using var held = _lock.Hold();
        InvalidateImagesUnderGpuWriteLocked(address, size, held: true, keepWatch: true);
    }

    /// <summary>
    /// Around the write of a store the cache was told of at its packet. The write's own announcement
    /// (<see cref="IGuestImageStore.MarkPreciseCpuWrite"/>, MarkCpuWriteLanded) then leaves the images alone when the bytes
    /// are backed: none owns them, and nothing asks the worker for a writeback. The worker may be waiting for this thread.
    /// </summary>
    internal static ToldStoreLanding LandToldStore()
    {
        t_landingToldStore = true;
        return default;
    }

    internal readonly ref struct ToldStoreLanding
    {
        public void Dispose() => t_landingToldStore = false;
    }

    private bool IsToldStoreLanding(ulong address, ulong size) =>
        t_landingToldStore && _guestMemory.IsBacked(address, size);

    // An acquire that may take GPU ownership or reload the image: both reach past the request to the whole image.
    private void LandCompletionStoresUnder(ResourceSlotIdentifier imageIdentifier, in ImageDescription request)
    {
        if (Volatile.Read(ref PendingCompletionStores) != 0)
        {
            LandCompletionStoresUnder(in request);
            LandCompletionStoresUnder(imageIdentifier);
        }
    }

    private readonly List<ResourceSlotIdentifier> _imagesUnderOwedStores = [];

    /// <summary>
    /// <see cref="LandCompletionStoresUnder(ResourceSlotIdentifier, in ImageDescription)"/> for a range whose image is not
    /// looked up yet: lands the stores under every image over it. On the worker, without the cache lock.
    /// </summary>
    internal void LandCompletionStoresUnderImagesOver(ulong address, ulong size)
    {
        if (Volatile.Read(ref PendingCompletionStores) == 0 || !IsValidRange(address, size) ||
            !_pageOwners.MayHaveOwners(address, size))
        {
            return;
        }

        // On the worker only, and the landing below does not come back here.
        var images = _imagesUnderOwedStores;
        images.Clear();
        using (_lock.Hold())
        {
            foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
            {
                images.Add(imageIdentifier);
            }
        }

        foreach (var imageIdentifier in images)
        {
            LandCompletionStoresUnder(imageIdentifier);
        }
    }
}
