// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Two sizes of one surface, as a dynamic-resolution title alternates between them (upstream's SyncResizedSibling,
/// GuestImageCache.Overlap.cs). The rows of the two lie apart in guest memory, so neither can read the other's bytes; a
/// size that is used after the GPU wrote the other one takes the rectangle they share from its texture, top left on top
/// left, and the title keeps the previous frame across a switch instead of old guest bytes.
///
/// As upstream, a target takes the rectangle only when it is new, and a texture whenever the other size was written since.
/// Unlike upstream a read leaves the ownership with the size the GPU wrote: guest memory gets that one's bytes in its own
/// layout, never the copy's.
///
/// The larger size has bytes past the smaller one's end inside the rectangle too. Once the guest or a GPU store wrote some
/// after the smaller size was drawn, its texels are older than they are, and nothing is copied (upstream refuses an image
/// with buffer stores of its own).
/// </summary>
internal sealed partial class MetalImageCache
{
    private MetalCachedImage? _resizedSource;
    private long _resizedSiblingCopies;

    /// <summary>Copies of a shared rectangle between two sizes of one surface.</summary>
    internal long ResizedSiblingCopies => Interlocked.Read(ref _resizedSiblingCopies);

    // A deeper volume at the same address is no other size of it: its slices share the layout.
    internal static bool IsResizeSibling(in ImageDescription image, in ImageDescription candidate) =>
        !candidate.IsDepth && !image.IsDepth && !image.IsVolume && candidate.Data.Address == image.Data.Address &&
        candidate.Data.Size != image.Data.Size && !SameExtent(candidate.Extent, image.Extent) &&
        candidate.Type == image.Type && candidate.Samples == image.Samples &&
        candidate.BytesPerBlock == image.BytesPerBlock && candidate.SameTiling(in image) &&
        candidate.Resources == image.Resources && candidate.PixelFormat == image.PixelFormat;

    // The other image is GPU-modified over bytes this one shares, and wrote them last. True when it is the newest other
    // size of this surface so far: its shared rectangle is copied after the loop. Caller holds the lock.
    private bool TryQueueResizedSibling(MetalCachedImage image, MetalCachedImage other, bool takesGpuOwnership)
    {
        if (!IsResizeSibling(in image.Description, in other.Description) || other.HoldsClear ||
            // Rows of one length: guest memory itself hands every shared byte over.
            SameTexelLayout(in image.Description, in other.Description) ||
            (takesGpuOwnership && image.HasTexels) || other.GpuWriteSequence <= image.GpuWriteSequence ||
            // Newer guest bytes reach the image through its own refresh; the copy would put older texels over them.
            other.IsCpuDirty || GuestWroteSince(image, other) ||
            image.Description.Resources.Layers != 1 || image.Description.IsBlock || image.Description.HasStencil ||
            image.Texture == 0 || other.Texture == 0 || image.IsWindowLinearView || other.IsWindowLinearView ||
            image.FirstLevel != 0 || other.FirstLevel != 0 || SparseOf(image) is not null || SparseOf(other) is not null ||
            image.Shape.SampleCount != 1 || other.Shape.SampleCount != 1 ||
            image.Shape.PixelFormat != other.Shape.PixelFormat || image.Shape.TextureType != other.Shape.TextureType)
        {
            return false;
        }

        if (_resizedSource is null || other.GpuWriteSequence > _resizedSource.GpuWriteSequence)
        {
            _resizedSource = other;
        }

        return true;
    }

    // The position in the GPU write order of the last GPU store into each 64 KiB of guest memory, by address modulo the table
    // (4 GiB). Kept for memory no image is over yet: the size that takes the rectangle may be made after the store.
    private const int StoreOrderShift = 16;
    private const ulong StoreOrderSlots = 1 << 16;
    private const ulong StoreOrderMaxSlots = 128;
    private readonly long[] _storeOrder = new long[StoreOrderSlots];

    // A store over more than 8 MiB is a binding's range and not what it wrote, so it does not count.
    private void NoteGuestStoreOrder(ulong address, ulong size)
    {
        var first = address >> StoreOrderShift;
        var last = (address + size - 1) >> StoreOrderShift;
        if (last - first >= StoreOrderMaxSlots)
        {
            return;
        }

        var order = MetalCachedImage.CurrentGpuWriteSequence;
        for (var slot = first; slot <= last; slot++)
        {
            Volatile.Write(ref _storeOrder[slot % StoreOrderSlots], order);
        }
    }

    // Whether the image's bytes past the other's end were stored to after the GPU last wrote the other: by the CPU, as far as
    // the image's page watch saw it, or by the GPU. The slots that lie wholly in those bytes count, so a store beside the
    // image does not refuse the copy.
    private bool GuestWroteSince(MetalCachedImage image, MetalCachedImage other)
    {
        var end = image.Description.Data.Address + image.Description.Data.Size;
        var otherEnd = other.Description.Data.Address + other.Description.Data.Size;
        if (end <= otherEnd)
        {
            return false;
        }

        if (image.CpuWriteSequence >= other.GpuWriteSequence)
        {
            return true;
        }

        const ulong SlotBytes = 1UL << StoreOrderShift;
        for (var slot = (otherEnd + SlotBytes - 1) >> StoreOrderShift; slot < end >> StoreOrderShift; slot++)
        {
            if (Volatile.Read(ref _storeOrder[slot % StoreOrderSlots]) >= other.GpuWriteSequence)
            {
                return true;
            }
        }

        return false;
    }

    // Caller holds the lock, after the sync's loop. False when the image could not reload what it owes from guest memory
    // first, which would later go over the copy: the sync then runs again on the next use.
    private bool TakeResizedSibling(MetalCachedImage image, bool reads)
    {
        if (_resizedSource is not { } source)
        {
            return true;
        }

        _resizedSource = null;
        if (image.StillHoldsPublicationFrom(source))
        {
            _deviceAliasReuses++;
            return true;
        }

        RefreshFromGuest(image, reads);
        Span<(ulong Start, ulong End)> left = stackalloc (ulong, ulong)[(2 * MetalCachedImage.MaxRuns) + 1];
        if (image.IsCpuDirty && (!reads || image.StaleRunsToRead(left) != 0))
        {
            RefuseAliasTransition("resized-sibling-stale");
            return false;
        }

        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, source.Texture, image.Texture);
        image.DeviceCopiedSinceRefresh = true;
        var (sourceShape, shape) = (source.Shape, image.Shape);
        if (!_transfer.TryEncodeSharedRectangle(context, source.Texture, in sourceShape, image.Texture, in shape))
        {
            RefuseAliasTransition("resized-sibling-copy");
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("alias-resized", in image.Description));
        }

        TraceTransfer("alias-resized", image, 0, image.Description.Data.Size,
            $"from={source.Description.Extent.Width}x{source.Description.Extent.Height} v{source.ContentVersion}");
        image.NoteTexelsReplaced();
        image.ForgetPublished(0, image.Description.Data.Size);
        image.NotePublishedFrom(source);
        source.NoteUse(_owner.CurrentSerial);
        Interlocked.Increment(ref _resizedSiblingCopies);
        return true;
    }
}
