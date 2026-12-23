// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// DCC key 0x10: every element of a 256-byte block reads as the element stored at the block's start. A game clears a
// surface that way by storing one element per block and filling the keys, so the colour is in the surface's own memory and
// not in the key (upstream GuestImageCache.NativeColorClear, RecordBlockFirstElementFill).
internal sealed partial class MetalImageCache
{
    private long _dccBlockExpansions;

    /// <summary>Layers filled from the first elements of their 256-byte blocks since the last call.</summary>
    public long TakeDccBlockExpansions() => Interlocked.Exchange(ref _dccBlockExpansions, 0);

    // A uniform 0x10 slice the expansion cannot prove right keeps its keys and its image; said once per reason.
    private static void ReportBlockExpansionRefused(in ImageDescription description, ulong metadataAddress, string reason) =>
        MetalV2Diagnostics.WarnOnce(
            $"dcc-block-first-element:{reason}",
            $"DCC key 0x10 (a block reads as its first element) is not applied: {reason}; " +
            $"image={AliasImageText(in description)} metadata=0x{metadataAddress:X16}.");

    /// <summary>
    /// Fills whole layers of a one-level tiled colour image from guest memory, each element read as the first one of its
    /// 256-byte block, and takes GPU ownership: the image holds what the keys say, and guest memory does not. False when
    /// it could not be made.
    /// </summary>
    private bool ExpandFirstElements(ResourceSlotIdentifier imageIdentifier, uint firstLayer, uint layerCount)
    {
        LandCompletionStoresUnder(imageIdentifier);
        ulong address;
        ulong size;
        ulong start;
        ulong end;
        using (var held = _lock.Hold())
        {
            if (_slots.TryGet(imageIdentifier) is not { Texture: not 0 } found)
            {
                return false;
            }

            ref readonly var description = ref found.Description;
            if (description.IsDepth || !_transfer.TryLayerBytes(in description, firstLayer, layerCount, out start, out end))
            {
                ReportBlockExpansionRefused(
                    in description, description.Metadata.Range.Address, "the image is not made of whole colour layers");
                return false;
            }

            address = description.Data.Address + start;
            size = end - start;
        }

        // The elements are read where they were stored, so whatever the GPU drew over these layers, through this image or
        // another, goes out to guest memory first.
        FlushGpuWrites(address, size, MetalWritebackCause.ImageOverlap);
        using var hold = _lock.Hold();
        if (_slots.TryGet(imageIdentifier) is not { Texture: not 0 } image)
        {
            return false;
        }

        foreach (var overlapping in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(overlapping) is { } other && other.GpuOverlaps(address, size))
            {
                ReportBlockExpansionRefused(
                    in image.Description, image.Description.Metadata.Range.Address, "texels over the layers could not be stored");
                return false;
            }
        }

        PromoteLinearView(image);
        MapSparseLayers(image, firstLayer, layerCount);
        WatchImage(imageIdentifier);
        DrainOverlappingDeferredRefreshesLocked(image);
        SynchronizeAliases(imageIdentifier, takesGpuOwnership: true, replaces: false, replacesPadding: false);
        var whole = size == image.Description.Data.Size;
        if (!whole)
        {
            // As in ClearImageRange: the layers left alone keep their guest bytes.
            RefreshFromGuest(image);
        }

        NoteUploadFromGuest(address, size);
        _owner.LandHeldCopies(address, size);
        var context = _owner.BeginTransfer(MetalTransferCause.ColorClear, image.Texture);
        if (!UploadInRuns(context, image, start, end, expandBlocks: true))
        {
            ReportBlockExpansionRefused(
                in image.Description, image.Description.Metadata.Range.Address, "no transfer could read the layers' blocks");
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("expand-blocks", in image.Description));
        }

        TraceTransfer("expand-blocks", image, start, end, $"layers={firstLayer}+{layerCount}");
        Interlocked.Add(ref _dccBlockExpansions, layerCount);
        NoteRefusedRewrite(image, whole);
        image.RefreshComplete();
        image.MarkGpuModified();
        image.NoteLayerWrite(firstLayer, layerCount);
        image.GpuWriteSerial = _owner.CurrentSerial;
        return true;
    }
}
