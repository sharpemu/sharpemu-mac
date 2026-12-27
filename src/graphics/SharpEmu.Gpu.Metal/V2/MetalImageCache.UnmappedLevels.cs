// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Upstream's unmapped levels (GuestImageCache.UnmappedLevels.cs). A game streams a texture out by unmapping its largest
/// levels while its T# still names the whole chain from level 0 (Ghost of Yotei); it keeps the GPU off those levels
/// itself. A tiled chain puts its largest levels last, so their pages are the end of each layer. Such a level is not
/// resident: the upload leaves its bytes out and the texture's level reads zero, and the guest mapping the pages again
/// marks the image written, so its next use uploads the whole chain.
///
/// The texture keeps every level of the chain: a T# from level 0 numbers its levels from there, so a texture cut to the
/// mapped ones (MetalImageCache.BaseLevel.cs) would give a shader another level than it names. A hole the guest did not
/// make by unmapping, or one that is not the largest levels of every layer, stays the upload error it was
/// (MetalGuestMemory.ReadImageBacking). Unmapping any byte of an image releases it (Unregister), so a held image only ever
/// gains levels; the one exception, an array that outlives the unmapping of some layers (MetalImageCache.Layers.cs), forgets
/// which levels were cleared.
/// </summary>
internal sealed partial class MetalImageCache
{
    private const ulong UnmappedLevelPage = 0x1000;

    // Guest ranges the guest unmapped and has not mapped again. Under a gate of its own: maps and unmaps change it on the
    // GPU queue, and a lookup for the bindless heap may read it elsewhere.
    private readonly SpanSet _guestUnmapped = new();
    private readonly object _guestUnmappedGate = new();
    private volatile bool _anyGuestUnmapped;

    // The levels an image's layers hold: from the first level whose bytes are all mapped on, and the bytes those lie in.
    private readonly record struct HeldLayer(uint Layer, uint FirstHeld, ulong Start, ulong End);

    private readonly List<MetalLevelRun> _levelRunScratch = [];
    private readonly List<HeldLayer> _heldLayers = [];
    private long _unmappedLevelUploads;

    /// <summary>Uploads that left out levels the guest had unmapped.</summary>
    public long UnmappedLevelUploads => Interlocked.Read(ref _unmappedLevelUploads);

    // A mapped range the guest unmaps. The kernel says so before it removes the views, so the pages backed now are the
    // ones losing their backing; a page that was never backed stays an unknown hole.
    void IGuestImageStore.NoteBackingUnmapped(ulong address, ulong size)
    {
        if (!IsValidRange(address, size))
        {
            return;
        }

        lock (_guestUnmappedGate)
        {
            if (_backing.IsBackedRange(address, size))
            {
                _guestUnmapped.Add(address, size);
            }
            else
            {
                var end = address + size;
                for (var page = address; page < end;)
                {
                    var next = Math.Min((page & ~(UnmappedLevelPage - 1)) + UnmappedLevelPage, end);
                    if (_backing.IsBackedRange(page, next - page))
                    {
                        _guestUnmapped.Add(page, next - page);
                    }

                    page = next;
                }
            }

            _anyGuestUnmapped = !_guestUnmapped.IsEmpty;
        }
    }

    void IGuestImageStore.NoteMapped(ulong address, ulong size)
    {
        // Before the return below: a view can be stale without any range in the list of unmapped ones.
        _guestMemory.OnGuestMapped(address, size);
        if (!_anyGuestUnmapped || !IsValidRange(address, size))
        {
            return;
        }

        lock (_guestUnmappedGate)
        {
            _guestUnmapped.Remove(address, size);
            _anyGuestUnmapped = !_guestUnmapped.IsEmpty;
        }
    }

    // Whether every unbacked byte of the range is one the guest unmapped: what it did not unmap is backed.
    private bool HolesWereUnmappedByGuest(ulong address, ulong size)
    {
        var end = address + size;
        lock (_guestUnmappedGate)
        {
            var cursor = address;
            foreach (var span in _guestUnmapped.GetOverlappingRanges(address, size))
            {
                var start = Math.Max(span.Address, address);
                if (start > cursor && !_backing.IsBackedRange(cursor, start - cursor))
                {
                    return false;
                }

                cursor = Math.Max(cursor, Math.Min(span.Address + span.Size, end));
            }

            return cursor >= end || _backing.IsBackedRange(cursor, end - cursor);
        }
    }

    /// <summary>
    /// Whether the texels an image of this description reads are mapped (GuestImageTexels), or it is a chain whose largest
    /// levels the guest unmapped: an upload holds the rest.
    /// </summary>
    public bool HoldsMappedTexels(in ImageDescription description)
    {
        if (GuestImageTexels.HoldsMappedTexels(_backing, description))
        {
            return true;
        }

        if (!_anyGuestUnmapped || !IsBackedImageRange(description.Data))
        {
            return false;
        }

        using var held = _lock.Hold();
        return TrySortUnmappedLevels(in description, firstLevel: 0, _heldLayers);
    }

    // True when the bytes of the levels from firstLevel are not all mapped and what is missing is, in every layer, only
    // its largest levels, whole tile transfers the guest unmapped; held then says what each layer holds. Caller holds the lock.
    private bool TrySortUnmappedLevels(in ImageDescription description, uint firstLevel, List<HeldLayer> held)
    {
        held.Clear();
        if (!_anyGuestUnmapped || !PartialMipChains || !description.IsTiled || description.Resources.Levels < 2 ||
            description.Samples != 1 || description.IsDepth || description.HasStencil ||
            !ImageDescription.IsValidRange(description.Data))
        {
            return false;
        }

        var address = description.Data.Address;
        var (start, end) = firstLevel == 0 ? (0UL, description.Data.Size) : _transfer.LevelBytes(in description, firstLevel);
        if (_backing.IsBackedRange(address + start, end - start) || !HolesWereUnmappedByGuest(address + start, end - start) ||
            !_transfer.TryGetTiledLevelRuns(in description, _levelRunScratch))
        {
            return false;
        }

        var layers = description.IsVolume ? 1 : description.TransferLayers;
        for (uint layer = 0; layer < layers; layer++)
        {
            held.Add(new HeldLayer(layer, uint.MaxValue, ulong.MaxValue, 0));
        }

        // What each layer holds, then whether a level left out is one of those or a smaller one.
        var anyLeft = false;
        foreach (var run in _levelRunScratch)
        {
            if (run.Level < firstLevel)
            {
                continue;
            }

            if (_backing.IsBackedRange(address + run.Start, run.End - run.Start))
            {
                var layer = held[(int)run.Layer];
                held[(int)run.Layer] = new HeldLayer(
                    run.Layer, Math.Min(layer.FirstHeld, run.Level), Math.Min(layer.Start, run.Start), Math.Max(layer.End, run.End));
            }
            else
            {
                anyLeft = true;
            }
        }

        foreach (var run in _levelRunScratch)
        {
            if (run.Level >= held[(int)run.Layer].FirstHeld && !_backing.IsBackedRange(address + run.Start, run.End - run.Start))
            {
                return false;
            }
        }

        foreach (var layer in held)
        {
            // Every layer holds some level, in bytes that hold nothing left out.
            if (layer.FirstHeld == uint.MaxValue || !_backing.IsBackedRange(address + layer.Start, layer.End - layer.Start))
            {
                return false;
            }
        }

        return anyLeft;
    }

    /// <summary>
    /// The upload of a CPU-dirty image some of whose levels the guest unmapped: every level it holds, and zero in the
    /// others the first time. False leaves the image to the ordinary refresh. Caller holds the lock.
    /// </summary>
    private bool TryRefreshHeldLevels(MetalCachedImage image)
    {
        if (!_anyGuestUnmapped || image.IsGpuModified || image.Sparse is not null ||
            !TrySortUnmappedLevels(in image.Description, image.FirstLevel, _heldLayers))
        {
            return false;
        }

        var context = _owner.BeginTransfer(MetalTransferCause.Upload, image.Texture);
        if (image.ZeroedLevelsTexture != image.Texture)
        {
            if (!ZeroLeftOutLevels(context, image))
            {
                return true;
            }

            image.ZeroedLevelsTexture = image.Texture;
        }

        // A guest thread can map a level left out here at any time, before the note of it reaches this queue; unmaps run
        // on this queue. So the levels are sorted again after the upload read them, and each repeat holds more of them.
        while (true)
        {
            var before = _heldLayers.ToArray();
            if (!UploadHeldLevels(context, image, before))
            {
                return true;
            }

            if (!TrySortUnmappedLevels(in image.Description, image.FirstLevel, _heldLayers))
            {
                return false;
            }

            if (_heldLayers.SequenceEqual(before))
            {
                break;
            }
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("upload-held-levels", in image.Description));
        }

        _uploadCauses[(int)image.DirtyCause]++;
        TraceTransfer("upload-held-levels", image, 0, image.Description.Data.Size, $"cause={image.DirtyCause}");
        if (Interlocked.Increment(ref _unmappedLevelUploads) == 1)
        {
            MetalV2Diagnostics.InfoOnce(
                "unmapped-levels",
                "A texture is held without the levels the guest unmapped (first occurrence, later ones are counted): " +
                $"{AliasImageText(in image.Description)} first_held={_heldLayers[0].FirstHeld}.");
        }

        image.RefreshComplete();
        Interlocked.Increment(ref _uploads);
        return true;
    }

    private bool UploadHeldLevels(IMetalSubmissionContext context, MetalCachedImage image, HeldLayer[] layers)
    {
        ref readonly var description = ref image.Description;
        foreach (var layer in layers)
        {
            var size = layer.End - layer.Start;
            var address = description.Data.Address + layer.Start;
            NoteUploadFromGuest(address, size);
            _owner.LandHeldCopies(address, size);
            var source = size <= TransferPieceBytes ? ResolveUploadSource(address, size) : default;
            var moved = source.IsValid && source.Size >= size
                ? EncodeUpload(
                    context, in description, LayerLevels(in description, layer.Layer, layer.FirstHeld, description.Resources.Levels),
                    source, default, image.Texture, layer.Start, size, image.FirstLevel)
                : UploadInRuns(context, image, layer.Start, layer.End);
            if (!moved)
            {
                return false;
            }
        }

        return true;
    }

    // A new texture's contents are not defined, and a level left out is not uploaded.
    private bool ZeroLeftOutLevels(IMetalSubmissionContext context, MetalCachedImage image)
    {
        ref readonly var description = ref image.Description;
        foreach (var run in _levelRunScratch)
        {
            var layer = _heldLayers[(int)run.Layer];
            if (run.Level < image.FirstLevel || run.Level >= layer.FirstHeld)
            {
                continue;
            }

            var pieces = new List<UploadRun>();
            var uncovered = PlanUploadRuns(
                _transfer, in description, run.Start, run.End, TransferPieceBytes, static (_, _) => 0UL, pieces);
            foreach (var piece in pieces)
            {
                if (!_transfer.TryEncodeZeroLevels(
                        context, in description, LayerLevels(in description, run.Layer, run.Level, run.Level + 1),
                        image.Texture, piece.Offset, piece.Size, image.FirstLevel))
                {
                    uncovered += piece.Size;
                }
            }

            if (uncovered != 0)
            {
                MetalV2Diagnostics.WarnOnce(
                    "unmapped-levels-zero",
                    "A level the guest unmapped could not be zeroed, so the texture is not uploaded yet: " +
                    $"{AliasImageText(in description)} level={run.Level} layer={run.Layer} uncovered=0x{uncovered:X}.");
                return false;
            }
        }

        return true;
    }

    private static SubresourceRange LayerLevels(in ImageDescription description, uint layer, uint level, uint endLevel) =>
        description.IsVolume
            ? new SubresourceRange(level, endLevel - level, 0, description.TransferLayers)
            : new SubresourceRange(level, endLevel - level, layer, 1);
}
