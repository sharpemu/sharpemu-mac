// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// Which layers of a depth surface the guest's HTile says are cleared (upstream cf2625ac7, 041ecb6c2, 51a4401e9, 84f5fb3df).
//
// The HTile of a depth array is one run of words, a slice's worth per layer. The guest names a part of it in several ways: a
// target through the array's base (DB_HTILE_DATA_BASE is slice 0, DB_DEPTH_VIEW picks the slices), a target or a fill
// through one layer's own address, or a fill of the first slices only. Each way can have its own registration, so the state is
// kept by the words: whatever fills, stores into or renders a range of them moves the clear bits of every registration over
// that range, and of no other slice. A pending clear is loaded by the next bind of its layer, or taken by a sample or a store
// that reads the layer through the HTile before that (MetalImageCache.SampledDepthClear.cs).
internal sealed partial class MetalImageCache
{
    // The stencil field of an HTile word (bits 9:8): 0 says the tile's stencil is the clear value.
    private const uint HtileStencilField = 0x300;

    // Released: the image went and took the registration, the words are still there. The span keeps following what is filled,
    // stored and rendered over them, and the next surface registered over the words starts from it, not from a fresh surface's state.
    private readonly record struct HtileSpan(ulong Begin, ulong End, SurfaceMetadata Metadata, bool Released = false);

    // The oldest go first: a surface over their words then starts as a fresh one.
    private const int MaxReleasedHtileSpans = 64;

    // The registered HTiles and the words each covers, replaced whole under the lock. Tested without it, as _staleHtileSpans:
    // registrations and the writes that ask about them come from one thread. One can outlive its registration (IsLiveLocked).
    private HtileSpan[] _htileSpans = [];

    // Fills that covered part of a registered slice and no more. They say nothing about its layer, but they are how the guest
    // clears a smaller surface over the same words (dynamic resolution, reused transient memory): the first bind with slices
    // they cover whole takes them. Any later write or pass over the words ends them.
    private readonly List<(ulong Address, ulong Size, uint Word)> _partialHtileFills = [];

    private const int MaxPartialHtileFills = 16;
    private readonly HashSet<ulong> _loggedPartialHtileFills = [];

    private static uint SliceBit(uint slice) => slice < 32 ? 1u << (int)slice : 0;

    private bool MayHaveHtile(ulong address, ulong size)
    {
        foreach (ref readonly var span in Volatile.Read(ref _htileSpans).AsSpan())
        {
            if (span.Begin < address + size && address < span.End)
            {
                return true;
            }
        }

        return false;
    }

    private bool IsLiveLocked(in HtileSpan span) => span.Released ||
        _surfaceMetadata.TryGetValue(span.Begin, out var registered) && ReferenceEquals(registered, span.Metadata) &&
        registered is { Kind: SurfaceMetadataKind.HTile, SliceSize: not 0 };

    // The span's slices [first, end) under the range: those it covers whole, or every one it touches.
    private bool TrySlicesUnderLocked(in HtileSpan span, ulong address, ulong size, bool whole, out uint first, out uint end)
    {
        (first, end) = (0, 0);
        if (span.Begin >= address + size || address >= span.End || !IsLiveLocked(in span))
        {
            return false;
        }

        var sliceSize = span.Metadata.SliceSize;
        var from = Math.Max(address, span.Begin) - span.Begin;
        var to = Math.Min(address + size, span.End) - span.Begin;
        first = (uint)(whole ? (from + sliceSize - 1) / sliceSize : from / sliceSize);
        end = (uint)(whole ? to / sliceSize : (to + sliceSize - 1) / sliceSize);
        return first < end;
    }

    // A depth bind names the HTile: the words it covers reach to the last layer of the image, not of the bind. Caller holds the
    // lock.
    private void NoteHtileImageLocked(ulong address, SurfaceMetadata metadata, bool registered, ResourceSlotIdentifier image,
        uint imageLayer, uint imageLayers)
    {
        var (sliceSize, slices) = (metadata.SliceSize, metadata.ImageSlices);
        metadata.SliceSize = metadata.Size / Math.Max(metadata.SliceCount, 1);
        metadata.ImageSlices = Math.Max(metadata.SliceCount, imageLayers - Math.Min(imageLayers, imageLayer));
        metadata.Image = image;
        metadata.ImageLayer = imageLayer;
        if (metadata.SliceSize == 0)
        {
            return;
        }

        var own = new HtileSpan(address, address + (metadata.SliceSize * metadata.ImageSlices), metadata);
        var resized = registered || sliceSize != metadata.SliceSize;
        if (resized || metadata.ImageSlices > slices)
        {
            InheritHtileClearsLocked(in own, resized ? 0 : slices);
        }

        if (resized)
        {
            TakePartialHtileFillsLocked(in own);
        }

        if (Array.IndexOf(_htileSpans, own) >= 0)
        {
            return;
        }

        var spans = new List<HtileSpan>(_htileSpans.Length + 1);
        foreach (var span in _htileSpans)
        {
            // A released span under the new one has nothing left to say: its state was just inherited.
            if (span.Begin != address && IsLiveLocked(in span) &&
                !(span.Released && span.Begin >= own.Begin && span.End <= own.End && span.Metadata.SliceSize == metadata.SliceSize))
            {
                spans.Add(span);
            }
        }

        spans.Add(own);
        Volatile.Write(ref _htileSpans, spans.ToArray());
    }

    // The image of a registration is going, and the registration with it. A larger image that takes the smaller one's place, or
    // one made again over the same words, must not find the layers rendered so far cleared. Caller holds the lock.
    private void ReleaseHtileLocked(ulong address, SurfaceMetadata metadata)
    {
        if (metadata.SliceSize == 0)
        {
            return;
        }

        DropRewrittenFillsLocked(metadata);
        var spans = new List<HtileSpan>(_htileSpans.Length);
        var released = 1;
        foreach (var span in _htileSpans)
        {
            if (span.Begin != address && IsLiveLocked(in span))
            {
                spans.Add(span);
                released += span.Released ? 1 : 0;
            }
        }

        if (released > MaxReleasedHtileSpans)
        {
            spans.RemoveAt(spans.FindIndex(static span => span.Released));
        }

        spans.Add(new HtileSpan(address, address + (metadata.SliceSize * metadata.ImageSlices), metadata, Released: true));
        Volatile.Write(ref _htileSpans, spans.ToArray());
    }

    // The guest unmapped the words: a surface placed there later owes nothing to the ones before. Caller holds the lock.
    private void ForgetReleasedHtilesLocked(ulong address, ulong size) =>
        Volatile.Write(ref _htileSpans, Array.FindAll(
            _htileSpans, span => !(span.Released && span.Begin < address + size && address < span.End)));

    // Clear codes stored over the words of released surfaces, by a dispatch whose word is not known: the slices from the address on
    // (those the bytes cover whole, where the size is known) start cleared. With keepStencil, the words of a surface with stencil
    // say more than the depth, and are left. Caller holds the lock.
    private void ClearReleasedHtilesLocked(ulong address, ulong? size, bool keepStencil)
    {
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (span.Released && address < span.End && !(keepStencil && span.Metadata.HasStencil) &&
                TrySlicesUnderLocked(in span, address, size ?? (span.End - address), whole: true, out var first, out var end))
            {
                for (var slice = first; slice < end; slice++)
                {
                    span.Metadata.SetSliceClear(slice, true);
                }
            }
        }
    }

    // The fills of part of a larger slice that cover whole slices of this surface. Caller holds the lock.
    private void TakePartialHtileFillsLocked(in HtileSpan own)
    {
        foreach (var (address, size, word) in _partialHtileFills)
        {
            if (!TrySlicesUnderLocked(in own, address, size, whole: true, out var first, out var end))
            {
                continue;
            }

            if (HtileReadsAsClear(word))
            {
                MarkHtileSlicesFilled(own.Metadata, first, end, filled: true, stencil: (word & HtileStencilField) == 0);
                own.Metadata.FilledSequence = MetalCachedImage.CurrentGpuWriteSequence;
                NoteHtileClearPendingLocked();
            }
            else
            {
                _ = DropHtileClearsLocked(own.Metadata, first, end);
            }
        }
    }

    private void NotePartialHtileFillLocked(ulong address, ulong size, uint word)
    {
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (span.Begin < address + size && address < span.End && IsLiveLocked(in span) &&
                ((Math.Max(address, span.Begin) - span.Begin) % span.Metadata.SliceSize != 0 ||
                 (Math.Min(address + size, span.End) - span.Begin) % span.Metadata.SliceSize != 0))
            {
                if (_partialHtileFills.Count == MaxPartialHtileFills)
                {
                    _partialHtileFills.RemoveAt(0);
                }

                _partialHtileFills.Add((address, size, word));
                return;
            }
        }
    }

    // Caller holds the lock.
    private void ForgetPartialHtileFillsLocked(ulong address, ulong size)
    {
        for (var index = _partialHtileFills.Count; index-- > 0;)
        {
            if (_partialHtileFills[index].Address < address + size && address < _partialHtileFills[index].Address + _partialHtileFills[index].Size)
            {
                _partialHtileFills.RemoveAt(index);
            }
        }
    }

    // A layer of an array named by its own HTile address for the first time, an array named after its layers, or a surface over
    // the words of a released one has the state the words have already, not that of a fresh surface: what a pass rendered
    // through the other name is not cleared. From slice `from` on: the ones before it were followed under this name.
    private void InheritHtileClearsLocked(in HtileSpan own, uint from)
    {
        var metadata = own.Metadata;
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            // The registration itself, unless what is there is the released one before it.
            if (ReferenceEquals(span.Metadata, metadata) || span.Metadata.SliceSize != metadata.SliceSize ||
                (Math.Max(span.Begin, own.Begin) - Math.Min(span.Begin, own.Begin)) % metadata.SliceSize != 0 ||
                !TrySlicesUnderLocked(in span, own.Begin, own.End - own.Begin, whole: true, out var first, out var end))
            {
                continue;
            }

            if (!span.Released)
            {
                DropRewrittenFillsLocked(span.Metadata);
            }

            for (var slice = first; slice < end; slice++)
            {
                var ownSlice = (uint)((span.Begin + (slice * metadata.SliceSize) - own.Begin) / metadata.SliceSize);
                if (ownSlice < from)
                {
                    continue;
                }

                var bit = SliceBit(slice);
                if (span.Metadata.IsSliceClear(slice))
                {
                    MarkHtileSlicesFilled(metadata, ownSlice, ownSlice + 1, (span.Metadata.FilledMask & bit) != 0,
                        (span.Metadata.StencilClearMask & bit) != 0);
                    metadata.FilledSequence = MetalCachedImage.CurrentGpuWriteSequence;
                    continue;
                }

                metadata.SetSliceClear(ownSlice, false);
                metadata.StencilClearMask = (span.Metadata.StencilClearMask & bit) != 0
                    ? metadata.StencilClearMask | SliceBit(ownSlice)
                    : metadata.StencilClearMask & ~SliceBit(ownSlice);
                if ((span.Metadata.StoredMask & bit) != 0)
                {
                    metadata.StoredMask |= SliceBit(ownSlice);
                }
            }

            if (span.Metadata.HasDepthClearValue && !metadata.HasDepthClearValue)
            {
                metadata.DepthClearValue = span.Metadata.DepthClearValue;
                metadata.HasDepthClearValue = true;
            }
        }
    }

    private static void MarkHtileSlicesFilled(SurfaceMetadata metadata, uint first, uint end, bool filled, bool stencil)
    {
        for (var slice = first; slice < end; slice++)
        {
            var bit = SliceBit(slice);
            metadata.SetSliceClear(slice, true);
            metadata.FilledMask = filled ? metadata.FilledMask | bit : metadata.FilledMask & ~bit;
            metadata.StencilClearMask = stencil ? metadata.StencilClearMask | bit : metadata.StencilClearMask & ~bit;
        }
    }

    // Fills the clear bits of the slices the words cover whole. A word known to be a clear code (filled) may be taken by a
    // sample, and stencil says the stencil reads as cleared too. Whether it covers a slice of the registration at the address.
    // Caller holds the lock.
    private bool ClearHtileSlicesLocked(ulong address, ulong size, bool filled, bool stencil)
    {
        ForgetMaskedHtileDepthClearsLocked(address, size);
        var covered = false;
        var moved = false;
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (!TrySlicesUnderLocked(in span, address, size, whole: true, out var first, out var end))
            {
                continue;
            }

            covered |= span.Begin == address;
            var metadata = span.Metadata;
            if (!span.Released)
            {
                DropRewrittenFillsLocked(metadata);
            }

            for (var slice = first; slice < end; slice++)
            {
                var bit = SliceBit(slice);
                moved |= !metadata.IsSliceClear(slice) || (filled && (metadata.FilledMask & bit) != bit) ||
                    (stencil && (metadata.StencilClearMask & bit) != bit);
            }

            MarkHtileSlicesFilled(metadata, first, end, filled, stencil);
            metadata.FilledSequence = MetalCachedImage.CurrentGpuWriteSequence;
        }

        if (moved)
        {
            NoteHtileClearPendingLocked();
            // A draw on the targets of the open pass binds them again, which loads the clear.
            NoteImageSetMoved();
        }

        return covered;
    }

    // The slices filled before a GPU write of their layer: the texture has the newer texels, so no sample clears it.
    private void DropRewrittenFillsLocked(SurfaceMetadata metadata)
    {
        if (metadata.FilledMask == 0)
        {
            return;
        }

        if (_slots.TryGet(metadata.Image) is not { } image)
        {
            metadata.FilledMask = 0;
            return;
        }

        for (var slice = 0u; slice < 32; slice++)
        {
            if ((metadata.FilledMask & SliceBit(slice)) != 0 &&
                image.LayerWriteSequence(metadata.ImageLayer + slice) > metadata.FilledSequence)
            {
                metadata.FilledMask &= ~SliceBit(slice);
            }
        }
    }

    // Words under a filled slice were replaced by something whose effect on the clear is not known: its stencil, and its depth
    // for a sample, no longer read as cleared. The next bind still loads the depth clear. Caller holds the lock.
    private void EndHtileFillsLocked(ulong address, ulong size)
    {
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if ((span.Metadata.FilledMask | span.Metadata.StencilClearMask) == 0 ||
                !TrySlicesUnderLocked(in span, address, size, whole: false, out var first, out var end))
            {
                continue;
            }

            for (var slice = first; slice < Math.Min(end, 32); slice++)
            {
                span.Metadata.FilledMask &= ~SliceBit(slice);
                span.Metadata.StencilClearMask &= ~SliceBit(slice);
            }
        }
    }

    /// <summary>
    /// Every dword of the range holds <paramref name="word"/> now, by a fill that was made (a DMA fill, or a dispatch that was not
    /// taken as a clear). The depth layers whose HTile it covers whole load as cleared at their next bind when the word is a clear
    /// code, their stencil too when the word says so; they stop doing so when it is not. A fill of part of a slice claims
    /// nothing for its layer, only for a surface with smaller slices bound over the words next.
    /// </summary>
    public void NoteHtileFill(ulong address, ulong size, uint word)
    {
        if (!IsValidRange(address, size) ||
            (_unregisteredHtileStores.Count == 0 && _maskedHtileDepthClears.Count == 0 && !MayHaveHtile(address, size)))
        {
            return;
        }

        using var held = _lock.Hold();
        EndHtileFillsLocked(address, size);
        if (HtileReadsAsClear(word))
        {
            _ = ClearHtileSlicesLocked(address, size, filled: true, stencil: (word & HtileStencilField) == 0);
            if (_unregisteredHtileStores.TryGetValue(address, out var store))
            {
                _unregisteredHtileStores[address] = store with { ClearedBytes = size, Filled = true };
            }

            NotePartialHtileFillLocked(address, size, word);
            return;
        }

        ForgetMaskedHtileDepthClearsLocked(address, size);
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (TrySlicesUnderLocked(in span, address, size, whole: true, out var first, out var end))
            {
                _ = DropHtileClearsLocked(span.Metadata, first, end);
            }
        }

        NotePartialHtileFillLocked(address, size, word);
    }

    // A dispatch stored data into a buffer at the address: the slices it touches from there. A buffer that starts inside a slice's
    // words, or before the surface, says nothing about a layer. Caller holds the lock.
    private bool NoteHtileSlicesWrittenLocked(ulong address, ulong size)
    {
        var dropped = false;
        ForgetPartialHtileFillsLocked(address, Math.Max(size, 1));
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (address >= span.Begin && address < span.End && (address - span.Begin) % span.Metadata.SliceSize == 0 &&
                TrySlicesUnderLocked(in span, address, size == 0 ? span.End - address : Math.Min(size, span.End - address), whole: false,
                    out var first, out var end))
            {
                dropped |= DropHtileClearsLocked(span.Metadata, first, end);
            }
        }

        return dropped;
    }

    // The guest's words of these slices are data: no clear, and nothing for the host to generate. Whether one was cleared.
    private static bool DropHtileClearsLocked(SurfaceMetadata metadata, uint first, uint end)
    {
        var dropped = false;
        if (first == 0 && end >= Math.Max(metadata.ImageSlices, metadata.SliceCount))
        {
            dropped = metadata.ClearMask != 0;
            metadata.ClearMask = 0;
            return dropped;
        }

        for (var slice = first; slice < end; slice++)
        {
            dropped |= metadata.IsSliceClear(slice);
            metadata.SetSliceClear(slice, false);
            metadata.ClearStale(SliceBit(slice));
            metadata.StencilClearMask &= ~SliceBit(slice);
            metadata.StoredMask |= SliceBit(slice);
        }

        return dropped;
    }

    /// <summary>
    /// How many of the surface's slices [first, first + count) have a depth clear, and how many a stencil clear, their next bind
    /// loads.
    /// </summary>
    public (uint Depth, uint Stencil) CountPendingHtileClears(ulong htileAddress, uint first, uint count)
    {
        using var held = _lock.Hold();
        if (!_surfaceMetadata.TryGetValue(htileAddress, out var found) || found.Kind != SurfaceMetadataKind.HTile)
        {
            return default;
        }

        var (depth, stencil) = (0u, 0u);
        for (var slice = first; slice < first + count; slice++)
        {
            depth += found.IsSliceClear(slice) ? 1u : 0;
            stencil += (found.StencilClearMask & SliceBit(slice)) != 0 ? 1u : 0;
        }

        return (depth, stencil);
    }

    /// <summary>
    /// A pass renders the surface's slices [first, first + count), whose pending clears it loaded: they are over under every name
    /// the words have. A pass that leaves stencil alone (<paramref name="stencil"/> false) leaves that half pending.
    /// </summary>
    public void ConsumeHtileClears(ulong htileAddress, uint first, uint count, bool stencil)
    {
        using var held = _lock.Hold();
        if (_surfaceMetadata.TryGetValue(htileAddress, out var found) && found is { Kind: SurfaceMetadataKind.HTile, SliceSize: not 0 })
        {
            ConsumeHtileClearsLocked(htileAddress + (first * found.SliceSize), count * found.SliceSize, stencil);
        }
    }

    private void ConsumeHtileClearsLocked(ulong address, ulong size, bool stencil)
    {
        foreach (var (filled, bytes, word) in _partialHtileFills)
        {
            if (filled < address + size && address < filled + bytes && HtileReadsAsClear(word) &&
                (filled > address || filled + bytes < address + size) && _loggedPartialHtileFills.Add(filled))
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] A pass renders a depth layer whose HTILE was cleared in part, which is not applied: " +
                    $"htile=0x{address:X16} bytes=0x{size:X} filled=0x{filled:X16} fill_bytes=0x{bytes:X}.");
            }
        }

        ForgetPartialHtileFillsLocked(address, size);
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (!TrySlicesUnderLocked(in span, address, size, whole: false, out var first, out var end))
            {
                continue;
            }

            for (var slice = first; slice < end; slice++)
            {
                span.Metadata.SetSliceClear(slice, false);
                if (stencil)
                {
                    span.Metadata.StencilClearMask &= ~SliceBit(slice);
                }
            }

            if (first == 0)
            {
                // Taken: a masked clear does not come back at the next registration (MetalImageCache.Htile.cs).
                _maskedHtileDepthClears.Remove(span.Begin);
            }
        }
    }

    private readonly record struct PendingDepthLayer(uint Layer, float Value, ulong Words, ulong WordBytes);

    // The layers of a depth array that a read or a store of its layers [first, first + count) through the HTile words at
    // htileAddress (those of layer first) finds cleared. A sample takes only a clear the guest filled (FilledMask) and no
    // write of the layer followed; a store takes any the next bind would load, over what it stores. Caller holds the lock.
    private List<PendingDepthLayer>? PendingDepthLayersLocked(
        ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, ulong htileAddress, uint first, uint count, bool filledOnly)
    {
        if (image.Texture == 0)
        {
            return null;
        }

        List<PendingDepthLayer>? layers = null;
        var end = (uint)Math.Min((ulong)first + count, image.Description.Resources.Layers);
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            var metadata = span.Metadata;
            if (metadata.Image != imageIdentifier || !metadata.HasDepthClearValue || !IsLiveLocked(in span))
            {
                continue;
            }

            if (filledOnly)
            {
                DropRewrittenFillsLocked(metadata);
            }

            for (var layer = Math.Max(first, metadata.ImageLayer); layer < end && layer - metadata.ImageLayer < metadata.ImageSlices; layer++)
            {
                var slice = layer - metadata.ImageLayer;
                var words = span.Begin + (slice * metadata.SliceSize);
                if (!metadata.IsSliceClear(slice) || (filledOnly && (metadata.FilledMask & SliceBit(slice)) == 0) ||
                    words != htileAddress + ((layer - first) * metadata.SliceSize) ||
                    (layers is not null && layers.Exists(pending => pending.Layer == layer)))
                {
                    continue;
                }

                (layers ??= []).Add(new PendingDepthLayer(layer, metadata.DepthClearValue, words, metadata.SliceSize));
            }
        }

        return layers;
    }

    private static bool IsLayeredDepthClearShape(in ImageDescription description) =>
        description.IsDepth && description.Resources.Levels == 1 && description.Resources.Layers is > 1 and <= 32 &&
        description.Metadata.Kind == MetadataKind.Htile;

    // Records the clear the next bind of each layer would load, ahead of a sample or a store, and consumes it. The other layers
    // and the stencil plane keep what they have, so the texture is brought up to date first. Caller holds the lock.
    private void ClearDepthLayersLocked(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, List<PendingDepthLayer> layers)
    {
        PromoteLinearView(image);
        WatchImage(imageIdentifier);
        DrainOverlappingDeferredRefreshesLocked(image);
        SynchronizeAliases(imageIdentifier, takesGpuOwnership: true, role: "depth");
        RefreshFromGuest(image);
        foreach (var pending in layers)
        {
            MapSparseLayers(image, pending.Layer, 1);
            var range = new SubresourceRange(0, 1, pending.Layer, 1);
            _owner.ClearTextureDepthStencil(
                image.Texture, image.Shape.PixelFormat, in range,
                image.Description.Extent.Width, image.Description.Extent.Height,
                pending.Value, 0, clearDepth: true, clearStencil: false);
            NoteRefusedRewrite(image, whole: false);
            image.MarkGpuModified();
            image.NoteLayerWrite(pending.Layer, 1);
            ConsumeHtileClearsLocked(pending.Words, pending.WordBytes, stencil: false);
            _sampledDepthClearsTaken++;
            if (SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TraceHtile)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][HTILE] sampled-clear depth=0x{image.Description.Data.Address:X16} layer={pending.Layer} " +
                    $"htile=0x{pending.Words:X16} value={pending.Value}");
            }
        }

        NoteLinearGpuWrite(image);
        image.GpuWriteSerial = _owner.CurrentSerial;
    }

    // A texture read or a store of an image whose descriptor names the HTile at htileAddress: the layers of a depth array it reaches
    // through those words take their clear first, ahead of the copy a colour image over the same bytes makes of them. By the bytes,
    // whichever image the descriptor found: the array itself, or one of a layer or a format of its own. Whether an array took one.
    // Caller holds the lock.
    private bool ClearDepthLayersBeforeUseLocked(MetalCachedImage used, in ImageRequest request, ulong htileAddress, bool filledOnly)
    {
        if (!SampledDepthClears || !HoldsLayeredClearLocked(htileAddress, filledOnly))
        {
            return false;
        }

        ref readonly var data = ref used.Description.Data;
        var usedLayerSize = data.Size / Math.Max(used.Description.TransferLayers, 1);
        foreach (var candidate in FindImagesInRange(data.Address, data.Size, pageOverlap: false))
        {
            if (_slots.TryGet(candidate) is not { } image || !IsLayeredDepthClearShape(in image.Description))
            {
                continue;
            }

            var depthData = image.Description.Data;
            var depthLayers = image.Description.Resources.Layers;
            var layerSize = depthData.Size / depthLayers;
            var from = data.Address + (request.View.BaseLayer * usedLayerSize);
            if (usedLayerSize != layerSize || from < depthData.Address || (from - depthData.Address) % layerSize != 0 ||
                (from - depthData.Address) / layerSize >= depthLayers)
            {
                continue;
            }

            // The descriptor's HTile is that of its own slice 0.
            var words = htileAddress + (request.SurfaceBaseLayer * (image.Description.Metadata.Range.Size / depthLayers));
            if (PendingDepthLayersLocked(candidate, image, words, (uint)((from - depthData.Address) / layerSize),
                Math.Max(request.View.LayerCount, 1), filledOnly) is { } layers)
            {
                ClearDepthLayersLocked(candidate, image, layers);
                return true;
            }
        }

        return false;
    }

    private bool HoldsLayeredClearLocked(ulong htileAddress, bool filledOnly)
    {
        foreach (ref readonly var span in _htileSpans.AsSpan())
        {
            if (htileAddress >= span.Begin && htileAddress < span.End &&
                (filledOnly ? span.Metadata.FilledMask : span.Metadata.ClearMask) != 0)
            {
                return true;
            }
        }

        return false;
    }
}
