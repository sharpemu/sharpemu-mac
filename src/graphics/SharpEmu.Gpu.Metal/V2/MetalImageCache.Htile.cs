// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// The HTile words of depth the host renders to (upstream GuestImageCache.Htile.cs, #1240 Rayman Legends Retold). The DB keeps
// the HTile of a depth target up to date as it renders; Metal keeps depth uncompressed and writes none, so a guest shader that
// reads the words (Rayman classifies tiles by ZMask) found stale bytes. A bind that writes depth marks its slices stale
// (MetalRenderHost.AcquireDepthAttachment); the words are generated from the depth texture when something reads the memory:
// FlushGpuWrites, which every buffer binding, storage descriptor, guest copy and host read goes through, publishes them
// first (MetalImageTransfer.Htile.cs writes them on the GPU, bit for bit as upstream's TilerShaders.CreateHtileGeneration).
//
// Also the masked HTILE depth clear (upstream GuestImageCache.NoteMaskedHtileDepthClear, #1210/#1240): a dispatch the shared
// engine recognised as a masked clear of a whole single-slice HTile leaves the depth surface cleared to the dispatch's
// depth, which the next bind loads and a sample before it reads (MetalImageCache.SampledDepthClear.cs).
internal sealed partial class MetalImageCache
{
    // ImageLayer: the Image layer slice 0 of the words belongs to (a surface that starts partway into a cached array).
    private readonly record struct StaleHtile(ulong Address, ResourceSlotIdentifier Image, uint ImageLayer, uint Slices,
        ulong SliceSize, ulong RangeSize, float DepthClear, byte StencilClear);

    private readonly record struct StaleHtileSpan(ulong Begin, ulong End);

    // The registrations with stale slices, by HTile address. An entry can outlive its registration: PublishStaleHtiles
    // drops it.
    private readonly Dictionary<ulong, SurfaceMetadata> _staleHtiles = new();

    // The words of each _staleHtiles entry, replaced whole under the lock whenever an entry is added, dropped or changes its
    // range, and tested without the lock (MayHaveStaleHtile): a flush, or a GPU or CP write (PublishUnderGpuWrite), over
    // bytes no entry covers pays one read and a span test, however many depth targets elsewhere have stale words.
    private StaleHtileSpan[] _staleHtileSpans = [];
    private long _htileSlicesGenerated;
    private long _htileSlicesRefused;

    // Masked HTILE depth clears by HTile address, kept for a registration made after the clear.
    private readonly Dictionary<ulong, (ulong Size, float Depth, bool Stencil)> _maskedHtileDepthClears = new();

    /// <summary>HTile slices generated from depth textures since the last call, and slices that could not be.</summary>
    internal (long Generated, long Refused) TakeHtileGenerationCounters() =>
        (Interlocked.Exchange(ref _htileSlicesGenerated, 0), Interlocked.Exchange(ref _htileSlicesRefused, 0));

    /// <summary>Slices generated since those counters were last taken (the read-binding memo's verify mode).</summary>
    internal long HtileSlicesGenerated => Interlocked.Read(ref _htileSlicesGenerated);

    // Only a bind of mip 0 is kept, and only its slices below 32 (the width of the stale mask); the HTile of other mips lies
    // out differently and stays unmaintained, as upstream. A multisampled target has one word per 8x8 pixels in the same
    // places, whatever its sample count (the size and address rules of HTile know no samples); upstream leaves it alone.
    internal static bool HtileIsMaintained(uint baseLevel) => baseLevel == 0;

    /// <summary>
    /// A bind that writes depth leaves the HTile of the layers it renders to behind the image. <paramref name="firstLayer"/>
    /// counts the surface's own slices, the HTile's; <paramref name="imageLayer"/> is the image layer its slice 0 is.
    /// </summary>
    internal void MarkHtileStale(ulong htileAddress, uint firstLayer, uint layerCount, ResourceSlotIdentifier image, uint imageLayer,
        ulong sliceSize, ulong rangeSize, float depthClear, byte stencilClear)
    {
        using var held = _lock.Hold();
        if (!_surfaceMetadata.TryGetValue(htileAddress, out var found) || found.Kind != SurfaceMetadataKind.HTile || found.Invalidated)
        {
            return;
        }

        var before = found.StaleMask;
        for (var layer = firstLayer; layer < firstLayer + layerCount && layer < 32; layer++)
        {
            found.MarkSliceStale(layer);
        }

        if (found.StaleMask == 0)
        {
            return;
        }

        var spanChanged = !_staleHtiles.TryGetValue(htileAddress, out var listed) || !ReferenceEquals(listed, found) ||
            found.StaleRangeSize != rangeSize;
        found.StaleImage = image;
        found.StaleImageLayer = imageLayer;
        found.StaleSliceSize = sliceSize;
        found.StaleRangeSize = rangeSize;
        found.StaleDepthClear = depthClear;
        found.StaleStencilClear = stencilClear;
        _staleHtiles[htileAddress] = found;
        if (spanChanged)
        {
            RebuildStaleHtileSpansLocked();
        }
        if (found.StaleMask != before)
        {
            // A read binding memoised over the words found nothing to publish (MetalRenderHost.ReadBindingMemo): it takes
            // the full chain again, which publishes them.
            NoteImageSetMoved();
        }
    }

    // The stale slices of a registration whose words lie in [address, address + size).
    internal static uint StaleSlicesIn(ulong htileAddress, SurfaceMetadata metadata, ulong address, ulong size)
    {
        var mask = metadata.StaleMask;
        if (mask == 0 || metadata.Invalidated || metadata.StaleSliceSize == 0 || address >= htileAddress + metadata.StaleRangeSize ||
            address + size <= htileAddress)
        {
            return 0;
        }

        var first = address <= htileAddress ? 0UL : (address - htileAddress) / metadata.StaleSliceSize;
        var last = (Math.Min(address + size, htileAddress + metadata.StaleRangeSize) - 1 - htileAddress) / metadata.StaleSliceSize;
        if (first > 31)
        {
            return 0;
        }

        var through = last >= 31 ? uint.MaxValue : (1u << (int)(last + 1)) - 1;
        return mask & through & ~((1u << (int)first) - 1);
    }

    // Caller holds the lock.
    private void RebuildStaleHtileSpansLocked()
    {
        var spans = new StaleHtileSpan[_staleHtiles.Count];
        var index = 0;
        foreach (var (htileAddress, metadata) in _staleHtiles)
        {
            spans[index++] = new StaleHtileSpan(htileAddress, htileAddress + metadata.StaleRangeSize);
        }

        Volatile.Write(ref _staleHtileSpans, spans);
    }

    // Lock-free: whether an entry with stale slices may cover part of the range. A false answer is exact for the entries
    // listed when it was read; an entry is added by a depth bind on the submission thread, which is also the thread that
    // records the GPU and CP writes asking this.
    private bool MayHaveStaleHtile(ulong address, ulong size)
    {
        var spans = Volatile.Read(ref _staleHtileSpans);
        if (spans.Length == 0 || !IsValidRange(address, size))
        {
            return false;
        }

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

    /// <summary>Whether stale words lie under the range.</summary>
    public bool HasStaleHtile(ulong address, ulong size)
    {
        if (!MayHaveStaleHtile(address, size))
        {
            return false;
        }

        using var held = _lock.Hold();
        foreach (var (htileAddress, metadata) in _staleHtiles)
        {
            if (StaleSlicesIn(htileAddress, metadata, address, size) != 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Writes the HTile words of the stale slices over the range from the depth textures, before the range is read.</summary>
    public void PublishStaleHtiles(ulong address, ulong size)
    {
        if (!MayHaveStaleHtile(address, size))
        {
            return;
        }

        List<StaleHtile>? work = null;
        using (var held = _lock.Hold())
        {
            List<ulong>? gone = null;
            foreach (var (htileAddress, metadata) in _staleHtiles)
            {
                if (!_surfaceMetadata.TryGetValue(htileAddress, out var registered) || !ReferenceEquals(registered, metadata) ||
                    metadata.Kind != SurfaceMetadataKind.HTile || metadata.Invalidated || metadata.StaleMask == 0)
                {
                    (gone ??= []).Add(htileAddress);
                    continue;
                }

                var slices = StaleSlicesIn(htileAddress, metadata, address, size);
                if (slices == 0)
                {
                    continue;
                }

                // The bits clear before the words are written, so nothing the generation reads generates them again.
                metadata.ClearStale(slices);
                (work ??= []).Add(new StaleHtile(htileAddress, metadata.StaleImage, metadata.StaleImageLayer, slices, metadata.StaleSliceSize,
                    metadata.StaleRangeSize, metadata.StaleDepthClear, metadata.StaleStencilClear));
                if (metadata.StaleMask == 0)
                {
                    (gone ??= []).Add(htileAddress);
                }
            }

            if (gone != null)
            {
                foreach (var htileAddress in gone)
                {
                    _staleHtiles.Remove(htileAddress);
                }

                RebuildStaleHtileSpansLocked();
            }
        }

        if (work == null)
        {
            return;
        }

        foreach (var entry in work)
        {
            for (var slice = 0u; slice < 32; slice++)
            {
                if ((entry.Slices & (1u << (int)slice)) != 0)
                {
                    GenerateHtileSlice(in entry, slice);
                }
            }
        }
    }

    // The texture format picks how the depth is read; the guest format what it means. Metal backs a 16-bit guest depth
    // with stencil (D16UnormS8Uint) as Depth32FloatStencil8, while the guest's memory holds the 16-bit codes the writeback
    // narrows it to, so its keys are those codes (upstream keys each encoding by what the image holds, TilerShaders.cs
    // CreateHtileGeneration; its D16S8 fallback backing is D24 and keys 24-bit codes).
    internal static bool TryHtileDepthEncoding(ulong pixelFormat, GpuFormat guestFormat, out MetalHtileDepthEncoding encoding,
        out uint depthBytes)
    {
        switch (pixelFormat)
        {
            case (ulong)MtlPixelFormat.Depth32Float or (ulong)MtlPixelFormat.Depth32FloatStencil8
                when guestFormat is GpuFormat.D16Unorm or GpuFormat.D16UnormS8Uint:
                encoding = MetalHtileDepthEncoding.Float32AsUnorm16;
                depthBytes = 4;
                return true;
            case (ulong)MtlPixelFormat.Depth16Unorm:
                encoding = MetalHtileDepthEncoding.Unorm16;
                depthBytes = 2;
                return true;
            case (ulong)MtlPixelFormat.Depth32Float:
            case (ulong)MtlPixelFormat.Depth32FloatStencil8:
                encoding = MetalHtileDepthEncoding.Float32;
                depthBytes = 4;
                return true;
            default:
                encoding = default;
                depthBytes = 0;
                return false;
        }
    }

    // The clear depth as the texture stores it, so quantisation of a 16-bit texture does not read as a written pixel.
    internal static uint StoredClearDepth(MetalHtileDepthEncoding encoding, float clear) => encoding switch
    {
        MetalHtileDepthEncoding.Unorm16 or MetalHtileDepthEncoding.Float32AsUnorm16 =>
            (uint)Math.Round(Math.Clamp((double)clear, 0.0, 1.0) * 65535.0),
        _ => BitConverter.SingleToUInt32Bits(clear),
    };

    private void GenerateHtileSlice(in StaleHtile entry, uint slice)
    {
        var sliceAddress = entry.Address + (slice * entry.SliceSize);
        if ((slice + 1) * entry.SliceSize > entry.RangeSize)
        {
            return;
        }

        // The words' slice is the surface's own; the texture layer it was rendered to follows from where the surface
        // starts in the image.
        var imageLayer = (ulong)entry.ImageLayer + slice;

        nint texture;
        MetalHtileGeneration generation;
        using (var held = _lock.Hold())
        {
            // A depth image that is gone, or no longer the one rendered to, leaves nothing to generate from: the words stay
            // as the guest left them (upstream does the same).
            if (_slots.TryGet(entry.Image) is not { } image || image.Texture == 0 || !image.Description.IsDepth ||
                image.FirstLevel != 0 || imageLayer >= image.Description.TransferLayers ||
                !TryHtileDepthEncoding(image.Shape.PixelFormat, image.Description.PixelFormat, out var encoding, out var depthBytes))
            {
                Interlocked.Increment(ref _htileSlicesRefused);
                return;
            }

            var width = image.Shape.Width;
            var height = image.Shape.Height;
            if (width == 0 || height == 0 || HtileAddressing.SliceSize(width, height) != entry.SliceSize)
            {
                Interlocked.Increment(ref _htileSlicesRefused);
                MetalV2Diagnostics.WarnOnce(
                    "htile-slice-size",
                    $"Stale HTile words cover a depth image of another size and stay as the guest left them: " +
                    $"{width}x{height} slice_size=0x{entry.SliceSize:X}.");
                return;
            }

            if (image.OwesStencilAlone && image.IsCpuDirty)
            {
                // The words hold the depth range too, and a bind that used the stencil alone left the depth plane stale.
                SynchronizeAliases(entry.Image, takesGpuOwnership: false, role: "htile");
                RefreshFromGuest(image);
            }

            var stencil = image.Description.Metadata.StencilCompressed && MetalGuestFormats.HasStencilPlane((MtlPixelFormat)image.Shape.PixelFormat);
            var clear = Math.Clamp(entry.DepthClear, 0f, 1f);
            texture = image.Texture;
            generation = new MetalHtileGeneration(encoding, depthBytes, stencil, image.Shape.PixelFormat, width, height,
                image.Shape.SampleCount, (uint)imageLayer,
                StoredClearDepth(encoding, entry.DepthClear), entry.StencilClear, (uint)Math.Round(clear * 16383.0));
        }

        var destination = _guestMemory.ResolveWritable(sliceAddress, entry.SliceSize);
        if (!destination.IsValid || destination.Size < entry.SliceSize)
        {
            Interlocked.Increment(ref _htileSlicesRefused);
            MetalV2Diagnostics.WarnOnce(
                $"htile-unwritable:{sliceAddress:X}",
                $"The HTile words of a rendered depth slice could not be written: no writable window over " +
                $"0x{sliceAddress:X16}+0x{entry.SliceSize:X} ({_guestMemory.DescribeResolve(sliceAddress, entry.SliceSize)}).");
            return;
        }

        _owner.LandHeldCopies(sliceAddress, entry.SliceSize);
        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, texture);
        if (!_transfer.EncodeHtileGeneration(context, texture, in generation, destination))
        {
            Interlocked.Increment(ref _htileSlicesRefused);
            MetalV2Diagnostics.WarnOnce(
                "htile-generation-refused",
                $"The HTile words of a rendered depth slice could not be generated: htile=0x{sliceAddress:X16} " +
                $"format={generation.PixelFormat} {generation.Width}x{generation.Height} slice={slice}.");
            return;
        }

        Interlocked.Increment(ref _htileSlicesGenerated);
        // A GPU store into guest memory: a read waits for it, and a guest store into the words waits for it too.
        NoteOwnGuestWrite(sliceAddress, entry.SliceSize);
        FenceWriteback(sliceAddress, entry.SliceSize, context.SubmissionSerial, MetalWritebackCause.HostRead);
        // The stale bit is already clear: should this submission fail, the words never land, and the owner counts it.
        _owner.NoteHtileGenerationRecorded(context.SubmissionSerial);
    }

    /// <summary>
    /// A dispatch the shared engine recognised as a masked HTILE depth clear (RenderExecutor.DecodeMaskedHtileClear) cleared
    /// the HTile at [address, address + size) to <paramref name="depth"/>: the depth surface behind a single-slice HTile of that
    /// size loads as cleared at its next bind, and a sample before that bind reads the clear. With <paramref name="stencil"/> the
    /// words' stencil field is cleared too: the next bind that uses stencil loads that clear.
    /// </summary>
    public void NoteMaskedHtileDepthClear(ulong address, ulong size, float depth, bool stencil = false)
    {
        using var held = _lock.Hold();
        var registered = _surfaceMetadata.TryGetValue(address, out var metadata) && metadata.Kind == SurfaceMetadataKind.HTile;
        // A clear of the depth alone keeps the stencil bits of the words, so a stencil clear no bind has loaded stays pending.
        stencil |= registered
            ? (metadata!.StencilClearMask & 1) != 0
            : _maskedHtileDepthClears.TryGetValue(address, out var earlier) && earlier.Size == size && earlier.Stencil;
        ForgetMaskedHtileDepthClearsLocked(address, size);
        _maskedHtileDepthClears[address] = (size, depth, stencil);
        if (registered)
        {
            ApplyMaskedHtileDepthClearLocked(address, metadata!);
        }
    }

    internal int MaskedHtileDepthClearCount
    {
        get
        {
            using var held = _lock.Hold();
            return _maskedHtileDepthClears.Count;
        }
    }

    // Caller holds the lock. The registration's slice count is the depth image's transfer layers; its size the HTile's.
    private void ApplyMaskedHtileDepthClearLocked(ulong address, SurfaceMetadata metadata)
    {
        if (!_maskedHtileDepthClears.TryGetValue(address, out var clear) || metadata.SliceCount != 1 || metadata.Size != clear.Size)
        {
            return;
        }

        metadata.Invalidated = false;
        metadata.SetSliceClear(0, true);
        metadata.DepthClearValue = clear.Depth;
        metadata.HasDepthClearValue = true;
        if (clear.Stencil)
        {
            metadata.StencilClearMask |= 1;
        }

        NoteHtileClearPendingLocked();
    }

    // A host write of guest bytes over HTile words: they are the guest's now, neither stale nor a masked clear. Caller holds
    // the lock.
    private void ForgetHtileWordsLocked(ulong address, ulong size)
    {
        ForgetMaskedHtileDepthClearsLocked(address, size);
        if (_staleHtiles.Count == 0)
        {
            return;
        }

        foreach (var (htileAddress, metadata) in _staleHtiles)
        {
            var slices = StaleSlicesIn(htileAddress, metadata, address, size);
            if (slices != 0)
            {
                metadata.ClearStale(slices);
            }
        }
    }

    // A guest write over the words, or the clear being taken, ends a masked clear and a fill of part of a slice. Caller holds the lock.
    private void ForgetMaskedHtileDepthClearsLocked(ulong address, ulong size)
    {
        ForgetPartialHtileFillsLocked(address, size);
        if (_maskedHtileDepthClears.Count == 0)
        {
            return;
        }

        List<ulong>? gone = null;
        foreach (var (start, clear) in _maskedHtileDepthClears)
        {
            if (start < address + size && address < start + clear.Size)
            {
                (gone ??= []).Add(start);
            }
        }

        if (gone is not null)
        {
            foreach (var start in gone)
            {
                _maskedHtileDepthClears.Remove(start);
            }
        }
    }
}

internal enum MetalHtileDepthEncoding : uint
{
    Unorm16 = 0,
    Float32 = 2,
    /// <summary>A float texture holding a 16-bit guest depth: keyed and normalised by the 16-bit code.</summary>
    Float32AsUnorm16 = 3,
}

/// <summary>What one HTile slice is generated from (upstream HtileGenerationLayout plus the texture's format).</summary>
internal readonly record struct MetalHtileGeneration(
    MetalHtileDepthEncoding Encoding,
    uint DepthBytes,
    bool Stencil,
    ulong PixelFormat,
    uint Width,
    uint Height,
    uint Samples,
    uint Slice,
    uint ClearDepthStored,
    uint ClearStencil,
    uint ClearQuantized);
