// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Upstream's per-layer change tracking of big texture arrays (GuestImageCache.Layers.cs, #1264). A game streams such an
/// array layer by layer, and each store used to cost the upload of every layer. Here a store takes the page watch of the
/// layers it reaches and makes those stale, and unmapping some layers of an array in partially resident memory keeps the
/// array: what is unmapped reads as zero.
///
/// SHARPEMU_METAL_V2_LAYER_TRACKING=0 invalidates and releases whole arrays, as before. A live switch: the layer sets are
/// kept either way (MetalCachedImage.DirtyLayers), only what is made of them changes.
/// </summary>
internal sealed partial class MetalImageCache
{
    private readonly record struct ReloadRun(ulong Start, ulong End, bool Unmapped);

    private bool? _layerTrackingOverride;
    private long _layerStores, _layerUnmapsKept, _layerReloads, _layerReloadBytes, _layersZeroed;

    /// <summary>The live switch, or what a test set for this cache.</summary>
    internal bool LayerTrackingEnabled
    {
        get => _layerTrackingOverride ?? LiveSwitches.LayerTracking.Value != 0;
        set => _layerTrackingOverride = value;
    }

    /// <summary>Test hook: guest stores that cost their layers alone, unmaps an array outlived, refreshes that reloaded
    /// layers alone, the bytes of those, and the bytes of unmapped layers cleared.</summary>
    internal (long Stores, long UnmapsKept, long Reloads, long ReloadedBytes, long ZeroedBytes) LayerCounts =>
        (Interlocked.Read(ref _layerStores), Interlocked.Read(ref _layerUnmapsKept), Interlocked.Read(ref _layerReloads),
            Interlocked.Read(ref _layerReloadBytes), Interlocked.Read(ref _layersZeroed));

    private string LayerTrackingText()
    {
        var counts = LayerCounts;
        return $"array_layers=[stores:{counts.Stores},unmaps_kept:{counts.UnmapsKept},reloads:{counts.Reloads}," +
            $"reloaded_mib:{counts.ReloadedBytes / (1024.0 * 1024.0):F1},zeroed_mib:{counts.ZeroedBytes / (1024.0 * 1024.0):F1}]";
    }

    // The layers the range reaches go stale and lose their watch, and the others keep both. False for an image the
    // whole path must take: one that does not track layers, one still holding GPU-written bytes guest memory lacks, and
    // one not watched over all of its bytes, which may have missed a store elsewhere. Caller holds the lock.
    private bool TryInvalidateLayersLocked(MetalCachedImage image, ulong address, ulong size)
    {
        if (image.IsGpuModified || !CanTakeLayers(image) || !image.TryGetLayers(address, size, out var first, out var last))
        {
            return false;
        }

        TakeLayersLocked(image, first, last);
        Interlocked.Increment(ref _layerStores);
        return true;
    }

    private bool CanTakeLayers(MetalCachedImage image)
    {
        ref readonly var data = ref image.Description.Data;
        return LayerTrackingEnabled && image.TracksLayers && !image.IsWindowLinearView &&
            image.WatchBegin == data.Address && image.WatchEnd == data.Address + data.Size;
    }

    private void TakeLayersLocked(MetalCachedImage image, uint first, uint last)
    {
        image.MarkCpuDirty(MetalImageDirtyCause.CpuWrite, first * image.LayerBytes, (last + 1) * image.LayerBytes);
        var unwatched = image.UnwatchedLayers!;
        for (var layer = first; layer <= last;)
        {
            if (unwatched.Contains(layer))
            {
                layer++;
                continue;
            }

            var begin = layer;
            while (layer <= last && !unwatched.Contains(layer))
            {
                layer++;
            }

            unwatched.Add(begin, layer - 1);
            _pages.RemoveWatch(
                image.Description.Data.Address + (begin * image.LayerBytes), (layer - begin) * image.LayerBytes, blockReads: false);
        }
    }

    private void WatchLayersLocked(MetalCachedImage image, LayerSet unwatched)
    {
        var cursor = 0u;
        while (unwatched.TryNextRun(true, ref cursor, out var first, out var length))
        {
            var start = first * image.LayerBytes;
            // As for a whole image (WatchImageLocked): a store while nothing watched went unseen.
            image.ForgetNoise(start, start + (length * image.LayerBytes));
            _pages.AddWatch(image.Description.Data.Address + start, length * image.LayerBytes, blockReads: false);
        }

        unwatched.Clear();
    }

    private void UnwatchRemainingLayersLocked(MetalCachedImage image, LayerSet unwatched)
    {
        var cursor = 0u;
        while (unwatched.TryNextRun(false, ref cursor, out var first, out var length))
        {
            _pages.RemoveWatch(
                image.Description.Data.Address + (first * image.LayerBytes), length * image.LayerBytes, blockReads: false);
        }

        unwatched.Clear();
    }

    // The guest unmapped some layers of an array in partially resident memory and others stay mapped: the unmapped ones
    // read as zero, and the texture may be the only holder of what the GPU wrote into the others. An array the GPU wrote
    // keeps its stale runs apart; with no room for one more it goes, as every image did. Caller holds the lock.
    private bool TryKeepOtherLayersLocked(MetalCachedImage image, ulong address, ulong size)
    {
        ref readonly var data = ref image.Description.Data;
        if (!LayerTrackingEnabled || !image.TracksLayers || image.IsWindowLinearView ||
            !ResidentImageBacking.IsPartlyResident(_backing, data.Address, data.Size) ||
            !image.TryGetLayers(address, size, out var first, out var last) || !HoldsMappedLayerOutside(image, first, last))
        {
            return false;
        }

        if (image.IsGpuModified)
        {
            if (!CanTakeLayers(image) || !image.CanAddStaleRun(first * image.LayerBytes, (last + 1) * image.LayerBytes))
            {
                return false;
            }

            TakeLayersLocked(image, first, last);
        }
        else if (!TryInvalidateLayersLocked(image, address, size))
        {
            image.InvalidateCpuWrite(address, size);
            UnwatchImageLocked(image);
        }

        // Levels cleared because they were unmapped (TryRefreshHeldLevels) may hold texels again that are unmapped now.
        image.ZeroedLevelsTexture = 0;
        Interlocked.Increment(ref _layerUnmapsKept);
        return true;
    }

    // One unmap over several mappings is told mapping by mapping before the first view goes away, so a layer told of
    // earlier still counts as mapped: what the guest unmapped is asked too.
    private bool HoldsMappedLayerOutside(MetalCachedImage image, uint first, uint last)
    {
        lock (_guestUnmappedGate)
        {
            for (var layer = 0u; layer < image.Description.Resources.Layers; layer++)
            {
                var address = image.Description.Data.Address + (layer * image.LayerBytes);
                if ((layer < first || layer > last) && ResidentImageBacking.IsMapped(_backing, address, 1) &&
                    !_guestUnmapped.Contains(address, 1))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // The guest mapped some layers of an array the GPU wrote: they hold what guest memory holds now, and the texture alone
    // holds the rest. The unmap's counterpart (TryKeepOtherLayersLocked), under its conditions. Caller holds the lock.
    private bool TryTakeMappedLayersLocked(MetalCachedImage image, ulong address, ulong size)
    {
        if (!TakesMappedLayers(image, address, size, out var first, out var last))
        {
            return false;
        }

        TakeLayersLocked(image, first, last);
        Interlocked.Increment(ref _layerStores);
        return true;
    }

    private bool TakesMappedLayers(MetalCachedImage image, ulong address, ulong size, out uint first, out uint last)
    {
        first = last = 0;
        return image.IsGpuModified && CanTakeLayers(image) && image.TryGetLayers(address, size, out first, out last) &&
            image.CanAddStaleRun(first * image.LayerBytes, (last + 1) * image.LayerBytes);
    }

    // Whether everything the GPU wrote over a range the guest mapped stays in its textures: then nothing has to reach guest
    // memory first, which the GPU worker, where a mapping is told, cannot wait for. Caller holds the lock.
    private bool KeepsGpuWritesOverMappedLocked(ulong address, ulong size)
    {
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: true))
        {
            if (_slots.TryGet(imageIdentifier) is { IsGpuModified: true } image && !TakesMappedLayers(image, address, size, out _, out _))
            {
                return false;
            }
        }

        return !(MayHaveStencilPlane(address, size) && OwesStencilPlaneInRangeLocked(address, size));
    }

    // The refresh of an array stale over some of its layers: those alone, however many. An array in partially resident
    // memory comes here when every layer is stale too, and has the layers without a mapped page cleared on the GPU instead
    // of staged. False leaves the image to the ordinary refresh.
    private bool TryRefreshLayers(MetalCachedImage image, bool reads)
    {
        Span<(ulong Start, ulong End)> wanted = stackalloc (ulong, ulong)[(2 * MetalCachedImage.MaxRuns) + 1];
        var staleRuns = image.StaleRuns;
        var leavesNoise = reads && image.NoiseRuns.Length != 0;
        if (leavesNoise)
        {
            staleRuns = wanted[..image.StaleRunsToRead(wanted)];
        }

        if (PlanLayerReload(image, staleRuns) is not { } runs)
        {
            return false;
        }

        var cause = image.DirtyCause;
        var anyHoisted = false;
        ulong bytes = 0;
        ulong zeroed = 0;
        foreach (var run in runs)
        {
            if (run.Unmapped)
            {
                if (!TryClearLayers(image, run.Start, run.End))
                {
                    NoteHoistedUse(image, anyHoisted);
                    return false;
                }

                zeroed += run.End - run.Start;
                continue;
            }

            if (!TryReloadRun(image, run.Start, run.End, cause, wholeStale: false, ref anyHoisted))
            {
                return false;
            }

            bytes += run.End - run.Start;
        }

        NoteHoistedUse(image, anyHoisted);
        if (!leavesNoise)
        {
            // Every stale byte was reloaded; a full run set may have kept a run whole that it could not cut.
            image.RefreshComplete();
        }

        _partialUploadBytesSaved += (long)(image.Description.Data.Size - bytes);
        Interlocked.Increment(ref _layerReloads);
        Interlocked.Add(ref _layerReloadBytes, (long)bytes);
        Interlocked.Add(ref _layersZeroed, (long)zeroed);
        return true;
    }

    // The runs of whole layers to reload, none larger than one transfer, each stale part widened to where the transfer
    // plan can cut. Null for an image the ordinary refresh must take.
    private List<ReloadRun>? PlanLayerReload(MetalCachedImage image, ReadOnlySpan<(ulong Start, ulong End)> staleRuns)
    {
        if (!LayerTrackingEnabled || !SubRangeTransfersEnabled || !image.TracksLayers || image.FirstLevel != 0 ||
            image.DirtyLayers is not { Any: true } dirty)
        {
            return null;
        }

        ref readonly var data = ref image.Description.Data;
        var cursor = 0u;
        var every = !dirty.TryNextRun(false, ref cursor, out _, out _);
        var sparse = ResidentImageBacking.IsPartlyResident(_backing, data.Address, data.Size) &&
            !ResidentImageBacking.IsMapped(_backing, data.Address, data.Size);
        if (every && (!sparse || image.IsGpuModified))
        {
            return null;
        }

        var runs = new List<ReloadRun>();
        var pieceLayers = (uint)Math.Max(TransferPieceBytes / image.LayerBytes, 1);
        cursor = 0;
        while (dirty.TryNextRun(true, ref cursor, out var first, out var length))
        {
            for (var layer = first; layer < first + length;)
            {
                var unmapped = sparse && IsLayerUnmapped(image, layer);
                var end = layer + 1;
                while (end < first + length && end - layer < pieceLayers && (!sparse || IsLayerUnmapped(image, end) == unmapped))
                {
                    end++;
                }

                foreach (var stale in staleRuns)
                {
                    var run = (Start: Math.Max(stale.Start, layer * image.LayerBytes), End: Math.Min(stale.End, end * image.LayerBytes));
                    if (run.End <= run.Start)
                    {
                        continue;
                    }

                    if (!TryWidenRun(image, ref run))
                    {
                        return null;
                    }

                    runs.Add(new ReloadRun(run.Start, run.End, unmapped));
                }

                layer = end;
            }
        }

        return runs.Count == 0 ? null : runs;
    }

    private bool TryClearLayers(MetalCachedImage image, ulong start, ulong end)
    {
        ref readonly var description = ref image.Description;
        if (TryUnmapSparseLayers(image, (uint)(start / image.LayerBytes), (uint)((end - 1) / image.LayerBytes)))
        {
            image.RefreshComplete(start, end);
            return true;
        }

        var context = _owner.BeginTransfer(MetalTransferCause.Upload, image.Texture);
        if (!_transfer.TryEncodeZeroLevels(context, in description, ResidentRange(image), image.Texture, start, end - start, image.FirstLevel))
        {
            return false;
        }

        TraceTransfer("clear-layers", image, start, end, "unmapped");
        image.RefreshComplete(start, end);
        return true;
    }

    private bool IsLayerUnmapped(MetalCachedImage image, uint layer) =>
        !ResidentImageBacking.HoldsMappedPage(_backing, image.Description.Data.Address + (layer * image.LayerBytes), image.LayerBytes);
}
