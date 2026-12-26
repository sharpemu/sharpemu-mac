// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A render target the guest wrote with the CPU is uploaded before a pass renders into
/// it, but a pass that clears the whole target, or whose first draw overwrites all of it
/// (MetalPassLoads), never looks at what the upload put there. On Demon's Souls' title
/// screen that is ~4 ms of GPU time a frame. Which of the two a pass is only becomes
/// known when it begins, so an attachment acquire leaves the upload, and the GPU-write
/// bookkeeping that follows it, to BeginRendering (ResolveDeferredRefresh), which either
/// drops the upload or makes it.
///
/// While it waits the image is in an ordinary state - CPU-dirty and not GPU-modified -
/// and every other path that uses its texture uploads it first, as for any dirty image.
/// What the wait changes is only that the image is not yet marked as written by the
/// pass, so anything that could look at it differently because of that resolves the
/// wait first: a texture acquire, a copy's refresh, a clear encoded by the host, another
/// attachment over the same bytes, the end of the draw's preparation, a binding reset
/// and a command-buffer flush.
/// </summary>
internal sealed partial class MetalImageCache
{
    // The view a pass will name the attachment by, the image, and the GPU-write marking
    // the acquire left for later: a colour target, or a depth target and whether it
    // writes only the stencil plane.
    // BaseLayer and LayerCount are the layers the view names, for layered deferral.
    private readonly record struct DeferredRefresh(nint View, ResourceSlotIdentifier Identifier,
        MetalCachedImage Image, bool Depth, bool StencilOnly, bool AliasesPending, uint BaseLayer, uint LayerCount);

    private readonly List<DeferredRefresh> _deferredRefreshes = [];

    // Mirrors _deferredRefreshes.Count so the recording thread can ask without the lock.
    private int _deferredRefreshCount;

    private long _refreshesSkipped;
    private long _refreshSkippedBytes;

    /// <summary>Whether an attachment acquire left an upload for the next pass to decide.</summary>
    public bool HasDeferredRefreshes => Volatile.Read(ref _deferredRefreshCount) != 0;

    /// <summary>
    /// Whether one of the waiting attachments is among these images: a holder of many bindings whose stamps name them (the
    /// texture itself and every image over its bytes) has to resolve the wait first; for any other it changes nothing. The
    /// worker's own list: only it defers and drains.
    /// </summary>
    internal bool DefersRefreshOfAny<TValue>(Dictionary<MetalCachedImage, TValue> images)
    {
        for (var index = 0; index < _deferredRefreshes.Count; index++)
        {
            if (images.ContainsKey(_deferredRefreshes[index].Image))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Uploads dropped because the pass overwrote the whole image, and their guest bytes.</summary>
    public (long Refreshes, long Bytes) TakeSkippedRefreshes() =>
        (Interlocked.Exchange(ref _refreshesSkipped, 0), Interlocked.Exchange(ref _refreshSkippedBytes, 0));

    // Whether an attachment acquire may leave this image's upload to the pass. Only an
    // image that is dirty and holds nothing the GPU wrote: a GPU-modified one refreshes a
    // run at most (RefreshFromGuest), and its texture is the truth everywhere else.
    private static bool CanDeferRefresh(MetalCachedImage image) =>
        MetalV2Diagnostics.SkipOverwrittenRefresh && image.IsCpuDirty && !image.IsGpuModified &&
        // An array is never skipped (CoversWholeImage), and a sparse one maps its layers in the
        // upload, which has to happen before its views are handed out.
        SparseOf(image) is null &&
        image.Texture != 0 && !ImageDescription.IsEmptyRange(image.Description.Data);

    // Caller holds the lock.
    private void DeferRefreshLocked(nint view, ResourceSlotIdentifier identifier, MetalCachedImage image,
        bool depth, bool stencilOnly, bool aliasesPending, uint baseLayer, uint layerCount)
    {
        _deferredRefreshes.Add(new DeferredRefresh(
            view, identifier, image, depth, stencilOnly, aliasesPending, baseLayer, layerCount));
        Volatile.Write(ref _deferredRefreshCount, _deferredRefreshes.Count);
    }

    // Takes the entry at index out of the list before it is resolved: the upload can end
    // up flushing the command buffer, and the flush drains whatever is left.
    private DeferredRefresh TakeDeferredLocked(int index)
    {
        var entry = _deferredRefreshes[index];
        _deferredRefreshes.RemoveAt(index);
        Volatile.Write(ref _deferredRefreshCount, _deferredRefreshes.Count);
        return entry;
    }

    /// <summary>
    /// Resolves, by uploading, every waiting attachment that is this image or shares guest
    /// bytes with it. An attachment acquire calls it first: synchronizing this image's
    /// aliases has to see the other one as the GPU-written target it is about to be.
    /// Caller holds the lock.
    /// </summary>
    private void DrainOverlappingDeferredRefreshesLocked(MetalCachedImage image)
    {
        if (_deferredRefreshes.Count == 0)
        {
            return;
        }

        var address = image.Description.Data.Address;
        var size = image.Description.Data.Size;
        for (var index = 0; index < _deferredRefreshes.Count;)
        {
            var waiting = _deferredRefreshes[index].Image;
            if (waiting == image || waiting.Overlaps(address, size) || image.Overlaps(
                    waiting.Description.Data.Address, waiting.Description.Data.Size))
            {
                CompleteDeferredLocked(TakeDeferredLocked(index), overwritten: false);
                index = 0;
                continue;
            }

            index++;
        }
    }

    /// <summary>Uploads every waiting attachment and marks it written, as its acquire would have.</summary>
    public void DrainDeferredRefreshes()
    {
        if (!HasDeferredRefreshes)
        {
            return;
        }

        // A flush or a host clear can run inside a cache call that already holds the lock.
        if (_lock.IsHeldByCurrentThread)
        {
            DrainDeferredRefreshesLocked();
            return;
        }

        using var held = _lock.Hold();
        DrainDeferredRefreshesLocked();
    }

    /// <summary>Uploads, and marks written, the waiting attachments whose texture is one of these.</summary>
    public void DrainDeferredRefreshesOf(ReadOnlySpan<nint> textures)
    {
        if (!HasDeferredRefreshes || textures.IsEmpty)
        {
            return;
        }

        if (_lock.IsHeldByCurrentThread)
        {
            DrainDeferredRefreshesOfLocked(textures);
            return;
        }

        using var held = _lock.Hold();
        DrainDeferredRefreshesOfLocked(textures);
    }

    private void DrainDeferredRefreshesOfLocked(ReadOnlySpan<nint> textures)
    {
        for (var index = 0; index < _deferredRefreshes.Count;)
        {
            if (textures.Contains(_deferredRefreshes[index].Image.Texture))
            {
                CompleteDeferredLocked(TakeDeferredLocked(index), overwritten: false);
                index = 0;
                continue;
            }

            index++;
        }
    }

    // Caller holds the lock.
    private void DrainDeferredRefreshesLocked()
    {
        if (_deferredRefreshes.Count == 0)
        {
            return;
        }

        while (_deferredRefreshes.Count != 0)
        {
            CompleteDeferredLocked(TakeDeferredLocked(0), overwritten: false);
        }

        Epochs.NoteBindingChanged();
    }

    /// <summary>
    /// Resolves the waiting attachment a pass about to begin names by view. Overwritten
    /// says the pass replaces every texel of the attachment (a clear load action or an
    /// elided load); the colour or depth planes it covers are the caller's to judge, the
    /// image's subresources are judged here. Called before the pass's encoder exists.
    /// </summary>
    public void ResolveDeferredRefresh(nint view, bool overwritten, bool stencilOverwritten = false)
    {
        if (!HasDeferredRefreshes || view == 0)
        {
            return;
        }

        if (_lock.IsHeldByCurrentThread)
        {
            ResolveDeferredRefreshLocked(view, overwritten, stencilOverwritten);
            return;
        }

        using var held = _lock.Hold();
        ResolveDeferredRefreshLocked(view, overwritten, stencilOverwritten);
    }

    private void ResolveDeferredRefreshLocked(nint view, bool overwritten, bool stencilOverwritten)
    {
        for (var index = 0; index < _deferredRefreshes.Count; index++)
        {
            if (_deferredRefreshes[index].View != view)
            {
                continue;
            }

            var entry = TakeDeferredLocked(index);
            var whole = overwritten && CoversWholeImage(entry, stencilOverwritten);
            CompleteDeferredLocked(
                entry, whole, layerOverwritten: overwritten && !whole && LayerDeferEnabled && CoversViewLayer(entry));
            return;
        }
    }

    // Whether a pass that overwrites the attachment overwrites every byte the image owns:
    // one subresource, so the attachment is all of it, and for a depth target every plane
    // the image has.
    private static bool CoversWholeImage(in DeferredRefresh entry, bool stencilOverwritten)
    {
        var image = entry.Image;
        var shape = image.Shape;
        if (shape.MipLevels != 1 || shape.ArrayLength != 1 || image.Description.IsVolume ||
            shape.TextureType == Mtl.TextureType3D)
        {
            return false;
        }

        if (!entry.Depth)
        {
            return true;
        }

        var aspects = ViewFormatRules.DepthAspects(image.Description.PixelFormat);
        if ((aspects & GpuImageAspect.DepthBit) == 0)
        {
            // A stencil-only target is not worth the cases it would take.
            return false;
        }

        var hasStencil = (aspects & GpuImageAspect.StencilBit) != 0 || image.Description.HasStencil;
        return !hasStencil || stencilOverwritten;
    }

    // Makes or drops the upload, then marks the image written by the pass exactly as the
    // acquire used to right after its refresh. Caller holds the lock.
    private void CompleteDeferredLocked(in DeferredRefresh entry, bool overwritten, bool layerOverwritten = false)
    {
        var image = entry.Image;
        (MetalImageDirtyCause Cause, (ulong Start, ulong End)[] Runs, (ulong Start, ulong End)[] Noise)? stale = null;
        if (entry.AliasesPending && (!overwritten || !TryDiscardOverwrittenAliases(entry.Identifier)))
        {
            SynchronizeAliases(entry.Identifier, takesGpuOwnership: true, role: overwritten ? "rt-overwrite" : "rt-load",
                replaces: overwritten);
        }
        if (overwritten)
        {
            // The pass overwrites what it binds; every texel only for a one-subresource image.
            NoteRefusedRewrite(image, whole: SingleSubresource(image));
        }

        if (overwritten && image.IsCpuDirty)
        {
            Interlocked.Increment(ref _refreshesSkipped);
            Interlocked.Add(
                ref _refreshSkippedBytes,
                (long)(image.Description.Data.Size + (image.Description.HasStencil ? image.Description.Stencil.Size : 0)));
            image.RefreshComplete();
        }
        else if (!TryLeaveOtherLayersStale(in entry, layerOverwritten, out stale))
        {
            RefreshFromGuest(image);
        }

        if (entry.Depth)
        {
            image.MarkGpuModified(depthPlaneChanged: !entry.StencilOnly);
        }
        else
        {
            image.MarkGpuModified();
        }

        image.NoteLayerWrite(entry.BaseLayer, entry.LayerCount);

        NoteLinearGpuWrite(image);
        image.GpuWriteSerial = _owner.CurrentSerial;
        image.NoteUse(image.GpuWriteSerial);
        if (stale is { } left)
        {
            // The layers this pass neither wrote nor read stay stale under the GPU write; their next use refreshes
            // just them (TryRefreshDirtyRun), or a later pass that overwrites them drops them as this one did.
            foreach (var (start, end) in left.Runs)
            {
                image.MarkCpuDirty(left.Cause, start, end);
                foreach (var noise in left.Noise)
                {
                    if (noise.Start < end && noise.End > start)
                    {
                        image.NoteNoiseRun(Math.Max(noise.Start, start), Math.Min(noise.End, end));
                    }
                }
            }
        }
    }

    // SHARPEMU_METAL_V2_LAYER_DEFER (on; =0 off): an array target's upload waits for its pass as a single-layer
    // target's does, a GPU-written one's too, and a pass proven to overwrite the one layer its view names drops that
    // layer's stale bytes. Demon's Souls clears each of its four 1024x1024 shadow cascades in its own pass, and the
    // array was uploaded whole, 16 MiB, before the first of them every frame.
    internal bool LayerDeferEnabled { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LAYER_DEFER") != "0";

    private long _layerRefreshSkippedLayers, _layerRefreshSkippedBytes;

    /// <summary>Layers whose upload a proven overwrite dropped, and their stale guest bytes.</summary>
    internal (long Layers, long Bytes) TakeLayerRefreshSkipped() =>
        (Interlocked.Exchange(ref _layerRefreshSkippedLayers, 0), Interlocked.Exchange(ref _layerRefreshSkippedBytes, 0));

    // An array whose stale layers may wait under a pass on some of its layers: one level, not a volume, no stencil
    // plane (a run never carries one) and no sparse residency. Its layers must tile its bytes (TryLayerBytes).
    private static bool LayeredDeferralShape(MetalCachedImage image) =>
        image.Description.IsLayered && image.Description.Resources.Levels == 1 && image.Shape.MipLevels == 1 &&
        image.Description.Samples <= 1 && !image.Description.HasStencil && !image.Description.IsVolume && image.Shape.TextureType != Mtl.TextureType3D &&
        SparseOf(image) is null && image.Texture != 0 && !ImageDescription.IsEmptyRange(image.Description.Data);

    // A GPU-written array stale over some layers may leave the upload to its pass too: the pass may overwrite them,
    // or not touch them at all.
    private bool CanDeferLayerRefresh(MetalCachedImage image) =>
        LayerDeferEnabled && MetalV2Diagnostics.SkipOverwrittenRefresh && image.IsCpuDirty && image.IsGpuModified &&
        LayeredDeferralShape(image);

    // Whether a pass that overwrites the attachment overwrites every byte of the one layer its view names: a
    // single-layer view of a one-level array, a depth target's depth plane with no stencil.
    private static bool CoversViewLayer(in DeferredRefresh entry)
    {
        if (entry.LayerCount != 1 || !LayeredDeferralShape(entry.Image))
        {
            return false;
        }

        if (!entry.Depth)
        {
            return true;
        }

        var aspects = ViewFormatRules.DepthAspects(entry.Image.Description.PixelFormat);
        return (aspects & GpuImageAspect.DepthBit) != 0 && (aspects & GpuImageAspect.StencilBit) == 0;
    }

    // Instead of the upload: drops the stale bytes of the view's layers when the pass is proven to overwrite them,
    // and leaves the stale layers it does not touch stale. True with the runs still stale afterwards (or none);
    // false - and the caller uploads as before - when the pass reads a stale layer, the cut would split a stale run
    // the image has no room to hold as two (one interval never has), or what is left is not runs a later refresh
    // makes exactly.
    private bool TryLeaveOtherLayersStale(
        in DeferredRefresh entry, bool layerOverwritten,
        out (MetalImageDirtyCause Cause, (ulong Start, ulong End)[] Runs, (ulong Start, ulong End)[] Noise)? stale)
    {
        stale = null;
        var image = entry.Image;
        if (!LayerDeferEnabled || !image.IsCpuDirty || !LayeredDeferralShape(image) ||
            !_transfer.TryLayerBytes(in image.Description, entry.BaseLayer, entry.LayerCount, out var viewStart, out var viewEnd))
        {
            return false;
        }

        Span<(ulong Start, ulong End)> left = stackalloc (ulong, ulong)[MetalCachedImage.MaxRuns + 1];
        var overlaps = image.StaleOverlaps(viewStart, viewEnd);
        int count;
        if (overlaps)
        {
            if (!layerOverwritten)
            {
                return false;
            }

            count = MetalCachedImage.SubtractRun(image.StaleRuns, viewStart, viewEnd, left);
            if (count > image.RunCapacity)
            {
                return false;
            }
        }
        else
        {
            count = image.StaleRuns.Length;
            image.StaleRuns.CopyTo(left);
        }

        // What stays stale is refreshed later by TryRefreshDirtyRun alone (a GPU-written image is never uploaded
        // whole): each run must be one that refresh makes exactly, and one it can read in place. Anything else uploads
        // now, as before, rather than leave the stale keep in RefreshFromGuestCore runs it did not have.
        if (!StaleRunsCanWait(image, left[..count]))
        {
            return false;
        }

        if (overlaps)
        {
            ulong dropped = 0;
            foreach (var run in image.StaleRuns)
            {
                if (run.Start < viewEnd && run.End > viewStart)
                {
                    dropped += Math.Min(viewEnd, run.End) - Math.Max(viewStart, run.Start);
                }
            }

            Interlocked.Increment(ref _layerRefreshSkippedLayers);
            Interlocked.Add(ref _layerRefreshSkippedBytes, (long)dropped);
        }

        // The GPU write that follows clears the stale runs; the caller marks what is left again after it.
        if (count > 0)
        {
            stale = (image.DirtyCause, left[..count].ToArray(), image.NoiseRuns.ToArray());
        }

        return true;
    }

    // Whether each of these runs is one TryRefreshDirtyRun makes exactly and can read in place.
    private bool StaleRunsCanWait(MetalCachedImage image, ReadOnlySpan<(ulong Start, ulong End)> runs)
    {
        foreach (var (start, end) in runs)
        {
            if (!SubRangeTransfersEnabled ||
                !TryCoveringRun(in image.Description, start, end, out var runStart, out var runEnd) ||
                runStart != start || runEnd != end ||
                !_guestMemory.TryResolveInPlace(image.Description.Data.Address + start, end - start, out _))
            {
                return false;
            }
        }

        return true;
    }

    private long _layerStaleKept;

    /// <summary>Target acquires that left an array's other layers stale without waiting for the pass.</summary>
    internal long TakeLayerStaleKept() => Interlocked.Exchange(ref _layerStaleKept, 0);

    // A GPU-written array target none of whose stale runs is over the view's layers has nothing for its pass to
    // decide: the pass can neither overwrite nor read those bytes, so they stay stale under the write exactly as
    // CompleteDeferredLocked would leave them, and nothing waits. Waiting here made every draw into a Demon's Souls
    // shadow cascade end the pass before it (a pass is not continued while an attachment waits for its upload) for
    // as long as a later cascade was still stale. Caller holds the lock and marks the image written with
    // MarkGpuModifiedKeepingStale.
    private bool TryKeepOtherLayersStaleLocked(MetalCachedImage image, uint baseLayer, uint layerCount)
    {
        if (!CanDeferLayerRefresh(image) ||
            !_transfer.TryLayerBytes(in image.Description, baseLayer, layerCount, out var viewStart, out var viewEnd) ||
            image.StaleOverlaps(viewStart, viewEnd) || !StaleRunsCanWait(image, image.StaleRuns))
        {
            return false;
        }

        Interlocked.Increment(ref _layerStaleKept);
        return true;
    }

    // A released image's upload no longer has a texture to land in. Caller holds the lock.
    private void ForgetDeferredRefreshesLocked(MetalCachedImage image)
    {
        for (var index = _deferredRefreshes.Count - 1; index >= 0; index--)
        {
            if (_deferredRefreshes[index].Image == image)
            {
                _ = TakeDeferredLocked(index);
            }
        }
    }
}
