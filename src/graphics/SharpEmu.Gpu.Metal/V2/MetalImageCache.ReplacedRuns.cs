// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// What a GPU-written image owes guest memory when only part of it changes hands.
//
// A writer that stores every byte of its range (a guest fill, a copy's destination, a fast clear of a whole surface, a pass
// proven to overwrite its whole target, up to the block row that holds padding) leaves nothing of the range worth publishing. The image stays the owner of the rest and goes stale over the
// range; all it has to publish first is what its narrow reload of those bytes (TryRefreshDirtyRun, whole block rows)
// will read around them. Unreal places its transient buffers and targets in one heap: a 24 KiB fill inside a 5 MiB
// target that nothing reads again wrote all of the target back.
//
// Bytes the image is stale over, or has published since it was last written, are guest memory's already. A writeback
// used to reload the stale ones first, so that the block rows it wrote were whole, and then stored them where they came
// from. Here it writes the runs between them.
//
// SHARPEMU_METAL_V2_REPLACED_RUNS=0 writes whole images, and reloads before a writeback, as before.
internal sealed partial class MetalImageCache
{
    private bool? _replacedRunsOverride;

    /// <summary>The live switch, or what a test set for this cache. Decided per writer: a change needs no reset.</summary>
    internal bool ReplacedRunsEnabled
    {
        get => _replacedRunsOverride ?? LiveSwitches.ReplacedRuns.Value != 0;
        set => _replacedRunsOverride = value;
    }

    private long _replacedRuns, _replacedRunBytes, _replacedPlanes;
    private long _aroundStale, _aroundStaleBytes;

    /// <summary>Test hook: runs a writer replaced without their being published, and stencil planes likewise.</summary>
    internal (long Runs, long Planes) ReplacedRuns => (Interlocked.Read(ref _replacedRuns), Interlocked.Read(ref _replacedPlanes));

    /// <summary>Test hook: writebacks that wrote around what guest memory already held.</summary>
    internal long WritebacksAroundStale => Interlocked.Read(ref _aroundStale);

    private string TakeReplacedRunText() =>
        $"replaced_runs=[runs:{Interlocked.Exchange(ref _replacedRuns, 0)}," +
        $"mib:{Interlocked.Exchange(ref _replacedRunBytes, 0) / 1048576.0:F1},planes:{Interlocked.Exchange(ref _replacedPlanes, 0)}," +
        $"around_stale:{Interlocked.Exchange(ref _aroundStale, 0)},spared_mib:{Interlocked.Exchange(ref _aroundStaleBytes, 0) / 1048576.0:F1}," +
        $"hand_overs_not_narrow:{Interlocked.Exchange(ref _handOversNotNarrow, 0)}]";

    // [start, end) of this GPU-written image is about to be written, and every byte of [replacedStart, replacedEnd) in
    // it stored. True when the image can stay the owner of the rest, stale over the run: guest memory then holds every
    // other byte the run's reload will read. The caller marks the run stale. False changes nothing but bytes guest
    // memory may be given anyway; the caller then publishes as it would have. Caller holds the lock.
    private bool TryGiveUpReplacedRun(
        MetalCachedImage image, ulong start, ulong end, ulong replacedStart, ulong replacedEnd, MetalWritebackCause cause)
    {
        if (!ReplacedRunsEnabled || replacedEnd <= replacedStart ||
            !TryMakeRoomForWrittenRun(image, start, end, replacedStart, replacedEnd, cause))
        {
            return false;
        }

        _replacedRuns++;
        _replacedRunBytes += (long)(replacedEnd - replacedStart);
        return true;
    }

    // The same for the bytes the image shares with one whose every texel a pass or a kernel writes, or every byte a clear
    // of its metadata does.
    private bool TryGiveUpReplacedRun(
        MetalCachedImage image, MetalCachedImage writer, ulong start, ulong end, bool replacesPadding)
    {
        if (!ReplacedRunsEnabled)
        {
            return false;
        }

        var (replacedStart, replacedEnd) = replacesPadding
            ? (start, end)
            : image.OverlapWithin(writer.Description.Data.Address, _transfer.BytesWithoutPadding(in writer.Description));
        return TryGiveUpReplacedRun(image, start, end, replacedStart, replacedEnd, MetalWritebackCause.ImageOverlap);
    }

    // Publishes what a write of [start, end) needs published for the image to stay GPU-modified and stale over the run
    // alone (CanKeepGpuOwnership): the block rows its reload reads, less what is stale or published already, and less
    // what of the run the writer replaces. Caller holds the lock.
    private bool TryMakeRoomForWrittenRun(
        MetalCachedImage image, ulong start, ulong end, ulong replacedStart, ulong replacedEnd, MetalWritebackCause cause)
    {
        if (!SubRangeConsumers || !SubRangeTransfersEnabled || end <= start || !image.IsGpuModified || !IsRunShaped(image) ||
            (start == 0 && end >= image.Description.Data.Size))
        {
            return false;
        }

        var (staleStart, staleEnd) = (start, end);
        if (image.IsCpuDirty)
        {
            if (image.RunCapacity > 1
                    ? !image.CanAddStaleRun(start, end)
                    : start > image.DirtyEnd || end < image.DirtyStart)
            {
                return false;
            }

            (staleStart, staleEnd) = image.MergedStaleRun(start, end);
        }

        return TryNarrowReloadRun(image, staleStart, staleEnd, out var runStart, out var runEnd) &&
            TryPublishMissing(image, runStart, runEnd, replacedStart, replacedEnd, cause, out _) &&
            CanKeepGpuOwnership(image, start, end);
    }

    // Whether the other image can go stale over [start, end) as well and still reload just what it is stale over. A reload
    // carries whole block rows (a row of 64 KiB tiles, say): of a target that lost half of one such row to a fill and
    // then the rest of its rows to an alias, it would be all of the image, which a GPU-written image is refused - so it
    // kept showing its own older pixels under the alias's, and its next writeback stored them over the alias's. What the
    // reload carries besides is published here; false when it cannot be, and the caller writes the image back instead.
    // An image stale over every byte owns none and reloads whole (MetalImageCache.WholeStale.cs).
    private bool TryKeepHandOverReloadNarrow(
        MetalCachedImage other, ulong start, ulong end, out MetalAliasFallbackReason failure)
    {
        failure = MetalAliasFallbackReason.None;
        var (staleStart, staleEnd) = other.IsCpuDirty ? other.MergedStaleRun(start, end) : (start, end);
        if (!IsRunShaped(other) || (staleStart == 0 && staleEnd >= other.Description.Data.Size))
        {
            return true;
        }

        if (!TryNarrowReloadRun(other, staleStart, staleEnd, out var runStart, out var runEnd))
        {
            failure = MetalAliasFallbackReason.ReloadNotNarrow;
            return false;
        }

        return TryPublishMissing(other, runStart, runEnd, 0, 0, MetalWritebackCause.ImageOverlap, out failure);
    }

    private long _handOversNotNarrow;

    /// <summary>Test hook: runs not handed to an alias because their reload would not have been a narrow one.</summary>
    internal long HandOversNotNarrow => Interlocked.Read(ref _handOversNotNarrow);

    // Writes back the bytes of [start, end) guest memory does not hold for the image yet: those it is neither stale over
    // nor has published, outside [skipStart, skipEnd). Each run between them has to be one a transfer makes without
    // touching a stale byte, or guest memory's newer copy would be lost; false when one is not, or cannot be written.
    private bool TryPublishMissing(
        MetalCachedImage image, ulong start, ulong end, ulong skipStart, ulong skipEnd, MetalWritebackCause cause,
        out MetalAliasFallbackReason failure)
    {
        failure = MetalAliasFallbackReason.None;
        const int MaxPieces = (2 * MetalCachedImage.MaxRuns) + 2;
        Span<(ulong Start, ulong End)> pieces = stackalloc (ulong, ulong)[MaxPieces + 1];
        Span<(ulong Start, ulong End)> scratch = stackalloc (ulong, ulong)[MaxPieces + 1];
        pieces[0] = (start, end);
        var count = 1;
        if (skipEnd > skipStart)
        {
            count = Subtract(pieces, scratch, count, skipStart, skipEnd);
        }

        foreach (var run in image.StaleRuns)
        {
            count = Subtract(pieces, scratch, count, run.Start, run.End);
        }

        foreach (var run in image.PublishedRuns)
        {
            count = Subtract(pieces, scratch, count, run.Start, run.End);
        }

        // Every run settled before the first is written. Pieces on either side of a skipped or stale run inside one block
        // row cover the same row, which goes out once.
        ref readonly var description = ref image.Description;
        var settled = 0;
        for (var index = 0; index < count; index++)
        {
            var (pieceStart, pieceEnd) = pieces[index];
            if (!TryCoveringRun(in description, pieceStart, pieceEnd, out var coveredStart, out var coveredEnd) ||
                image.StaleOverlaps(coveredStart, coveredEnd))
            {
                failure = MetalAliasFallbackReason.CoveringRunRefused;
                return false;
            }

            if (settled > 0)
            {
                coveredStart = Math.Max(coveredStart, pieces[settled - 1].End);
            }

            if (coveredEnd > coveredStart)
            {
                pieces[settled++] = (coveredStart, coveredEnd);
            }
        }

        for (var index = 0; index < settled; index++)
        {
            if (!TryWriteBackRun(image, pieces[index].Start, pieces[index].End, cause, out failure))
            {
                return false;
            }
        }

        return true;

        static int Subtract(
            Span<(ulong Start, ulong End)> runs, Span<(ulong Start, ulong End)> into, int count, ulong from, ulong to)
        {
            var left = MetalCachedImage.SubtractRun(runs[..count], from, to, into);
            into[..left].CopyTo(runs);
            return left;
        }
    }

    // A writeback of [start, end) of an image that is stale over some of it: writes the runs between, instead of
    // reloading the stale bytes to write them where they came from. The image's stale runs stay as they are, as they do
    // after a reload made for a writeback (RefreshBeforeWriteback). Caller holds the lock.
    private bool TryWriteBackAroundStale(MetalCachedImage image, ulong start, ulong end, MetalWritebackCause cause)
    {
        if (!ReplacedRunsEnabled || !SubRangeTransfersEnabled || !image.IsCpuDirty || !IsRunShaped(image))
        {
            return false;
        }

        var before = _writebackBytes;
        if (!TryPublishMissing(image, start, end, 0, 0, cause, out _))
        {
            return false;
        }

        _aroundStale++;
        _aroundStaleBytes += (long)(end - start) - (_writebackBytes - before);
        return true;
    }

    // A write of every byte of a stencil plane leaves none of its stencil to publish.
    private bool ReplacesStencilPlane(MetalCachedImage depth, ulong address, ulong size)
    {
        ref readonly var stencil = ref depth.Description.Stencil;
        return ReplacedRunsEnabled && stencil.Size != 0 && address <= stencil.Address && stencil.Size <= size &&
            stencil.Address - address <= size - stencil.Size;
    }
}
