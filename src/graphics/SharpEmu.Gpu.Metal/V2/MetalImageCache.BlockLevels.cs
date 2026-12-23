// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A GPU texture encoder writes a block-compressed texture a level and a layer at a time, each through an image of integer
/// words over that level's blocks (Ghost of Tsushima's reflection probes). Upstream binds the level itself through a view of
/// the other format; Metal has no view with another block size, so each is an image of its own here. A read of the
/// compressed texture takes the blocks of every such image by a device copy into the level they are, instead of a retile of
/// each into guest memory and a detile of the whole chain out of it.
///
/// Guest memory is not written: the word image stays GPU-modified, so the lazy writeback rules publish its bytes when
/// anything asks for them. The bytes an image was written over at since are not its to give (its stale runs), and the
/// compressed texture reloads from guest memory what no such image gives, before the copies: the levels of a mip tail
/// share one tile block, so a reload of one level's bytes reads the others' too. The word images of a tail's levels
/// overlap in padding alone, so one of them being written leaves the others theirs (SharesOnlyPaddingWith).
/// </summary>
internal sealed partial class MetalImageCache
{
    // A chain holding level copies skips a repeated sync beside this many images: an encoder leaves one for each level and
    // layer, and only the skip keeps a bind of the chain from looking at all of them.
    private const int MaxSyncedLevelImages = 512;

    private readonly List<(MetalCachedImage Source, MetalBlockLevels Levels)> _levelSources = [];
    private readonly List<(ulong Start, ulong End)> _levelRuns = [];
    private readonly List<MetalBlockLevelCopy> _levelCopies = [];

    // The other image is GPU-modified and this one is about to be read. True when its bytes need nothing more of the sync:
    // its blocks are queued for a copy, or guest memory has newer ones. Caller holds the lock.
    private bool TryQueueBlockLevels(MetalCachedImage image, MetalCachedImage other)
    {
        if (!image.Description.IsBlock || other.Description.IsBlock || !DeviceAliasPublishEnabled || image.IsGpuModified ||
            image.Texture == 0 || other.Texture == 0 || image.IsWindowLinearView || other.IsWindowLinearView ||
            other.FirstLevel != 0 || !other.TryGetLevelsOf(image, _transfer, out var levels))
        {
            return false;
        }

        if (other.IsStaleOver(0, levels.TexelEnd))
        {
            return true;
        }

        if (other.StaleOverlaps(0, levels.TexelEnd))
        {
            return false;
        }

        _levelSources.Add((other, levels));
        return true;
    }

    // Caller holds the lock, after the sync's loop.
    private void TakeQueuedBlockLevels(MetalCachedImage image)
    {
        if (_levelSources.Count == 0)
        {
            return;
        }

        EnsureSparseBacked(image);
        CutQueuedLevels(image);
        RefreshFromGuest(image, reads: true);

        _levelCopies.Clear();
        ulong bytes = 0;
        foreach (var (source, levels) in _levelSources)
        {
            if (levels.Level + levels.Levels > image.FirstLevel && !image.HoldsLevelsOf(source.ContentVersion))
            {
                _levelCopies.Add(new MetalBlockLevelCopy(source.Texture, source.ContentVersion, levels));
                bytes += levels.End - levels.Start;
                NoteAliasPublication("on-device-level", image, source, true, 0, levels.TexelEnd);
            }
        }

        if (_levelCopies.Count == 0)
        {
            return;
        }

        IMetalSubmissionContext? context = null;
        foreach (var copy in _levelCopies)
        {
            context = _owner.BeginTransfer(MetalTransferCause.Writeback, copy.Source, image.Texture);
        }

        image.DeviceCopiedSinceRefresh = true;
        var copies = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_levelCopies);
        if (!_transfer.TryEncodeBlockLevels(context!, copies, in image.Description, image.Texture, image.FirstLevel))
        {
            // No staging for them: through guest memory, as any other alias.
            RefuseAliasTransition("block-levels");
            foreach (var (source, levels) in _levelSources)
            {
                PublishAliasRange(source, source.Description.Data.Address, levels.TexelEnd);
                image.MarkCpuDirty(MetalImageDirtyCause.AliasWrite, levels.Start, levels.End);
            }

            RefreshFromGuest(image, reads: true);
            return;
        }

        image.NoteLevelsCopied(copies);
        if (context!.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("alias-block-levels", in image.Description));
        }

        TraceTransfer("alias-block-levels", image, 0, image.Description.Data.Size, $"levels={copies.Length}");
        var serial = _owner.CurrentSerial;
        foreach (var (source, _) in _levelSources)
        {
            source.NoteUse(serial);
        }

        _aliasPublishes += copies.Length;
        _deviceAliasPublishes += copies.Length;
        _aliasMovedBlitBytes += (long)bytes;
    }

    // Guest memory is not read where a queued image holds all there is: neighbouring levels first join into one run, since
    // the set of stale runs has room for few.
    private void CutQueuedLevels(MetalCachedImage image)
    {
        if (!image.IsCpuDirty)
        {
            return;
        }

        _levelRuns.Clear();
        foreach (var (_, levels) in _levelSources)
        {
            if (levels.Alone)
            {
                _levelRuns.Add((levels.Start, levels.End));
            }
        }

        _levelRuns.Sort(static (left, right) => left.Start.CompareTo(right.Start));
        for (var index = 0; index < _levelRuns.Count;)
        {
            var (start, end) = _levelRuns[index++];
            while (index < _levelRuns.Count && _levelRuns[index].Start <= end)
            {
                end = Math.Max(end, _levelRuns[index++].End);
            }

            if (image.CanCutStale(start, end))
            {
                image.CutStale(start, end);
            }
        }
    }
}
