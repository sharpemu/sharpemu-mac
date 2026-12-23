// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// The levels of a compressed texture that hold a device copy of another image's texels (MetalImageCache.BlockLevels.cs), by
// the content version of that image, which names one state of one texture. Anything that changes the texture forgets them
// all (NoteContentChanged) but an upload of a run, which forgets those it reaches.
internal sealed partial class MetalCachedImage
{
    private Dictionary<long, MetalBlockLevels>? _heldLevels;
    private MetalCachedImage? _levelsOwner;
    private MetalBlockLevels? _levelsOfOwner;
    private ulong _texelEnd;

    public bool HoldsAnyLevels => _heldLevels is { Count: > 0 };

    /// <summary>Whether this texture holds the texels the image of this content version had to give.</summary>
    public bool HoldsLevelsOf(long sourceVersion) => _heldLevels is { } held && held.ContainsKey(sourceVersion);

    /// <summary>Device copies of these images' texels are in this texture now, in place of what it held of the same texels.</summary>
    public void NoteLevelsCopied(ReadOnlySpan<MetalBlockLevelCopy> copies)
    {
        SingleCopyRecord?.Owner.OnContentChanging(this);
        BumpContentVersion();
        var held = _heldLevels ??= [];
        foreach (var copy in copies)
        {
            var copied = copy.Levels;
            foreach (var (version, levels) in held)
            {
                if (levels.SharesTexelsWith(in copied))
                {
                    held.Remove(version);
                }
            }

            held[copy.SourceVersion] = copied;
        }
    }

    // An upload replaced [start, end) of the texture.
    private void NoteRunChanged(ulong start, ulong end)
    {
        SingleCopyRecord?.Owner.OnContentChanging(this);
        BumpContentVersion();
        if (_heldLevels is not { Count: > 0 } held)
        {
            return;
        }

        foreach (var (version, levels) in held)
        {
            if (levels.Start < end && levels.End > start)
            {
                held.Remove(version);
            }
        }
    }

    /// <summary>
    /// What <see cref="IMetalImageTransfer.TryMatchBlockLevels"/> said of this image and the compressed image it was last
    /// asked about: both descriptions keep their shape for as long as the images live.
    /// </summary>
    public bool TryGetLevelsOf(MetalCachedImage blocks, IMetalImageTransfer transfer, out MetalBlockLevels levels)
    {
        if (_levelsOwner != blocks)
        {
            _levelsOfOwner = transfer.TryMatchBlockLevels(in Description, in blocks.Description, out var match) ? match : null;
            _levelsOwner = blocks;
        }

        levels = _levelsOfOwner.GetValueOrDefault();
        return _levelsOfOwner.HasValue;
    }

    /// <summary>
    /// Whether no texel of either image lies in bytes of the other's: one level of a mip tail beside another, whose images
    /// each claim a whole tile block from their first texel on (<see cref="IMetalImageTransfer.TexelEnd"/>).
    /// </summary>
    public bool SharesOnlyPaddingWith(MetalCachedImage other, IMetalImageTransfer transfer)
    {
        var start = Description.Data.Address;
        var otherStart = other.Description.Data.Address;
        return start + TexelEnd(transfer) <= otherStart || otherStart + other.TexelEnd(transfer) <= start;
    }

    private ulong TexelEnd(IMetalImageTransfer transfer) =>
        _texelEnd != 0 ? _texelEnd : _texelEnd = transfer.TexelEnd(in Description);
}
