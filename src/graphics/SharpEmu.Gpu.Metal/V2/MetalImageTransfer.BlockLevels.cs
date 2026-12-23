// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The levels and layers of a block-compressed image that an image of integer words holds the blocks of: one level (an
/// encoder's target), or the whole chain, of a run of layers. The word image's level 0 and layer 0 are
/// <see cref="Level"/> and <see cref="Layer"/>.
/// </summary>
/// <param name="Start">Where the levels start in the compressed image's guest bytes.</param>
/// <param name="End">Where their texels end there.</param>
/// <param name="TexelEnd">Where the texels end in the word image's guest bytes, which start at its first texel.</param>
/// <param name="Alone">No other level of the compressed image has bytes in [Start, End).</param>
internal readonly record struct MetalBlockLevels(
    uint Level, uint Levels, uint Layer, uint Layers, ulong Start, ulong End, ulong TexelEnd, bool Alone)
{
    public bool SharesTexelsWith(in MetalBlockLevels other) =>
        Level < other.Level + other.Levels && other.Level < Level + Levels &&
        Layer < other.Layer + other.Layers && other.Layer < Layer + Layers;
}

/// <summary>One copy of <see cref="MetalImageTransfer.TryEncodeBlockLevels"/>: the word texture, its contents' version, its levels.</summary>
internal readonly record struct MetalBlockLevelCopy(nint Source, long SourceVersion, MetalBlockLevels Levels);

// A GPU texture encoder writes a compressed texture a level and a layer at a time, each through an image of integer words
// over that level's blocks. The same pair as IsBlockWordAlias, for part of the compressed image: the blocks cross in a
// linear staging buffer, each side copied at its own texel extent, and no tiler is involved.
internal sealed partial class MetalImageTransfer
{
    public bool TryMatchBlockLevels(in ImageDescription words, in ImageDescription blocks, out MetalBlockLevels match)
    {
        match = default;
        if (!BlockAliasOnDevice || !blocks.IsBlock || words.IsBlock || !words.ViewsBlocksOf(in blocks) ||
            blocks.Samples != 1 || blocks.IsVolume || words.IsVolume || blocks.HasMetadata || words.HasMetadata ||
            blocks.HasStencil || words.HasStencil || blocks.FirstLevel != 0 || words.FirstLevel != 0 ||
            blocks.Resources.Layers == 0 || words.Resources.Layers == 0 ||
            blocks.Data.Size % blocks.Resources.Layers != 0 || words.Data.Size % words.Resources.Layers != 0 ||
            words.Data.Address < blocks.Data.Address)
        {
            return false;
        }

        var bytes = blocks.BytesPerBlock;
        var block = PlanFor(blocks);
        var word = PlanFor(words);
        return BlockBytes(block.Format) == bytes && WordBytes(word.Format) == bytes &&
            !block.Swap && !word.Swap && !block.DepthStencil && !word.DepthStencil &&
            (words.Resources.Levels == 1
                ? TryMatchOneLevel(in words, in blocks, out match)
                : TryMatchChain(in words, in blocks, out match));
    }

    private static bool TryMatchOneLevel(in ImageDescription words, in ImageDescription blocks, out MetalBlockLevels match)
    {
        match = default;
        var level = words.FindMatchingMipLevel(in blocks);
        var layer = level < 0 ? -1 : words.FindMatchingArraySlice(in blocks, level);
        if (layer < 0 || (uint)level >= HostLevels(in blocks))
        {
            return false;
        }

        // Levels in one tile block (the mip tail) share its bytes, and none of its texels.
        var layout = blocks.MipLayout[level];
        var start = words.Data.Address - blocks.Data.Address;
        var alone = start == ((ulong)layer * (blocks.Data.Size / blocks.Resources.Layers)) + layout.Offset;
        for (var other = 0; other < (int)blocks.Resources.Levels; other++)
        {
            var beside = blocks.MipLayout[other];
            alone &= other == level || beside.Offset != layout.Offset;
        }

        var texelEnd = words.Data.Size;
        if (!alone && !TryTexelEnd(in words, out texelEnd))
        {
            return false;
        }

        match = new MetalBlockLevels(
            (uint)level, 1, (uint)layer, words.Resources.Layers, start, start + texelEnd, texelEnd, alone);
        return true;
    }

    // The whole chain, for some of the layers: every level has the same blocks at the same place on both sides.
    private static bool TryMatchChain(in ImageDescription words, in ImageDescription blocks, out MetalBlockLevels match)
    {
        match = default;
        var levels = blocks.Resources.Levels;
        var stride = blocks.Data.Size / blocks.Resources.Layers;
        var start = words.Data.Address - blocks.Data.Address;
        if (words.Resources.Levels != levels || levels > HostLevels(in words) || levels > HostLevels(in blocks) ||
            !words.SameTiling(in blocks) || words.Type != blocks.Type || words.Extent.Depth != blocks.Extent.Depth ||
            words.Data.Size / words.Resources.Layers != stride || stride == 0 || start % stride != 0 ||
            words.Data.End > blocks.Data.End)
        {
            return false;
        }

        for (var level = 0; level < (int)levels; level++)
        {
            var word = words.MipLayout[level];
            var block = blocks.MipLayout[level];
            if (LevelBlocks(blocks.Extent.Width, level) != Math.Max(words.Extent.Width >> level, 1) ||
                LevelBlocks(blocks.Extent.Height, level) != Math.Max(words.Extent.Height >> level, 1) ||
                word.Offset != block.Offset || word.TailOffset != block.TailOffset ||
                word.Pitch != block.Pitch >> 2 || word.Height != block.Height >> 2 ||
                word.Size / words.Resources.Layers != block.Size / blocks.Resources.Layers)
            {
                return false;
            }
        }

        match = new MetalBlockLevels(
            0, levels, (uint)(start / stride), words.Resources.Layers, start, start + words.Data.Size, words.Data.Size, true);
        return true;
    }

    private static uint LevelBlocks(uint texels, int level) => (Math.Max(texels >> level, 1) + 3) / 4;

    /// <summary>
    /// Where the texels of an image end in its guest bytes. All of them, but for one level inside one tile block: a mip
    /// tail holds several levels in a block, and an image of one of them claims a whole block from its first texel on, so
    /// its bytes run over the next levels' and past the block. Retiling leaves those alone.
    /// </summary>
    public ulong TexelEnd(in ImageDescription description) =>
        description.IsTiled && description.Resources.Levels == 1 && description.Resources.Layers == 1 &&
        description.Samples == 1 && !description.IsVolume && !description.IsDepth && !description.HasStencil &&
        description.FirstLevel == 0 && TryTexelEnd(in description, out var end)
            ? end
            : description.Data.Size;

    // The swizzle XORs bits of x and y into the offset, so no element lies past the bits of the single-bit coordinates
    // together.
    private static bool TryTexelEnd(in ImageDescription description, out ulong end)
    {
        end = 0;
        if (description.TileMode is GuestTileMode.RenderTarget or GuestTileMode.Depth || description.PipeBankXor != 0 ||
            !TileGeometry.TryGetTiledTextureLayout(
                new TiledSurfaceDescription(
                    description.GuestFormat, description.TileMode, TileSurfaceDimension.Flat2D,
                    description.Extent.Width, description.Extent.Height, 1, 1),
                out var surface))
        {
            return false;
        }

        // Another element size, or more than one block: not a level inside a block.
        var block = surface.Texture.Block;
        if (block.BytesPerElement != description.BytesPerBlock || surface.BlockSliceSize != description.Data.Size ||
            surface.Mips[0].Width > block.BlockWidth || surface.Mips[0].Height > block.BlockHeight)
        {
            return false;
        }

        uint bits = 0;
        for (uint x = 1; x < surface.Mips[0].Width; x <<= 1)
        {
            if (!TileGeometry.TryGetBlockOffset(block, x, 0, 0, out var offset)) return false;
            bits |= offset;
        }

        for (uint y = 1; y < surface.Mips[0].Height; y <<= 1)
        {
            if (!TileGeometry.TryGetBlockOffset(block, 0, y, 0, out var offset)) return false;
            bits |= offset;
        }

        end = Math.Min((ulong)bits + description.BytesPerBlock, description.Data.Size);
        return true;
    }

    public bool TryEncodeBlockLevels(
        IMetalSubmissionContext context, ReadOnlySpan<MetalBlockLevelCopy> copies, in ImageDescription blocks,
        nint target, uint targetFirstLevel)
    {
        if (_disposed || context.CommandBuffer == 0 || target == 0)
        {
            return false;
        }

        // All of the staging first: a refusal leaves nothing encoded.
        var staging = new MetalBufferSpan[copies.Length];
        for (var index = 0; index < copies.Length; index++)
        {
            var levels = copies[index].Levels;
            ulong size = 0;
            for (var level = Math.Max(levels.Level, targetFirstLevel); level < levels.Level + levels.Levels; level++)
            {
                size += LevelSliceBytes(in blocks, level) * levels.Layers;
            }

            if (copies[index].Source == 0 || copies[index].Source == target)
            {
                return false;
            }

            staging[index] = _tiler.Acquire(context, size);
            if (!staging[index].IsValid)
            {
                return false;
            }
        }

        var blit = _tiler.BeginBlit(context);
        for (var index = 0; index < copies.Length; index++)
        {
            var levels = copies[index].Levels;
            var offset = staging[index].Offset;
            for (var level = Math.Max(levels.Level, targetFirstLevel); level < levels.Level + levels.Levels; level++)
            {
                var width = LevelBlocks(blocks.Extent.Width, (int)level);
                var height = LevelBlocks(blocks.Extent.Height, (int)level);
                var rowBytes = (ulong)width * blocks.BytesPerBlock;
                var sliceBytes = LevelSliceBytes(in blocks, level);
                var sourceSize = new MtlSize { Width = width, Height = height, Depth = 1 };
                var targetSize = new MtlSize
                {
                    Width = Math.Max(blocks.Extent.Width >> (int)level, 1),
                    Height = Math.Max(blocks.Extent.Height >> (int)level, 1),
                    Depth = 1,
                };
                for (uint layer = 0; layer < levels.Layers; layer++)
                {
                    MetalNative.SendCopyTextureToBufferOptions(blit, SelCopyTextureToBuffer,
                        copies[index].Source, layer, level - levels.Level, default, sourceSize,
                        staging[index].Buffer, (nuint)offset, (nuint)rowBytes, (nuint)sliceBytes, (nuint)MtlBlitOption.None);
                    MetalNative.SendCopyBufferToTextureOptions(blit, SelCopyBufferToTexture,
                        staging[index].Buffer, (nuint)offset, (nuint)rowBytes, (nuint)sliceBytes,
                        targetSize, target, levels.Layer + layer, level - targetFirstLevel, default, (nuint)MtlBlitOption.None);
                    offset += sliceBytes;
                }
            }
        }

        MetalTiler.EndEncoding(context, blit);
        return true;
    }

    internal static ulong LevelSliceBytes(in ImageDescription blocks, uint level) =>
        (ulong)LevelBlocks(blocks.Extent.Width, (int)level) * LevelBlocks(blocks.Extent.Height, (int)level) * blocks.BytesPerBlock;
}
