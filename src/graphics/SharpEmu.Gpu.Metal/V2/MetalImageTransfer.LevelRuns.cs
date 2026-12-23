// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>The guest bytes [Start, End) of an image that one level of one layer (layer 0 for every slice of a volume) lies in.</summary>
internal readonly record struct MetalLevelRun(uint Level, uint Layer, ulong Start, ulong End);

internal sealed partial class MetalImageTransfer
{
    private static readonly nint SelFillLevels = MetalNative.Selector("fillBuffer:range:value:");

    public bool TryGetTiledLevelRuns(in ImageDescription description, List<MetalLevelRun> runs)
    {
        runs.Clear();
        if (!description.IsTiled || description.IsDepth || description.HasStencil || description.Samples != 1)
        {
            return false;
        }

        foreach (var tile in PlanFor(description).Tiles)
        {
            runs.Add(new MetalLevelRun(
                tile.Level, description.IsVolume ? 0 : tile.Slice, tile.TiledOffset,
                Math.Min(tile.TiledOffset + tile.TiledSize, description.Data.Size)));
        }

        return runs.Count != 0;
    }

    // Zero guest bytes through the ordinary upload: the texture's format and block size are the upload's business.
    public bool TryEncodeZeroLevels(
        IMetalSubmissionContext context, in ImageDescription description, SubresourceRange range, nint texture,
        ulong guestBase, ulong pieceSize, uint textureFirstLevel)
    {
        if (_disposed || context.CommandBuffer == 0 || texture == 0)
        {
            return false;
        }

        var zeros = AcquireTrackedScratch(context, pieceSize);
        if (!zeros.IsValid)
        {
            return false;
        }

        var blit = _tiler.BeginBlit(context);
        MetalNative.SendFillBuffer(
            blit, SelFillLevels, zeros.Buffer, new NsRange { Location = (nuint)zeros.Offset, Length = (nuint)pieceSize }, 0);
        MetalTiler.EndEncoding(context, blit);
        return EncodeGuestToTexture(
            context, in description, range, zeros, default, texture, guestBase, pieceSize, textureFirstLevel);
    }
}
