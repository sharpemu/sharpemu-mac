// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// The region of a texture-to-texture copy, clamped to the level both textures have.
internal sealed partial class MetalRenderHost
{
    private long _clampedImageCopies;
    private long _refusedImageCopies;

    /// <summary>Copies whose region was cut to fit the smaller texture, and copies with nothing to copy.</summary>
    internal (long Clamped, long Refused) ImageCopyClampCounters =>
        (Interlocked.Read(ref _clampedImageCopies), Interlocked.Read(ref _refusedImageCopies));

    /// <summary>
    /// How many slices of an image copy both textures hold, with the region size every slice
    /// copies (<see cref="ClampedCopySize"/>). Zero, logged and counted, when a level or the
    /// first slice is outside either texture: Metal would reject the blit.
    /// </summary>
    private uint ClampedCopyLayers(
        MetalCachedImage source,
        MetalCachedImage destination,
        in SubresourceRange sourceRange,
        in SubresourceRange destinationRange,
        in GpuExtent3D extent,
        out MtlSize size,
        out uint sourceLevel,
        out uint destinationLevel)
    {
        var sourceShape = source.Shape;
        var destinationShape = destination.Shape;
        var block = source.Description.IsBlock || destination.Description.IsBlock ? 4u : 1u;
        // A texture held from its BASE_LEVEL (FirstLevel) starts at that guest level: guest level L is texture
        // level L - FirstLevel, and a level below FirstLevel is not in the texture at all.
        var levelsHeld = sourceRange.BaseLevel >= source.FirstLevel && destinationRange.BaseLevel >= destination.FirstLevel;
        sourceLevel = levelsHeld ? sourceRange.BaseLevel - source.FirstLevel : uint.MaxValue;
        destinationLevel = levelsHeld ? destinationRange.BaseLevel - destination.FirstLevel : uint.MaxValue;
        size = levelsHeld
            ? ClampedCopySize(in sourceShape, sourceLevel, in destinationShape, destinationLevel, in extent, block)
            : default;
        // A volume's depth slices are the copy's depth, never its slices.
        var sourceSlices = sourceShape.Depth > 1 ? 1u : Math.Max(sourceShape.ArrayLength, 1);
        var destinationSlices = destinationShape.Depth > 1 ? 1u : Math.Max(destinationShape.ArrayLength, 1);
        var layers = Math.Min(sourceRange.LayerCount, destinationRange.LayerCount);
        layers = sourceRange.BaseLayer >= sourceSlices ? 0 : Math.Min(layers, sourceSlices - sourceRange.BaseLayer);
        layers = destinationRange.BaseLayer >= destinationSlices
            ? 0
            : Math.Min(layers, destinationSlices - destinationRange.BaseLayer);
        if (!levelsHeld || sourceLevel >= sourceShape.MipLevels || destinationLevel >= destinationShape.MipLevels ||
            size.Width == 0 || size.Height == 0 || size.Depth == 0 || layers == 0)
        {
            Interlocked.Increment(ref _refusedImageCopies);
            MetalV2Diagnostics.WarnOnce(
                "image-copy-outside",
                $"An image copy names nothing both textures hold and is skipped: " +
                $"source={sourceShape.Width}x{sourceShape.Height}x{sourceShape.Depth} levels={sourceShape.MipLevels} " +
                $"slices={sourceSlices} level={sourceRange.BaseLevel} first_level={source.FirstLevel} layer={sourceRange.BaseLayer} " +
                $"destination={destinationShape.Width}x{destinationShape.Height}x{destinationShape.Depth} " +
                $"levels={destinationShape.MipLevels} slices={destinationSlices} level={destinationRange.BaseLevel} " +
                $"first_level={destination.FirstLevel} " +
                $"layer={destinationRange.BaseLayer} extent={extent.Width}x{extent.Height}x{extent.Depth}.");
            return 0;
        }

        if (size.Width != Math.Max(extent.Width, 1) || size.Height != Math.Max(extent.Height, 1) ||
            size.Depth != Math.Max(extent.Depth, 1) || layers != Math.Min(sourceRange.LayerCount, destinationRange.LayerCount))
        {
            Interlocked.Increment(ref _clampedImageCopies);
        }

        return layers;
    }

    /// <summary>
    /// The size of a copy of <paramref name="extent"/> from level <paramref name="sourceLevel"/>
    /// of one texture into level <paramref name="destinationLevel"/> of another, clamped to the
    /// smaller of the two levels in every dimension. A guest copy names the extent of one side
    /// (a resolve the destination's, a depth copy the record's), and an image recreated at a
    /// smaller size (a 251x141x64 volume rebuilt as 136x77x64) gives the copy a region past the
    /// end of the other texture, which Metal rejects. A block-compressed side keeps whole
    /// blocks except where the region ends at the edge of both levels. Zero in a dimension
    /// when nothing of it overlaps.
    /// </summary>
    internal static MtlSize ClampedCopySize(
        in MetalTextureShape source, uint sourceLevel,
        in MetalTextureShape destination, uint destinationLevel,
        in GpuExtent3D extent, uint blockSize = 1)
    {
        static uint Level(uint size, uint level) => level >= 32 ? 1 : Math.Max(size >> (int)level, 1);

        static uint Clamp(uint requested, uint sourceSize, uint destinationSize, uint block)
        {
            var size = Math.Min(Math.Max(requested, 1), Math.Min(sourceSize, destinationSize));
            if (block > 1 && size % block != 0 && !(size == sourceSize && size == destinationSize))
            {
                // A partial block is only addressable at the edge of a texture; ending inside
                // the larger one, the copy stops at the last whole block.
                size -= size % block;
            }

            return size;
        }

        var block = Math.Max(blockSize, 1);
        return new MtlSize
        {
            Width = Clamp(extent.Width, Level(source.Width, sourceLevel), Level(destination.Width, destinationLevel), block),
            Height = Clamp(extent.Height, Level(source.Height, sourceLevel), Level(destination.Height, destinationLevel), block),
            Depth = Clamp(extent.Depth, Level(source.Depth, sourceLevel), Level(destination.Depth, destinationLevel), 1),
        };
    }
}
