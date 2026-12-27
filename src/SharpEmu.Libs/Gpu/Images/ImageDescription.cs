// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Images;

public enum DisplayCompression : byte
{
    Uncompressed,
    Dcc256_256_0,
    Dcc256_64_64,
    Unsupported,
}

public enum MetadataKind : byte
{
    None,
    Htile,
    Dcc,
    Cmask,
}

public struct MetadataDescription
{
    public GuestSpan Range;
    public MetadataKind Kind;
    public uint Control;
    public uint DccClearWord;
    public uint DccClearWord1;
    public DisplayCompression Compression;
    public bool StencilCompressed;
    public bool DccClearRegisterValid;
    public bool DccAlphaMsb;
    public bool NativeColorClear;
    public bool ColorAlphaOnLeastSignificantBits;
    public uint ColorMetadataBaseLayer;
    public bool PackedColorClearSupported;
    public GpuClearColor PackedColorClear;

    internal readonly bool SameAs(in MetadataDescription other) =>
        Range == other.Range && Kind == other.Kind && Control == other.Control && DccClearWord == other.DccClearWord &&
        DccClearWord1 == other.DccClearWord1 && Compression == other.Compression && StencilCompressed == other.StencilCompressed &&
        DccClearRegisterValid == other.DccClearRegisterValid && DccAlphaMsb == other.DccAlphaMsb &&
        NativeColorClear == other.NativeColorClear && ColorAlphaOnLeastSignificantBits == other.ColorAlphaOnLeastSignificantBits &&
        ColorMetadataBaseLayer == other.ColorMetadataBaseLayer && PackedColorClearSupported == other.PackedColorClearSupported &&
        PackedColorClear.Uint32_0 == other.PackedColorClear.Uint32_0 && PackedColorClear.Uint32_1 == other.PackedColorClear.Uint32_1 &&
        PackedColorClear.Uint32_2 == other.PackedColorClear.Uint32_2 && PackedColorClear.Uint32_3 == other.PackedColorClear.Uint32_3;
}

public readonly record struct SubresourceCount(uint Levels, uint Layers) : IComparable<SubresourceCount>
{
    public static SubresourceCount Single => new(1, 1);

    // Levels order first, then layers.
    public int CompareTo(SubresourceCount other) => Levels != other.Levels ? Levels.CompareTo(other.Levels) : Layers.CompareTo(other.Layers);

    public static bool operator <(SubresourceCount left, SubresourceCount right) => left.CompareTo(right) < 0;

    public static bool operator >(SubresourceCount left, SubresourceCount right) => left.CompareTo(right) > 0;

    public static SubresourceCount Max(SubresourceCount left, SubresourceCount right) => left < right ? right : left;
}

public readonly record struct SubresourceRange(uint BaseLevel, uint LevelCount, uint BaseLayer, uint LayerCount)
{
    public static SubresourceRange First => new(0, 1, 0, 1);
}

public struct MipLevelLayout
{
    public ulong Offset;
    public ulong Size;
    public uint Pitch;
    public uint Height;

    // A mip-tail level's byte offset inside its tail block, where the block's swizzle puts its first texel; Offset
    // is the block's. A one-level image at the block plus this offset addresses the same texels (the swizzle is
    // XOR-linear and the tail slots are aligned to their level), which is how a title writes the tail levels one by one.
    public ulong TailOffset;
}

// The levels of an image's mip chain. Descriptions are copied by value - several times a draw,
// in every request, target and attachment state - so the levels are held out of line rather than
// as sixteen inline entries (384 of an ImageRequest's 616 bytes), in an array nothing changes once
// a description holds it: a write replaces the array instead of changing it, so the copies that
// share it never see each other's writes. A level past those written reads as all zeros.
public struct MipLevelLayouts
{
    private MipLevelLayout[]? _levels;

    // The same table: one shared array (copies of a description share it until a write), or equal levels. Conservative
    // enough for RenderRecorder's attachment-request identity, which may only answer true when nothing differs.
    internal readonly bool SameAs(in MipLevelLayouts other)
    {
        if (ReferenceEquals(_levels, other._levels)) return true;
        ReadOnlySpan<MipLevelLayout> left = _levels, right = other._levels;
        var count = Math.Max(left.Length, right.Length);
        for (var i = 0; i < count; i++)
        {
            var a = i < left.Length ? left[i] : default;
            var b = i < right.Length ? right[i] : default;
            if (a.Offset != b.Offset || a.Size != b.Size || a.Pitch != b.Pitch || a.Height != b.Height || a.TailOffset != b.TailOffset)
                return false;
        }

        return true;
    }

    // Build a chain with one owned array instead of copying an increasingly long array for
    // every level. Existing value copies and the caller's input remain independent. As with
    // individual indexer writes, levels after the supplied prefix retain their old values.
    public void SetPrefix(ReadOnlySpan<MipLevelLayout> values)
    {
        if (values.Length > ImageDescription.MaxLevels)
        {
            throw new ArgumentOutOfRangeException(nameof(values));
        }

        if (values.IsEmpty)
        {
            return;
        }

        var levels = new MipLevelLayout[Math.Max(values.Length, _levels?.Length ?? 0)];
        _levels?.CopyTo(levels, 0);
        values.CopyTo(levels);
        _levels = levels;
    }

    public MipLevelLayout this[int index]
    {
        readonly get => _levels is { } levels && (uint)index < (uint)levels.Length ? levels[index] : default;
        set
        {
            if ((uint)index >= ImageDescription.MaxLevels)
            {
                throw new IndexOutOfRangeException($"A mip level is past the chain: level={index}.");
            }

            var levels = new MipLevelLayout[Math.Max(index + 1, _levels?.Length ?? 0)];
            _levels?.CopyTo(levels, 0);
            levels[index] = value;
            _levels = levels;
        }
    }
}

// Guest geometry, formats and memory placement of one image; copied by value.
public struct ImageDescription
{
    public const int MaxLevels = 16;

    // The levels a full mip chain of this extent has, down to 1x1x1. A guest descriptor may
    // name more (its last levels all 1x1); a host texture cannot have them.
    public static uint FullChainLevels(uint width, uint height, uint depth) =>
        32u - (uint)System.Numerics.BitOperations.LeadingZeroCount(Math.Max(Math.Max(width, height), Math.Max(depth, 1u)));

    public GuestSpan Data;
    public GuestSpan Stencil;
    public MetadataDescription Metadata;
    public uint HtileClearMask;
    public GpuFormat PixelFormat;
    public GuestPixelFormat GuestFormat;
    public GuestImageType Type;
    public GpuExtent3D Extent;
    public SubresourceCount Resources;
    public uint Pitch;
    public uint BytesPerBlock;
    public uint Samples;
    public GuestTileMode TileMode;
    public uint PipeBankXor;
    public bool Bgra16;
    public MipLevelLayouts MipLayout;

    // The first guest level the host image holds. A streamed texture maps only its resident
    // mips and its descriptor starts at the first of them; its image starts there too, while
    // Extent and MipLayout keep describing the whole guest chain the data is laid out in.
    // Resources.Levels counts the host levels, from this one.
    public uint FirstLevel;

    // The host extent of the image's first level.
    public readonly GpuExtent3D HostExtent => FirstLevel == 0
        ? Extent
        : new GpuExtent3D(Math.Max(Extent.Width >> (int)FirstLevel, 1u), Math.Max(Extent.Height >> (int)FirstLevel, 1u), Extent.Depth);

    // The bytes of the guest range the image's levels occupy: the whole range, or for an image of
    // resident levels only the span of those levels (the levels before FirstLevel are not part of
    // the image and take no memory in the working-set accounting).
    public readonly ulong HeldGuestSize => ResidentLevelFootprint.Size;

    // The guest range the image's levels occupy. A streamed texture's missing levels lie in memory that
    // other resources may own, so only this range holds the image's data. Array mip sizes include all
    // layers, but their bytes can be separated by the full guest slice stride, so an array holds its
    // whole range (its HeldGuestSize still counts the resident levels only).
    public readonly GuestSpan HeldGuestRange => Resources.Layers > 1 ? Data : ResidentLevelFootprint;

    private readonly GuestSpan ResidentLevelFootprint
    {
        get
        {
            if (FirstLevel == 0)
            {
                return Data;
            }

            var begin = ulong.MaxValue;
            ulong end = 0;
            for (var level = FirstLevel; level < FirstLevel + Resources.Levels && level < MaxLevels; level++)
            {
                var layout = MipLayout[(int)level];
                begin = Math.Min(begin, layout.Offset);
                end = Math.Max(end, layout.Offset + layout.Size);
            }

            return end > begin && end <= Data.Size ? new GuestSpan(Data.Address + begin, end - begin) : Data;
        }
    }

    public static ImageDescription Create() => new()
    {
        HtileClearMask = uint.MaxValue,
        Type = GuestImageType.Color2D,
        Extent = new GpuExtent3D(1, 1, 1),
        Resources = SubresourceCount.Single,
        Samples = 1,
    };

    // A range is empty only when both fields are zero; a valid range has a nonzero address and size.
    public static bool IsEmptyRange(GuestSpan range) => range.Address == 0 && range.Size == 0;

    public static bool IsValidRange(GuestSpan range) => range.Address != 0 && range.Size != 0 && range.IsValid;

    public readonly bool HasStencil => !IsEmptyRange(Stencil);

    public readonly bool HasMetadata => Metadata.Kind != MetadataKind.None;

    public readonly bool IsDepth => DepthFormatRule.AspectTransferFormat(PixelFormat) != GpuFormat.Undefined;

    public readonly bool IsBlock => GuestPixelFormats.BlockCompressedBytes(GuestFormat) != 0;

    public readonly bool IsTiled => TileMode != GuestTileMode.Linear;

    public readonly bool IsVolume => Type == GuestImageType.Color3D;

    public readonly bool IsLayered => !IsVolume && Resources.Layers > 1;

    public readonly uint TransferLayers => IsVolume ? Extent.Depth : Resources.Layers;

    public readonly GpuExtent2D BlockExtent
    {
        get
        {
            var shift = IsBlock ? 2 : 0;
            return new GpuExtent2D(Pitch >> shift, Extent.Height >> shift);
        }
    }

    public readonly bool IsCompatible(in ImageDescription other) =>
        PixelFormat == other.PixelFormat && Samples == other.Samples && BytesPerBlock == other.BytesPerBlock;

    public readonly bool SameTiling(in ImageDescription other) => TileMode == other.TileMode && PipeBankXor == other.PipeBankXor;

    public static ulong SplitPipeBankXor(GuestTileMode tileMode, ulong address, out uint pipeBankXor)
    {
        var blockMask = tileMode switch
        {
            GuestTileMode.Display4KBXor or GuestTileMode.Standard4KBXor => 0xFFFUL,
            GuestTileMode.Display64KBXor => 0xFFFFUL,
            _ => 0UL,
        };
        pipeBankXor = (uint)(address & blockMask);
        return address & ~blockMask;
    }

    // Return the matching mip level in the containing image, or -1 if none matches.
    public readonly int FindMatchingMipLevel(in ImageDescription container)
    {
        if (container.Resources.Levels > MaxLevels)
        {
            return -1;
        }

        for (uint level = 0; level < container.Resources.Levels; level++)
        {
            if (FindMatchingArraySlice(container, (int)level) >= 0)
            {
                return (int)level;
            }
        }

        return -1;
    }

    // An uncompressed image whose texels are as large as a compressed image's blocks, or the other way round: a GPU texture
    // encoder writes the blocks of one level and layer of a compressed image through such an image.
    public readonly bool ViewsBlocksOf(in ImageDescription other) =>
        IsBlock != other.IsBlock && Samples == other.Samples && BytesPerBlock == other.BytesPerBlock;

    // Return the matching slice in the containing mip level, or -1 if none matches. A view of the other block class is
    // compared in blocks: a compressed side states its extent, pitch and height in texels.
    public readonly int FindMatchingArraySlice(in ImageDescription container, int mip)
    {
        // A view inside another image's chain is found by guest level; an image holding only the
        // resident tail of its chain numbers its levels from another one, so it never matches.
        var blockView = ViewsBlocksOf(container);
        if (FirstLevel != 0 || container.FirstLevel != 0 ||
            !(IsCompatible(container) || blockView) || !SameTiling(container) || Type != container.Type || IsVolume ||
            Resources.Levels != 1 || Resources.Layers == 0 || container.Resources.Layers == 0 || mip < 0 ||
            (uint)mip >= container.Resources.Levels || container.Resources.Levels > MaxLevels ||
            !IsValidRange(Data) || !IsValidRange(container.Data) || Data.Address < container.Data.Address || Data.Address >= container.Data.End)
        {
            return -1;
        }

        if (HasStencil != container.HasStencil ||
            (HasStencil && (Stencil.Address < container.Stencil.Address || Stencil.End > container.Stencil.End)))
        {
            return -1;
        }

        var layout = container.MipLayout[mip];
        var shift = blockView && IsBlock ? 2 : 0;
        var containerShift = blockView && container.IsBlock ? 2 : 0;
        if (Blocks(Extent.Width, shift) != Blocks(Math.Max(container.Extent.Width >> mip, 1), containerShift) ||
            Blocks(Extent.Height, shift) != Blocks(Math.Max(container.Extent.Height >> mip, 1), containerShift) ||
            Extent.Depth != container.Extent.Depth || MipLayout[0].Pitch >> shift != layout.Pitch >> containerShift ||
            MipLayout[0].Height >> shift != layout.Height >> containerShift ||
            layout.Size == 0 || layout.Size % container.Resources.Layers != 0 ||
            container.Data.Size % container.Resources.Layers != 0 || Data.Size % Resources.Layers != 0)
        {
            return -1;
        }

        // PS5 array slices contain the whole reversed mip chain, rather than
        // storing all slices of one mip contiguously.
        var sliceStride = container.Data.Size / container.Resources.Layers;
        var childStride = Data.Size / Resources.Layers;
        if (childStride != layout.Size / container.Resources.Layers || layout.Offset >= sliceStride ||
            childStride > sliceStride - layout.Offset || (Resources.Layers > 1 && childStride != sliceStride))
        {
            return -1;
        }

        // A mip-tail level starts where the tail block's swizzle puts its first texel: Ghost of Tsushima's reflection
        // probe faces take their 16x16 to 2x2 levels from one-level images at +0x800, +0x600, +0x500 and +0x400 of
        // each face's tail block. Matched only at the block's start, those were aliases of the cube, and every use of
        // one reloaded the whole cube from guest memory over the levels the GPU had written.
        // The location is worked out here and not read from MipLevelLayout.TailOffset, because a mip-chained color target
        // leaves that field empty; the address test before it keeps the work to images inside the level's block.
        var addressDelta = Data.Address - container.Data.Address;
        var tailOffset = 0ul;
        if (layout.Offset == 0 &&
            (addressDelta % sliceStride >= childStride || !TryGetTailLocationOffset(container, mip, out tailOffset)))
        {
            return -1;
        }

        // A tail level's image spans a whole block from its tail location: it ends that far past the layer's tail block.
        var levelOffset = layout.Offset + tailOffset;
        if (addressDelta < levelOffset || (addressDelta - levelOffset) % sliceStride != 0 || Data.End - tailOffset > container.Data.End)
        {
            return -1;
        }

        var layer = (addressDelta - levelOffset) / sliceStride;
        if (layer > int.MaxValue || layer >= container.Resources.Layers || Resources.Layers > container.Resources.Layers - layer)
        {
            return -1;
        }

        return (int)layer;
    }

    private static uint Blocks(uint texels, int shift) => (texels + (1u << shift) - 1) >> shift;

    // The levels in a tiled chain's mip tail share one block of each layer: a level's element (0,0) is at its tail location
    // in that block, which is where an image of that level alone starts. The image holds the level's elements where the chain
    // does only if the block's swizzle keeps the location's address bits apart from those of the level's own elements; tile
    // modes that fold x and y into shared address bits put them elsewhere, so there the image is not the level.
    private static bool TryGetTailLocationOffset(in ImageDescription container, int mip, out ulong offset)
    {
        offset = 0;
        if (!container.IsTiled || container.Resources.Levels <= 1 ||
            !TileGeometry.TryGetTiledTextureLayout(
                new TiledSurfaceDescription(container.GuestFormat, container.TileMode, TileSurfaceDimension.Flat2D,
                    container.Extent.Width, container.Extent.Height, 1, container.Resources.Levels),
                out var surface) ||
            (uint)mip < surface.FirstTailLevel)
        {
            return true;
        }

        var block = surface.Texture.Block;
        var level = surface.Mips[mip];
        if (!TileGeometry.TryGetBlockOffset(block, level.TailX, level.TailY, 0, out var location))
        {
            return false;
        }

        // The swizzle XORs bits of x and y into the offset, so the level's elements reach exactly the bits of its single-bit
        // coordinates.
        uint levelBits = 0;
        for (uint x = 1; x < level.Width; x <<= 1)
        {
            if (!TileGeometry.TryGetBlockOffset(block, x, 0, 0, out var bits)) return false;
            levelBits |= bits;
        }

        for (uint y = 1; y < level.Height; y <<= 1)
        {
            if (!TileGeometry.TryGetBlockOffset(block, 0, y, 0, out var bits)) return false;
            levelBits |= bits;
        }

        offset = location;
        return (location & levelBits) == 0;
    }

    public readonly bool IsSupportedDepthTarget
    {
        get
        {
            var rule = DepthFormatRule.FindByGuestFormat(GuestFormat);
            return rule != null && BytesPerBlock == rule.BytesPerElement &&
                   (HasStencil ? rule.IsStencilAttachmentFormat(PixelFormat) : PixelFormat == rule.DepthAttachmentFormat);
        }
    }

    public readonly bool IsSupportedDepthPlaneReadback
    {
        get
        {
            if (!IsSupportedDepthTarget)
            {
                return false;
            }

            var transferBytes = DepthFormatRule.AspectTransferBytes(PixelFormat);
            return transferBytes == BytesPerBlock || (BytesPerBlock == sizeof(ushort) && transferBytes == sizeof(uint));
        }
    }

    public readonly bool IsSupportedDisplayFormat => DisplayFormatRule.Supports(this);

    public readonly bool IsSupportedStandard64RenderTarget
    {
        get
        {
            if (TileMode != GuestTileMode.Standard64KB || Data.Address == 0 || (Data.Address & 0xffff) != 0 ||
                Extent.Width == 0 || Extent.Height == 0 || BytesPerBlock != 4 || Resources.Levels != 1 ||
                Resources.Layers != 1 || Samples != 1)
            {
                return false;
            }

            var expectedPitch = ((ulong)Extent.Width + 127) & ~127UL;
            var paddedHeight = ((ulong)Extent.Height + 127) & ~127UL;
            return expectedPitch <= uint.MaxValue && Pitch == expectedPitch &&
                   expectedPitch <= ulong.MaxValue / paddedHeight / BytesPerBlock &&
                   Data.Size == expectedPitch * paddedHeight * BytesPerBlock;
        }
    }

    public readonly bool IsTiledRenderTarget => TileMode == GuestTileMode.RenderTarget || IsSupportedStandard64RenderTarget;

    public readonly ulong DccSliceSize
    {
        get
        {
            const ulong DccBlockBytes = 4096;
            if (Metadata.Kind != MetadataKind.Dcc || TileMode != GuestTileMode.RenderTarget || Resources.Levels != 1 || Samples != 1 ||
                Extent.Width == 0 || Extent.Height == 0 || BytesPerBlock is 0 or > 16 || !System.Numerics.BitOperations.IsPow2(BytesPerBlock))
            {
                return 0;
            }

            var coverageBits = 20 - System.Numerics.BitOperations.TrailingZeroCount(BytesPerBlock);
            var blockWidth = 1UL << ((coverageBits + 1) / 2);
            var blockHeight = 1UL << (coverageBits / 2);
            return (Extent.Width + blockWidth - 1) / blockWidth * ((Extent.Height + blockHeight - 1) / blockHeight) * DccBlockBytes;
        }
    }

    public static bool IsSupportedDisplayRenderTargetTileMode(GuestTileMode tileMode) => tileMode == GuestTileMode.RenderTarget;

    public static bool CanUseDisplayNativeWithoutUpload(DisplayCompression compression, bool renderTarget, bool gpuModified, bool guestModified) =>
        compression is not (DisplayCompression.Uncompressed or DisplayCompression.Unsupported) && !guestModified && (renderTarget || gpuModified);

    public static DisplayCompression ClassifyDisplayCompression(bool compressed, ulong metadataAddress, uint dccControl, ulong dccClearColor)
    {
        const uint Dcc256_256_0 = 0x00000048;
        const uint Dcc256_64_64 = 0x00000208;
        if (!compressed)
        {
            return metadataAddress == 0 && dccControl == 0 && dccClearColor == 0 ? DisplayCompression.Uncompressed : DisplayCompression.Unsupported;
        }

        if (metadataAddress == 0 || (metadataAddress & 0xff) != 0 || dccClearColor != 0)
        {
            return DisplayCompression.Unsupported;
        }

        return dccControl switch
        {
            Dcc256_256_0 => DisplayCompression.Dcc256_256_0,
            Dcc256_64_64 => DisplayCompression.Dcc256_64_64,
            _ => DisplayCompression.Unsupported,
        };
    }

    // The size-equivalent guest format used to move render-target bytes through the tiler.
    public static GuestPixelFormat RenderTargetTransferFormat(uint bytesPerElement) => bytesPerElement switch
    {
        1 => GuestPixelFormat.Bits8UNorm,
        2 => GuestPixelFormat.Bits16UNorm,
        4 => GuestPixelFormat.Bits32Float,
        8 => GuestPixelFormat.Bits16_16_16_16Float,
        16 => GuestPixelFormat.Bits32_32_32_32Float,
        _ => throw GpuFatal.Fatal($"No transfer format exists for this render-target element size: bytes={bytesPerElement}."),
    };

    private static bool IsValidOptionalRange(GuestSpan range) => IsEmptyRange(range) || IsValidRange(range);

    // Rejects geometry, format and metadata combinations the image store cannot hold.
    public readonly void Validate()
    {
        if (!IsValidOptionalRange(Data))
        {
            throw ImageRequestBuilders.InvalidDescriptor($"The image data range is invalid: address=0x{Data.Address:X16} size=0x{Data.Size:X16}.");
        }

        if (!IsValidOptionalRange(Stencil))
        {
            throw ImageRequestBuilders.InvalidDescriptor($"The image stencil range is invalid: address=0x{Stencil.Address:X16} size=0x{Stencil.Size:X16}.");
        }

        if (PixelFormat == GpuFormat.Undefined)
        {
            if (IsEmptyRange(Data) || HasStencil || Metadata.Kind != MetadataKind.None || !IsEmptyRange(Metadata.Range) ||
                Metadata.Control != 0 || Metadata.Compression != DisplayCompression.Uncompressed || Metadata.StencilCompressed ||
                Extent.Width == 0 || Extent.Height == 0 || Extent.Depth == 0 ||
                Resources.Levels != 1 || Resources.Layers != 1 || Samples != 1 || Pitch != 0 || BytesPerBlock != 0)
            {
                throw ImageRequestBuilders.InvalidDescriptor("A stencil-association image must carry only a data range and an extent.");
            }

            return;
        }

        if (Extent.Width == 0 || Extent.Height == 0 || Extent.Depth == 0 || Resources.Levels == 0 ||
            Resources.Levels > MaxLevels || Resources.Layers == 0 || VulkanSampleCount(Samples) == 0 ||
            BytesPerBlock == 0 || (Data.Address != 0 && Pitch == 0))
        {
            throw ImageRequestBuilders.InvalidDescriptor($"The image geometry or format is invalid: extent={Extent.Width}x{Extent.Height}x{Extent.Depth} levels={Resources.Levels} layers={Resources.Layers} samples={Samples} bytesPerBlock={BytesPerBlock} pitch={Pitch}.");
        }

        switch (Type)
        {
            case GuestImageType.Color1D when Extent.Height != 1 || Extent.Depth != 1:
                throw ImageRequestBuilders.InvalidDescriptor($"A 1D image must have a height and depth of one: extent={Extent.Width}x{Extent.Height}x{Extent.Depth}.");
            case GuestImageType.Color3D when Resources.Layers != 1:
                throw ImageRequestBuilders.InvalidDescriptor($"A 3D image cannot have array layers: layers={Resources.Layers}.");
            case GuestImageType.Color2D when Extent.Depth != 1:
                throw ImageRequestBuilders.InvalidDescriptor($"A 2D image must have a depth of one: extent={Extent.Width}x{Extent.Height}x{Extent.Depth}.");
            case GuestImageType.Color1D:
            case GuestImageType.Color2D:
            case GuestImageType.Color3D:
                break;
            default:
                throw ImageRequestBuilders.InvalidDescriptor($"The image type is not a base type: type={(uint)Type}.");
        }

        if (FirstLevel != 0 && (Samples != 1 || IsVolume || FirstLevel + Resources.Levels > MaxLevels))
        {
            throw ImageRequestBuilders.InvalidDescriptor($"A resident-mip image needs a single-sample 2D chain: firstLevel={FirstLevel} levels={Resources.Levels} samples={Samples} type={Type}.");
        }

        if (Samples > 1 && Resources.Levels != 1)
        {
            throw ImageRequestBuilders.InvalidDescriptor($"A multisampled image cannot have mip levels: samples={Samples} levels={Resources.Levels}.");
        }

        if (Metadata.StencilCompressed && !HasStencil)
        {
            throw ImageRequestBuilders.InvalidDescriptor("Compressed stencil metadata needs a stencil plane.");
        }

        switch (Metadata.Kind)
        {
            case MetadataKind.None:
                if (!IsEmptyRange(Metadata.Range) || Metadata.Control != 0 ||
                    Metadata.DccClearWord != 0 || Metadata.DccClearWord1 != 0 || Metadata.Compression != DisplayCompression.Uncompressed || Metadata.StencilCompressed ||
                    Metadata.DccClearRegisterValid || Metadata.DccAlphaMsb)
                {
                    throw ImageRequestBuilders.InvalidDescriptor("An image without metadata carries metadata state.");
                }

                break;
            case MetadataKind.Htile:
                if (!IsValidRange(Metadata.Range) || Metadata.Compression != DisplayCompression.Uncompressed)
                {
                    throw ImageRequestBuilders.InvalidDescriptor($"The HTile metadata is invalid: address=0x{Metadata.Range.Address:X16} size=0x{Metadata.Range.Size:X16}.");
                }

                if (Metadata.DccClearWord != 0 || Metadata.DccClearWord1 != 0 || Metadata.DccClearRegisterValid || Metadata.DccAlphaMsb)
                {
                    throw ImageRequestBuilders.InvalidDescriptor("HTile metadata carries DCC clear state.");
                }

                break;
            case MetadataKind.Dcc:
                if (Metadata.Range.Address == 0 || Metadata.Range.Address >= TrackerLayout.SpaceBytes ||
                    Metadata.Range.Size > TrackerLayout.SpaceBytes - Metadata.Range.Address ||
                    Metadata.Compression == DisplayCompression.Unsupported)
                {
                    throw ImageRequestBuilders.InvalidDescriptor($"The DCC metadata is invalid: address=0x{Metadata.Range.Address:X16} size=0x{Metadata.Range.Size:X16} compression={Metadata.Compression}.");
                }

                break;
        }
    }

    public static GpuSampleCount VulkanSampleCount(uint samples) => samples switch
    {
        1 => GpuSampleCount.Count1Bit,
        2 => GpuSampleCount.Count2Bit,
        4 => GpuSampleCount.Count4Bit,
        8 => GpuSampleCount.Count8Bit,
        _ => 0,
    };
}

// The host depth and stencil attachment formats of each guest depth format.
public sealed record DepthFormatRule(GuestDepthFormat DepthFormat, GuestPixelFormat GuestFormat, uint BytesPerElement, GpuFormat DepthAttachmentFormat, GpuFormat[] StencilAttachmentFormats)
{
    public static readonly DepthFormatRule[] Table =
    [
        new(GuestDepthFormat.Z16, GuestPixelFormat.Bits16UNorm, 2, GpuFormat.D16Unorm, [GpuFormat.D16UnormS8Uint, GpuFormat.D24UnormS8Uint, GpuFormat.D32SfloatS8Uint]),
        new(GuestDepthFormat.Z32Float, GuestPixelFormat.Bits32Float, 4, GpuFormat.D32Sfloat, [GpuFormat.D32SfloatS8Uint, GpuFormat.Undefined, GpuFormat.Undefined]),
    ];

    public static DepthFormatRule? Find(GuestDepthFormat depthFormat)
    {
        foreach (var rule in Table)
            if (rule.DepthFormat == depthFormat) return rule;
        return null;
    }

    public static DepthFormatRule? FindByGuestFormat(GuestPixelFormat guestFormat)
    {
        foreach (var rule in Table)
            if (rule.GuestFormat == guestFormat) return rule;
        return null;
    }

    public bool IsStencilAttachmentFormat(GpuFormat format) =>
        format != GpuFormat.Undefined && Array.IndexOf(StencilAttachmentFormats, format) >= 0;

    public GpuFormat AttachmentFormat(bool hasStencil) => hasStencil ? StencilAttachmentFormats[0] : DepthAttachmentFormat;

    public static GpuFormat AttachmentFormat(GuestDepthFormat depthFormat, GuestStencilFormat stencilFormat)
    {
        bool hasStencil;
        switch (stencilFormat)
        {
            case GuestStencilFormat.Invalid: hasStencil = false; break;
            case GuestStencilFormat.Stencil8UInt: hasStencil = true; break;
            default: return GpuFormat.Undefined;
        }

        return Find(depthFormat)?.AttachmentFormat(hasStencil) ?? GpuFormat.Undefined;
    }

    public const GpuImageUsage DepthTargetUsage =
        GpuImageUsage.DepthStencilAttachmentBit | GpuImageUsage.SampledBit | GpuImageUsage.TransferSrcBit | GpuImageUsage.TransferDstBit;

    public static GpuFormat AspectTransferFormat(GpuFormat format) => format switch
    {
        GpuFormat.D16Unorm or GpuFormat.D16UnormS8Uint => GpuFormat.D16Unorm,
        GpuFormat.D24UnormS8Uint => GpuFormat.X8D24UnormPack32,
        GpuFormat.D32Sfloat or GpuFormat.D32SfloatS8Uint => GpuFormat.D32Sfloat,
        _ => GpuFormat.Undefined,
    };

    public static uint AspectTransferBytes(GpuFormat format) => AspectTransferFormat(format) switch
    {
        GpuFormat.D16Unorm => 2,
        GpuFormat.X8D24UnormPack32 or GpuFormat.D32Sfloat => 4,
        _ => 0,
    };

    public static uint EncodeD16AsD24(ushort value) => (uint)(((ulong)value * 0x00ffffff + 0x7fff) / 0xffff);

    public static uint EncodeD16AsD32(ushort value) => BitConverter.SingleToUInt32Bits(value / 65535.0f);
}

public readonly record struct DisplayPixelFormat(GpuFormat HostFormat, GuestPixelFormat GuestFormat, uint BytesPerElement, bool Bgra16);

// Display formats retain their encoded values; presentation applies the transfer function.
public static class DisplayFormatRule
{
    public static readonly (ulong PixelFormat, DisplayPixelFormat Info)[] Table =
    [
        (0x8000000022000000, new DisplayPixelFormat(GpuFormat.R8G8B8A8Srgb, GuestPixelFormat.Bits8_8_8_8Srgb, 4, false)),
        (0x8000000000000000, new DisplayPixelFormat(GpuFormat.B8G8R8A8Srgb, GuestPixelFormat.Bits8_8_8_8Srgb, 4, false)),
        (0x8100000022000000, new DisplayPixelFormat(GpuFormat.A2B10G10R10UnormPack32, GuestPixelFormat.Bits10_10_10_2UNorm, 4, false)),
        (0x8100000000000000, new DisplayPixelFormat(GpuFormat.A2R10G10B10UnormPack32, GuestPixelFormat.Bits10_10_10_2UNorm, 4, false)),
        (0x8100000622000000, new DisplayPixelFormat(GpuFormat.A2B10G10R10UnormPack32, GuestPixelFormat.Bits10_10_10_2UNorm, 4, false)),
        (0x8100000600000000, new DisplayPixelFormat(GpuFormat.A2R10G10B10UnormPack32, GuestPixelFormat.Bits10_10_10_2UNorm, 4, false)),
        (0x8100070422000000, new DisplayPixelFormat(GpuFormat.A2B10G10R10UnormPack32, GuestPixelFormat.Bits10_10_10_2UNorm, 4, false)),
        (0x8100070400000000, new DisplayPixelFormat(GpuFormat.A2R10G10B10UnormPack32, GuestPixelFormat.Bits10_10_10_2UNorm, 4, false)),
        (0xc001000622000000, new DisplayPixelFormat(GpuFormat.R16G16B16A16Sfloat, GuestPixelFormat.Bits16_16_16_16Float, 8, false)),
        (0xc001000600000000, new DisplayPixelFormat(GpuFormat.R16G16B16A16Sfloat, GuestPixelFormat.Bits16_16_16_16Float, 8, true)),
    ];

    public static bool TryDecode(ulong pixelFormat, out DisplayPixelFormat info)
    {
        foreach (var (candidate, decoded) in Table)
        {
            if (candidate == pixelFormat)
            {
                info = decoded;
                return true;
            }
        }

        info = default;
        return false;
    }

    public static bool Supports(in ImageDescription description)
    {
        foreach (var (_, info) in Table)
        {
            if (description.PixelFormat == info.HostFormat && description.GuestFormat == info.GuestFormat &&
                description.BytesPerBlock == info.BytesPerElement && description.Bgra16 == info.Bgra16)
            {
                return true;
            }
        }

        return false;
    }
}

// Decoders for the packed 32-bit clear values guest compute fills carry.
public static class PackedClearValue
{
    public static bool SupportsDccFixedColor(GpuFormat format) => DccComponentCount(format) != 0;

    public static bool TryDecodeDccColor(
        GpuFormat format,
        uint metadataFill,
        in MetadataDescription metadata,
        bool allowClearToRegister,
        out GpuClearColor clear)
    {
        clear = default;
        var code = (byte)metadataFill;
        if (metadataFill != code * 0x01010101u)
        {
            return false;
        }

        if (code == 0x20)
        {
            return allowClearToRegister && metadata.DccClearRegisterValid &&
                   TryDecodeRegisterColor(format, metadata.DccClearWord, metadata.DccClearWord1, out clear);
        }

        if (code == 0x00)
        {
            return true;
        }

        var components = DccComponentCount(format);
        if (components == 0 || code is not (0x40 or 0x80 or 0xc0))
        {
            return false;
        }

        var rgb = (code & 0x80) != 0 ? 1.0f : 0.0f;
        var alpha = (code & 0x40) != 0 ? 1.0f : 0.0f;
        Span<float> channels = stackalloc float[4] { rgb, rgb, rgb, alpha };
        if (!metadata.DccAlphaMsb)
        {
            (channels[0], channels[3]) = (channels[3], channels[0]);
        }

        if (components == 1)
        {
            channels[0] = channels[3];
        }
        else if (components == 2)
        {
            channels[1] = channels[3];
        }

        switch (format)
        {
            case GpuFormat.B8G8R8A8Unorm:
            case GpuFormat.B8G8R8A8Srgb:
            case GpuFormat.A2R10G10B10UnormPack32:
            case GpuFormat.A1R5G5B5UnormPack16:
            case GpuFormat.R5G6B5UnormPack16:
                (channels[0], channels[2]) = (channels[2], channels[0]);
                break;
            case GpuFormat.R5G5B5A1UnormPack16:
            case GpuFormat.R4G4B4A4UnormPack16:
                (channels[0], channels[3]) = (channels[3], channels[0]);
                (channels[1], channels[2]) = (channels[2], channels[1]);
                break;
        }

        clear = default;
        if (ViewFormatRules.IsIntegerFormat(format))
        {
            var (color, last) = IntegerOnes(format);
            clear.Uint32_0 = channels[0] != 0 ? color : 0;
            clear.Uint32_1 = channels[1] != 0 ? color : 0;
            clear.Uint32_2 = channels[2] != 0 ? color : 0;
            clear.Uint32_3 = channels[3] != 0 ? last : 0;
            return true;
        }

        clear.Float32_0 = channels[0];
        clear.Float32_1 = channels[1];
        clear.Float32_2 = channels[2];
        clear.Float32_3 = channels[3];
        return true;
    }

    // What a fixed clear code calls one in an integer format: the largest value of the channel, not 1 (Mesa radeonsi,
    // gfx8_get_dcc_clear_parameters). The last channel apart, as the 10-bit format has two bits of it.
    private static (uint Color, uint Last) IntegerOnes(GpuFormat format) => format switch
    {
        GpuFormat.R8Uint or GpuFormat.R8G8Uint or GpuFormat.R8G8B8A8Uint => (byte.MaxValue, byte.MaxValue),
        GpuFormat.R8Sint or GpuFormat.R8G8Sint or GpuFormat.R8G8B8A8Sint => ((uint)sbyte.MaxValue, (uint)sbyte.MaxValue),
        GpuFormat.R16Uint or GpuFormat.R16G16Uint or GpuFormat.R16G16B16A16Uint => (ushort.MaxValue, ushort.MaxValue),
        GpuFormat.R16Sint or GpuFormat.R16G16Sint or GpuFormat.R16G16B16A16Sint => ((uint)short.MaxValue, (uint)short.MaxValue),
        GpuFormat.R32Uint or GpuFormat.R32G32Uint or GpuFormat.R32G32B32A32Uint => (uint.MaxValue, uint.MaxValue),
        GpuFormat.R32Sint or GpuFormat.R32G32Sint or GpuFormat.R32G32B32A32Sint => (int.MaxValue, int.MaxValue),
        GpuFormat.A2B10G10R10UintPack32 => (0x3FF, 0x3),
        _ => throw new InvalidOperationException($"{format} has a DCC component count and no integer maximum."),
    };

    private static uint DccComponentCount(GpuFormat format) => format switch
    {
        GpuFormat.R8Uint or GpuFormat.R8Sint or GpuFormat.R16Uint or GpuFormat.R16Sint or GpuFormat.R32Uint or GpuFormat.R32Sint or
        GpuFormat.R8SNorm or GpuFormat.R16SNorm => 1,
        GpuFormat.R8G8Uint or GpuFormat.R8G8Sint or GpuFormat.R16G16Uint or GpuFormat.R16G16Sint or GpuFormat.R32G32Uint or
        GpuFormat.R32G32Sint or GpuFormat.R8G8SNorm or GpuFormat.R16G16SNorm => 2,
        GpuFormat.R8G8B8A8Uint or GpuFormat.R8G8B8A8Sint or GpuFormat.R16G16B16A16Uint or GpuFormat.R16G16B16A16Sint or
        GpuFormat.R32G32B32A32Uint or GpuFormat.R32G32B32A32Sint or GpuFormat.A2B10G10R10UintPack32 or
        GpuFormat.R8G8B8A8SNorm or GpuFormat.R16G16B16A16SNorm => 4,
        GpuFormat.R8Unorm or GpuFormat.R8Srgb or GpuFormat.R16Unorm or GpuFormat.R16Sfloat or GpuFormat.R32Sfloat => 1,
        GpuFormat.R8G8Unorm or GpuFormat.R8G8Srgb or GpuFormat.R16G16Unorm or GpuFormat.R16G16Sfloat or GpuFormat.R32G32Sfloat => 2,
        GpuFormat.R5G6B5UnormPack16 or GpuFormat.B10G11R11UfloatPack32 or GpuFormat.E5B9G9R9UfloatPack32 => 3,
        GpuFormat.R8G8B8A8Unorm or GpuFormat.R8G8B8A8Srgb or GpuFormat.B8G8R8A8Unorm or GpuFormat.B8G8R8A8Srgb or
        GpuFormat.A2B10G10R10UnormPack32 or GpuFormat.A2R10G10B10UnormPack32 or GpuFormat.A1R5G5B5UnormPack16 or
        GpuFormat.R4G4B4A4UnormPack16 or GpuFormat.R5G5B5A1UnormPack16 or GpuFormat.R16G16B16A16Unorm or GpuFormat.R16G16B16A16Sfloat or
        GpuFormat.R32G32B32A32Sfloat => 4,
        _ => 0,
    };

    // A buffer fill repeats the word in every texel, unlike a DCC clear register.
    public static bool TryDecodeBufferColor(GpuFormat format, uint packed, out GpuClearColor clear)
    {
        clear = default;
        switch (format)
        {
            case GpuFormat.R16G16Sfloat:
            case GpuFormat.R16G16B16A16Sfloat:
                var low = BitConverter.UInt16BitsToHalf((ushort)packed);
                var high = BitConverter.UInt16BitsToHalf((ushort)(packed >> 16));
                // A float conversion may change a NaN payload; keep the raw fill in that case.
                if (Half.IsNaN(low) || Half.IsNaN(high)) return false;
                clear.Float32_0 = clear.Float32_2 = (float)low;
                clear.Float32_1 = clear.Float32_3 = (float)high;
                return true;
            case GpuFormat.R4G4B4A4UnormPack16 or GpuFormat.R5G5B5A1UnormPack16 when (ushort)packed != (packed >> 16):
            case GpuFormat.E5B9G9R9UfloatPack32:
                // A raw fill can alternate 16-bit texels or use a noncanonical shared exponent.
                return false;
            case GpuFormat.R32G32Uint:
            case GpuFormat.R32G32B32A32Uint:
                clear.Uint32_0 = clear.Uint32_1 = clear.Uint32_2 = clear.Uint32_3 = packed;
                return true;
            default:
                return TryDecodeColor(format, packed, out clear);
        }
    }

    /// <summary>
    /// The colour of the clear registers (CB_COLOR_CLEAR_WORD0/1), which hold one packed texel: its low bytes are in the
    /// first word and nothing is repeated. A 16-byte texel keeps its alpha in the second word and one value for the rest.
    /// </summary>
    public static bool TryDecodeRegisterColor(GpuFormat format, uint word0, uint word1, out GpuClearColor clear)
    {
        static GpuClearColor Unorm(uint divisor, uint red, uint green = 0, uint blue = 0, uint alpha = 0) => new()
        {
            Float32_0 = red / (float)divisor, Float32_1 = green / (float)divisor,
            Float32_2 = blue / (float)divisor, Float32_3 = alpha / (float)divisor,
        };
        static GpuClearColor SNorm(int divisor, int red, int green = 0, int blue = 0, int alpha = 0) => new()
        {
            Float32_0 = Math.Max(red / (float)divisor, -1f), Float32_1 = Math.Max(green / (float)divisor, -1f),
            Float32_2 = Math.Max(blue / (float)divisor, -1f), Float32_3 = Math.Max(alpha / (float)divisor, -1f),
        };
        static GpuClearColor Uint(uint red, uint green = 0, uint blue = 0, uint alpha = 0) =>
            new() { Uint32_0 = red, Uint32_1 = green, Uint32_2 = blue, Uint32_3 = alpha };
        static GpuClearColor Sint(int red, int green = 0, int blue = 0, int alpha = 0) =>
            new() { Int32_0 = red, Int32_1 = green, Int32_2 = blue, Int32_3 = alpha };

        // A clear value is converted on its way into the texel, which may change the payload of a NaN: such a texel is refused.
        static bool Floats(uint count, uint red, uint green, uint blue, uint alpha, out GpuClearColor clear)
        {
            clear = Uint(red, green, blue, alpha);
            return !float.IsNaN(clear.Float32_0) && (count < 2 || !float.IsNaN(clear.Float32_1)) &&
                (count < 3 || (!float.IsNaN(clear.Float32_2) && !float.IsNaN(clear.Float32_3)));
        }

        static uint Half(uint bits) => BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf((ushort)bits));

        var byte0 = word0 & 0xFF;
        var byte1 = (word0 >> 8) & 0xFF;
        var byte2 = (word0 >> 16) & 0xFF;
        var byte3 = word0 >> 24;
        var red16 = word0 & 0xFFFF;
        var green16 = word0 >> 16;
        var blue16 = word1 & 0xFFFF;
        var alpha16 = word1 >> 16;
        switch (format)
        {
            case GpuFormat.R8Unorm: clear = Unorm(255, byte0); return true;
            case GpuFormat.R8SNorm: clear = SNorm(127, (sbyte)byte0); return true;
            case GpuFormat.R8Uint: clear = Uint(byte0); return true;
            case GpuFormat.R8Sint: clear = Sint((sbyte)byte0); return true;
            case GpuFormat.R8G8Unorm: clear = Unorm(255, byte0, byte1); return true;
            case GpuFormat.R8Srgb: clear = new GpuClearColor { Float32_0 = Srgb8(byte0) }; return true;
            case GpuFormat.R8G8Srgb: clear = new GpuClearColor { Float32_0 = Srgb8(byte0), Float32_1 = Srgb8(byte1) }; return true;
            case GpuFormat.R8G8SNorm: clear = SNorm(127, (sbyte)byte0, (sbyte)byte1); return true;
            case GpuFormat.R8G8Uint: clear = Uint(byte0, byte1); return true;
            case GpuFormat.R8G8Sint: clear = Sint((sbyte)byte0, (sbyte)byte1); return true;
            case GpuFormat.R8G8B8A8SNorm: clear = SNorm(127, (sbyte)byte0, (sbyte)byte1, (sbyte)byte2, (sbyte)byte3); return true;
            case GpuFormat.R8G8B8A8Uint: clear = Uint(byte0, byte1, byte2, byte3); return true;
            case GpuFormat.R8G8B8A8Sint: clear = Sint((sbyte)byte0, (sbyte)byte1, (sbyte)byte2, (sbyte)byte3); return true;
            case GpuFormat.A2B10G10R10UintPack32:
                clear = Uint(word0 & 0x3FF, (word0 >> 10) & 0x3FF, (word0 >> 20) & 0x3FF, word0 >> 30);
                return true;
            case GpuFormat.R5G6B5UnormPack16:
                clear = new GpuClearColor
                {
                    Float32_0 = ((word0 >> 11) & 31) / 31f, Float32_1 = ((word0 >> 5) & 63) / 63f, Float32_2 = (word0 & 31) / 31f, Float32_3 = 1f,
                };
                return true;
            case GpuFormat.A1R5G5B5UnormPack16:
                clear = new GpuClearColor
                {
                    Float32_0 = ((word0 >> 10) & 31) / 31f, Float32_1 = ((word0 >> 5) & 31) / 31f, Float32_2 = (word0 & 31) / 31f,
                    Float32_3 = (word0 >> 15) & 1,
                };
                return true;
            // The small floats are halves without a sign and with a shorter mantissa.
            case GpuFormat.B10G11R11UfloatPack32:
                return Floats(4, Half((word0 & 0x7FF) << 4), Half(((word0 >> 11) & 0x7FF) << 4), Half((word0 >> 22) << 5),
                    BitConverter.SingleToUInt32Bits(1f), out clear);
            case GpuFormat.R16Unorm: clear = Unorm(65535, red16); return true;
            case GpuFormat.R16SNorm: clear = SNorm(32767, (short)red16); return true;
            case GpuFormat.R16Uint: clear = Uint(red16); return true;
            case GpuFormat.R16Sint: clear = Sint((short)red16); return true;
            case GpuFormat.R16Sfloat: return Floats(1, Half(red16), 0, 0, 0, out clear);
            case GpuFormat.R16G16Unorm: clear = Unorm(65535, red16, green16); return true;
            case GpuFormat.R16G16SNorm: clear = SNorm(32767, (short)red16, (short)green16); return true;
            case GpuFormat.R16G16Uint: clear = Uint(red16, green16); return true;
            case GpuFormat.R16G16Sint: clear = Sint((short)red16, (short)green16); return true;
            case GpuFormat.R16G16Sfloat: return Floats(2, Half(red16), Half(green16), 0, 0, out clear);
            case GpuFormat.R16G16B16A16Unorm: clear = Unorm(65535, red16, green16, blue16, alpha16); return true;
            case GpuFormat.R16G16B16A16SNorm: clear = SNorm(32767, (short)red16, (short)green16, (short)blue16, (short)alpha16); return true;
            case GpuFormat.R16G16B16A16Uint: clear = Uint(red16, green16, blue16, alpha16); return true;
            case GpuFormat.R16G16B16A16Sint: clear = Sint((short)red16, (short)green16, (short)blue16, (short)alpha16); return true;
            case GpuFormat.R16G16B16A16Sfloat: return Floats(4, Half(red16), Half(green16), Half(blue16), Half(alpha16), out clear);
            case GpuFormat.R32G32Uint or GpuFormat.R32G32Sint: clear = Uint(word0, word1); return true;
            case GpuFormat.R32G32Sfloat: return Floats(2, word0, word1, 0, 0, out clear);
            case GpuFormat.R32G32B32A32Uint or GpuFormat.R32G32B32A32Sint: clear = Uint(word0, word0, word0, word1); return true;
            case GpuFormat.R32G32B32A32Sfloat: return Floats(4, word0, word0, word0, word1, out clear);
            default:
                return TryDecodeColor(format, word0, out clear);
        }
    }

    private static float Srgb8(uint value)
    {
        var encoded = (value & 0xff) / 255.0f;
        return encoded <= 0.04045f ? encoded / 12.92f : MathF.Pow((encoded + 0.055f) / 1.055f, 2.4f);
    }

    public static bool TryDecodeColor(GpuFormat format, uint packed, out GpuClearColor clear)
    {
        static float Unorm8(uint value) => (value & 0xff) / 255.0f;
        static GpuClearColor Rgba(float red, float green, float blue, float alpha) =>
            new() { Float32_0 = red, Float32_1 = green, Float32_2 = blue, Float32_3 = alpha };

        clear = default;
        switch (format)
        {
            case GpuFormat.R4G4B4A4UnormPack16:
                clear = Rgba(((packed >> 12) & 15) / 15f, ((packed >> 8) & 15) / 15f,
                    ((packed >> 4) & 15) / 15f, (packed & 15) / 15f);
                return true;
            case GpuFormat.R5G5B5A1UnormPack16:
                clear = Rgba(((packed >> 11) & 31) / 31f, ((packed >> 6) & 31) / 31f,
                    ((packed >> 1) & 31) / 31f, (float)(packed & 1));
                return true;
            case GpuFormat.E5B9G9R9UfloatPack32:
                var scale = MathF.ScaleB(1, (int)(packed >> 27) - 24);
                clear = Rgba((packed & 511) * scale, ((packed >> 9) & 511) * scale,
                    ((packed >> 18) & 511) * scale, 1f);
                return true;
            // A single-plane float target carries its clear as raw float bits.
            case GpuFormat.R32Sfloat:
                clear.Float32_0 = BitConverter.UInt32BitsToSingle(packed);
                return true;
            case GpuFormat.R32Uint:
                clear.Uint32_0 = packed;
                return true;
            case GpuFormat.R32Sint:
                clear.Int32_0 = (int)packed;
                return true;
            case GpuFormat.R8G8B8A8Srgb:
                clear.Float32_0 = Srgb8(packed);
                clear.Float32_1 = Srgb8(packed >> 8);
                clear.Float32_2 = Srgb8(packed >> 16);
                clear.Float32_3 = Unorm8(packed >> 24);
                return true;
            case GpuFormat.B8G8R8A8Srgb:
                clear.Float32_0 = Srgb8(packed >> 16);
                clear.Float32_1 = Srgb8(packed >> 8);
                clear.Float32_2 = Srgb8(packed);
                clear.Float32_3 = Unorm8(packed >> 24);
                return true;
            case GpuFormat.R8G8B8A8Unorm:
                clear.Float32_0 = Unorm8(packed);
                clear.Float32_1 = Unorm8(packed >> 8);
                clear.Float32_2 = Unorm8(packed >> 16);
                clear.Float32_3 = Unorm8(packed >> 24);
                return true;
            case GpuFormat.B8G8R8A8Unorm:
                clear.Float32_0 = Unorm8(packed >> 16);
                clear.Float32_1 = Unorm8(packed >> 8);
                clear.Float32_2 = Unorm8(packed);
                clear.Float32_3 = Unorm8(packed >> 24);
                return true;
            case GpuFormat.A2B10G10R10UnormPack32:
                clear.Float32_0 = (packed & 0x3ff) / 1023.0f;
                clear.Float32_1 = ((packed >> 10) & 0x3ff) / 1023.0f;
                clear.Float32_2 = ((packed >> 20) & 0x3ff) / 1023.0f;
                clear.Float32_3 = ((packed >> 30) & 0x3) / 3.0f;
                return true;
            case GpuFormat.A2R10G10B10UnormPack32:
                clear.Float32_0 = ((packed >> 20) & 0x3ff) / 1023.0f;
                clear.Float32_1 = ((packed >> 10) & 0x3ff) / 1023.0f;
                clear.Float32_2 = (packed & 0x3ff) / 1023.0f;
                clear.Float32_3 = ((packed >> 30) & 0x3) / 3.0f;
                return true;
            default:
                return false;
        }
    }

    public static bool TryDecodeStencil(uint packed, out byte clear)
    {
        clear = (byte)packed;
        return packed == clear * 0x01010101u;
    }

    public static bool TryDecodeDepth(GpuFormat format, uint packed, out float clear)
    {
        clear = 0;
        if (format is not (GpuFormat.D32Sfloat or GpuFormat.D32SfloatS8Uint))
        {
            return false;
        }

        var value = BitConverter.UInt32BitsToSingle(packed);
        if (!float.IsFinite(value) || value < 0.0f || value > 1.0f)
        {
            return false;
        }

        clear = value;
        return true;
    }
}

// Byte-exact and tracker-page overlap tests between guest ranges.
public static class GuestRangeOverlap
{
    private static void Require(ulong left, ulong leftSize, ulong right, ulong rightSize)
    {
        if (leftSize == 0 || rightSize == 0 || left > ulong.MaxValue - leftSize || right > ulong.MaxValue - rightSize)
        {
            throw GpuFatal.Fatal($"An image overlap range is invalid: left=0x{left:X16}+0x{leftSize:X} right=0x{right:X16}+0x{rightSize:X}.");
        }
    }

    public static bool Bytes(ulong left, ulong leftSize, ulong right, ulong rightSize)
    {
        Require(left, leftSize, right, rightSize);
        return left < right + rightSize && right < left + leftSize;
    }

    public static bool Bytes(GuestSpan left, GuestSpan right) => Bytes(left.Address, left.Size, right.Address, right.Size);

    public static bool Pages(ulong left, ulong leftSize, ulong right, ulong rightSize)
    {
        Require(left, leftSize, right, rightSize);
        var leftFirst = left / TrackerLayout.PageBytes;
        var leftLast = (left + leftSize - 1) / TrackerLayout.PageBytes;
        var rightFirst = right / TrackerLayout.PageBytes;
        var rightLast = (right + rightSize - 1) / TrackerLayout.PageBytes;
        return leftFirst <= rightLast && rightFirst <= leftLast;
    }

    public static bool Pages(GuestSpan left, GuestSpan right) => Pages(left.Address, left.Size, right.Address, right.Size);
}
