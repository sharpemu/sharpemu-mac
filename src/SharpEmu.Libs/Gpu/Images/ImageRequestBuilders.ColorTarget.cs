// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Images;

// A resolved color target: the request plus what the draw needs to attach and clear it.
public readonly record struct ColorTargetResolution(
    ImageRequest Request,
    ulong BaseAddress,
    ulong BackingSize,
    GpuExtent2D Extent,
    uint BaseMipLevel,
    uint BaseArrayLayer,
    uint Samples,
    ColorComponentMap ExportMapping,
    bool MetadataClearSupported,
    bool MetadataFixedClearSupported,
    GpuClearColor ColorClearValue)
{
    internal PackedColorTarget? Proxy { get; init; }
    public GpuFormat AttachmentFormat => Proxy?.AttachmentFormat ?? Request.View.Format;
}

// One layer window of a target view; the whole image has LastLayer + 1 layers.
public readonly record struct TargetViewRange(uint BaseLayer, uint LayerCount, uint ImageLayers)
{
    public static bool TryResolve(uint baseLayer, uint lastLayer, uint drawLayerOffset, out TargetViewRange range)
    {
        range = default;
        if (baseLayer > lastLayer || drawLayerOffset != 0)
        {
            return false;
        }

        range = new TargetViewRange(baseLayer, lastLayer - baseLayer + 1, lastLayer + 1);
        return true;
    }
}

public static partial class ImageRequestBuilders
{
    // One event per successful color request that returns a normalized view, including a request-cache hit.
    private static long _normalizedSliceRanges;

    /// <summary>
    /// Whether colour targets and textures carry the native colour-clear metadata: the
    /// DCC flags of a native clear and a CMASK description for a fast-cleared target.
    /// Process-wide. The Metal backend turns it off: it keeps its own DCC clear tracking
    /// (see MetalGpuBackend.ConfigureSharedGpuCode) and asks for the CMASK half alone.
    /// </summary>
    public static bool NativeColorClearMetadata { get; set; } = true;

    /// <summary>
    /// Whether fast-cleared colour targets carry their CMASK description when
    /// <see cref="NativeColorClearMetadata"/> is off. Process-wide.
    /// </summary>
    public static bool CmaskClearMetadata { get; set; }

    public static uint SampleCount(uint encodedLog2) => encodedLog2 <= 3 ? 1u << (int)encodedLog2 : 0;

    private static bool DccAlphaOnMsb(in ColorTargetWords words)
    {
        switch (words.Layout)
        {
            case ChannelLayout.Bits10_10_10_2:
            case ChannelLayout.Bits10_10_10_2Float:
            case ChannelLayout.Bits5_5_5_1:
                return true;
            case ChannelLayout.Bits2_10_10_10:
            case ChannelLayout.Bits1_5_5_5:
                return false;
        }

        var components = GuestPixelFormats.ResolveRenderTargetEncoding(words.Layout, words.NumberType).Components;
        if (components == 1)
        {
            return words.Order != ChannelOrder.Standard;
        }

        return components == 3 || words.Order is ChannelOrder.Standard or ChannelOrder.Alternate;
    }

    // DCC clears use the target's clear registers; the fixed-clear set is a format allow-list.
    private static (bool Supported, bool FixedSupported, GpuClearColor Value) DccClearInfo(GpuFormat format, bool hasDcc, in ColorTargetWords words)
    {
        GpuClearColor value = default;
        var supported = hasDcc && PackedClearValue.TryDecodeRegisterColor(format, words.ClearWord0, words.ClearWord1, out value);
        var fixedSupported = hasDcc && PackedClearValue.SupportsDccFixedColor(format);
        return (supported, fixedSupported, supported ? value : default);
    }

    public static bool SupportsDccFixedClear(GpuFormat format) => PackedClearValue.SupportsDccFixedColor(format);

    // Every draw rebuilds its targets' requests (a whole mip layout) from the same register words,
    // twice: once for the attachments and once for the pixel outputs. The build reads nothing but
    // its arguments, so a result is reused while they are equal.
    private struct ColorTargetMemo
    {
        public bool Valid;
        public ColorTargetWords Words;
        public bool Enabled;
        public uint DrawLayerOffset;
        public bool NativeClearMetadata;
        public bool CmaskMetadata;
        public uint NormalizedDepth;
        public ColorTargetResolution? Result;
    }

    private const int TargetMemoCount = 16;
    private const int TargetMemoWays = 4;

    [ThreadStatic]
    private static ColorTargetMemo[]? _colorTargetMemos;

    [ThreadStatic]
    private static byte[]? _colorTargetMemoNext;

    // The top bits of a Fibonacci hash of the whole address. The bits a shift picked before stay the same for targets
    // a multiple of 64 KB apart whose distance is a multiple of 1 MB too, or stays under it: a set of equal-sized
    // attachments fell into one or two buckets, overran their four ways, and every draw rebuilt every request.
    private static int TargetMemoSlot(ulong address) => (int)((address * 0x9E3779B97F4A7C15UL) >> (64 - 4));

    // Builds the request for a bound color target. Null when the slot carries no target.
    public static ColorTargetResolution? ColorTarget(in ColorTargetWords words, uint targetMask, uint drawLayerOffset, bool ignoreTargetMask)
    {
        if (Rendering.RenderTrace.Enabled)
        {
            return ColorTargetCore(in words, targetMask, drawLayerOffset, ignoreTargetMask, out _);
        }

        // The mask only decides whether a target exists; channel write masks are applied by
        // the draw. Keep equivalent masks together, including an ignored zero mask. Multiple
        // attachments often share the address hash, so retain four requests in each bucket.
        var enabled = words.BaseAddress != 0 && (ignoreTargetMask || (targetMask & 0xF) != 0);
        var nativeClearMetadata = NativeColorClearMetadata;
        var cmaskMetadata = nativeClearMetadata || CmaskClearMetadata;
        var memos = _colorTargetMemos ??= new ColorTargetMemo[TargetMemoCount * TargetMemoWays];
        var bucket = TargetMemoSlot(words.BaseAddress);
        var start = bucket * TargetMemoWays;
        for (var way = 0; way < TargetMemoWays; way++)
        {
            ref var held = ref memos[start + way];
            if (held.Valid && held.Enabled == enabled && held.DrawLayerOffset == drawLayerOffset &&
                held.NativeClearMetadata == nativeClearMetadata && held.CmaskMetadata == cmaskMetadata && held.Words.Equals(words))
            {
                if (held.NormalizedDepth != 0) ReportNormalizedSliceRange(held.NormalizedDepth);
                return held.Result;
            }
        }

        var result = ColorTargetCore(in words, targetMask, drawLayerOffset, ignoreTargetMask, out var normalizedDepth);
        var next = _colorTargetMemoNext ??= new byte[TargetMemoCount];
        var slot = start + next[bucket];
        next[bucket] = (byte)((next[bucket] + 1) % TargetMemoWays);
        memos[slot] = new ColorTargetMemo
        {
            Valid = true,
            Words = words,
            Enabled = enabled,
            DrawLayerOffset = drawLayerOffset,
            NativeClearMetadata = nativeClearMetadata,
            CmaskMetadata = cmaskMetadata,
            NormalizedDepth = normalizedDepth,
            Result = result,
        };
        return result;
    }

    private static void ReportNormalizedSliceRange(uint depth)
    {
        var normalized = Interlocked.Increment(ref _normalizedSliceRanges);
        if (normalized <= 8 || (normalized & (normalized - 1)) == 0)
        {
            Console.Error.WriteLine(
                $"[LOADER][INFO] normalized an exclusive 3D color-target slice range to depth={depth} count={normalized}");
        }
    }

    private static readonly ConcurrentDictionary<(GpuFormat Format, string Reason), bool> _ignoredCmaskClears = new();

    /// <summary>Why fast clears of targets in this format were ignored so far.</summary>
    internal static string[] IgnoredCmaskClears(GpuFormat format) =>
        [.. _ignoredCmaskClears.Keys.Where(ignored => ignored.Format == format).Select(ignored => ignored.Reason)];

    private static void ReportIgnoredCmaskClear(GpuFormat format, string reason, in ColorTargetWords words)
    {
        if (_ignoredCmaskClears.TryAdd((format, reason), true))
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] a colour target's fast clear through its CMASK is ignored, {reason}: format={format} " +
                $"clear0=0x{words.ClearWord0:X8} cmask=0x{words.CmaskAddress:X16} address=0x{words.BaseAddress:X16} " +
                $"info=0x{words.Info:X8} attrib=0x{words.Attrib:X8} attrib3=0x{words.Attrib3:X8}");
        }
    }

    private static ColorTargetResolution? ColorTargetCore(in ColorTargetWords words, uint targetMask, uint drawLayerOffset, bool ignoreTargetMask,
        out uint normalizedDepth)
    {
        normalizedDepth = 0;
        var mask = targetMask & 0xF;
        if (ignoreTargetMask && words.BaseAddress != 0 && mask == 0)
        {
            mask = 0xF;
        }

        if (words.BaseAddress == 0 || mask == 0)
        {
            if (Rendering.RenderTrace.Enabled)
            {
                Rendering.RenderTrace.Write($"ColorAttachmentRejected reason={(words.BaseAddress == 0 ? "zero-address" : "masked-output")} address=0x{words.BaseAddress:X16} mask=0x{mask:X}");
            }
            return null;
        }

        var samples = SampleCount(words.FragmentsLog2);
        if (samples == 0 || words.SamplesLog2 < words.FragmentsLog2)
        {
            throw GpuFatal.Fatal($"The render-target sample configuration is not supported: samples={words.SamplesLog2} fragments={words.FragmentsLog2}.");
        }

        if (!TargetViewRange.TryResolve(words.SliceStart, words.SliceMax, drawLayerOffset, out var view))
        {
            throw GpuFatal.Fatal($"The render-target view is invalid: base={words.SliceStart} last={words.SliceMax} drawOffset={drawLayerOffset}.");
        }

        var levels = words.MaxMip + 1;
        if (levels > ImageDescription.MaxLevels || words.MipLevel >= levels)
        {
            throw GpuFatal.Fatal($"The render-target mip range is not supported: current={words.MipLevel} levels={levels}.");
        }

        if (words.Dimension > 2)
        {
            throw GpuFatal.Fatal($"The render-target dimension is not supported: dimension={words.Dimension}.");
        }

        var imageType = words.Dimension switch { 0 => GuestImageType.Color1D, 1 => GuestImageType.Color2D, _ => GuestImageType.Color3D };
        var is1D = imageType == GuestImageType.Color1D;
        var volume = imageType == GuestImageType.Color3D;
        if (is1D && words.Height != 0)
        {
            throw GpuFatal.Fatal($"A 1D render target has a nonzero height: height={words.Height}.");
        }

        if (is1D && words.Depth + 1 > view.ImageLayers)
        {
            view = view with { ImageLayers = words.Depth + 1 };
        }

        if (is1D && samples != 1)
        {
            throw GpuFatal.Fatal("A multisampled 1D render target is not supported.");
        }

        if (volume && samples != 1)
        {
            throw GpuFatal.Fatal("A multisampled 3D render target is not supported.");
        }

        var depth = volume ? words.Depth + 1 : 1;
        // Some Prospero titles encode a full 3D attachment with SliceMax as
        // the exclusive depth (one past the last slice). The hardware accepts
        // that form, while Vulkan needs the actual slice count for a 2D-array
        // view. Normalize only this exact one-past range; other invalid views
        // remain rejected below.
        if (volume && view.BaseLayer == 0 && view.LayerCount == depth + 1)
        {
            view = new TargetViewRange(0, depth, depth);
            normalizedDepth = depth;
        }
        var tileMode = words.TileMode;
        var standard256 = tileMode == GuestTileMode.Standard256B;
        var standard4 = tileMode == GuestTileMode.Standard4KB;
        var standard64 = tileMode == GuestTileMode.Standard64KB;
        var depthTile = tileMode == GuestTileMode.Depth;
        var xorTile = tileMode is GuestTileMode.Display4KBXor or GuestTileMode.Display64KBXor or GuestTileMode.Standard4KBXor;
        var textureTile = standard256 || standard4 || standard64 || depthTile || xorTile;
        bool tiled;
        switch (tileMode)
        {
            case GuestTileMode.Linear:
            case GuestTileMode.Standard256B:
            case GuestTileMode.Standard4KB:
            case GuestTileMode.Standard64KB:
            case GuestTileMode.Display4KBXor:
            case GuestTileMode.Display64KBXor:
            case GuestTileMode.Standard4KBXor:
            case GuestTileMode.Depth:
            case GuestTileMode.RenderTarget:
                tiled = tileMode != GuestTileMode.Linear;
                break;
            default:
                throw GpuFatal.Fatal($"The render-target tile mode is unknown: tile={(uint)tileMode}.");
        }

        if (!tiled && levels > 1)
        {
            throw GpuFatal.Fatal("A linear mipmapped render target is not supported.");
        }

        if (samples > 1 && (!tiled || levels != 1))
        {
            throw GpuFatal.Fatal("A multisampled render target needs a single-mip tiled surface.");
        }

        if (textureTile && samples != 1)
        {
            throw GpuFatal.Fatal("A texture-tiled color render target does not support multisampling.");
        }

        var width = words.Width + 1;
        var height = words.Height + 1;
        // As for textures: no level past the chain's 1x1 level, but the one rendered to stays.
        levels = Math.Min(levels, Math.Max(ImageDescription.FullChainLevels(width, height, depth), words.MipLevel + 1));
        var targetFormat = GuestSurfaceFormats.RenderTargetFormat(words.Layout, words.NumberType, words.Order);
        var bytesPerElement = targetFormat.BytesPerElement;
        if (bytesPerElement == 0)
        {
            throw GpuFatal.Fatal("The render-target format has no valid element size.");
        }

        var transferFormat = ImageDescription.RenderTargetTransferFormat(bytesPerElement);
        var baseAddress = ImageDescription.SplitPipeBankXor(tileMode, words.BaseAddress, out var pipeBankXor);
        TileTextureBlockLayout textureTileLayout = default;
        if (textureTile &&
            (!TileGeometry.TryGetTextureBlockLayout(transferFormat, tileMode, volume, out textureTileLayout) ||
             (baseAddress & (textureTileLayout.Block.BlockSize - 1UL)) != 0 ||
             words.FmaskCompression || words.FmaskCompressionDisabled || words.FmaskOneFragment || words.FastClear || words.DccEnabled ||
             words.DccAddress != 0 || words.DataWriteOnDccClearToRegister))
        {
            throw GpuFatal.Fatal(
                $"The texture-tiled render target is not supported: address=0x{words.BaseAddress:X16} tile={(uint)tileMode} info=0x{words.Info:X8} " +
                $"cmask=0x{words.CmaskAddress:X16} fmask=0x{words.FmaskAddress:X16} dcc=0x{words.DccAddress:X16} dccControl=0x{words.DccControl:X8}.");
        }

        if ((standard64 || depthTile) && (words.Dimension != 1 || words.Depth != 0 || (depthTile && (view.BaseLayer != 0 || view.ImageLayers != 1))))
        {
            throw GpuFatal.Fatal(
                $"The 64 KiB texture-tiled render-target view is not supported: dimension={words.Dimension} depth={words.Depth} baseLayer={view.BaseLayer} layers={view.ImageLayers}.");
        }

        uint pitch;
        if (tiled)
        {
            pitch = volume || textureTile
                ? TileGeometry.TexturePitch(transferFormat, width, tileMode)
                : TileGeometry.RenderTargetPitch(width, bytesPerElement, words.FragmentsLog2);
            if (pitch == 0)
            {
                throw GpuFatal.Fatal($"The render-target pitch is not supported: width={width} bytes={bytesPerElement}.");
            }
        }
        else
        {
            // A linear color buffer uses the same 256-byte row alignment as a linear texture of the same memory;
            // an unaligned pitch made the target and a later texture view of it two different cached images.
            pitch = TileGeometry.TexturePitch(transferFormat, width, GuestTileMode.Linear);
        }

        var (mipSpans, mipPadded) = MipLayoutScratch.Rent();
        TiledSurfaceLayout? volumeLayout = null;
        ulong size;
        ulong backingSize = 0;
        if (volume)
        {
            var surfaceDescription = new TiledSurfaceDescription(transferFormat, tileMode, TileSurfaceDimension.Volume3D, width, height, depth, levels, 1);
            if (!tiled || !TileGeometry.TryGetTiledTextureLayout(surfaceDescription, out volumeLayout))
            {
                throw GpuFatal.Fatal($"The 3D render-target layout is not supported: extent={width}x{height}x{depth} levels={levels} tile={(uint)tileMode}.");
            }

            size = volumeLayout.BlockSliceSize;
            backingSize = volumeLayout.TotalSize;
        }
        else if (tiled)
        {
            TileSizeAndAlignment layout = default;
            bool validLayout;
            if (textureTile)
            {
                TileGeometry.TryGetTextureSize(transferFormat, width, height, levels, tileMode, out layout, mipSpans, mipPadded);
                validLayout = layout.Size != 0 && layout.Align == textureTileLayout.Block.BlockSize;
            }
            else
            {
                validLayout = levels == 1
                    ? TileGeometry.TryGetRenderTargetSize(width, height, pitch, bytesPerElement, out layout, words.FragmentsLog2)
                    : TileGeometry.TryGetRenderTargetMipLayout(width, height, pitch, bytesPerElement, levels, out layout, mipSpans, mipPadded);
            }

            if (!validLayout)
            {
                throw GpuFatal.Fatal($"The render-target layout is not supported: extent={width}x{height} pitch={pitch} bytes={bytesPerElement} levels={levels}.");
            }

            size = layout.Size;
            if (levels == 1)
            {
                mipSpans[0] = new TileLevelSpan { Size = (uint)size };
                // The rows a layer's bytes hold, as a texture's layout states them: by the height it was drawn with, a layer of a
                // sampled array was no part of that array unless the height filled its last blocks (FindMatchingArraySlice).
                // Ghost of Tsushima draws two of ten 1920x2160 shadow masks a frame and then samples the array: the target and
                // the array replaced each other every frame, with a writeback and an upload of all ten layers.
                mipPadded[0] = new TilePaddedSize(pitch, samples == 1 ? (uint)(size / ((ulong)pitch * bytesPerElement)) : height);
            }
        }
        else
        {
            size = (ulong)pitch * height * bytesPerElement * samples;
            if (size > uint.MaxValue)
            {
                throw GpuFatal.Fatal($"The linear render-target slice exceeds the supported layout size: size=0x{size:X}.");
            }

            mipSpans[0] = new TileLevelSpan { Size = (uint)size };
            mipPadded[0] = new TilePaddedSize(pitch, height);
        }

        if (size == 0 || (!volume && size > ulong.MaxValue / view.ImageLayers))
        {
            throw GpuFatal.Fatal($"The render-target memory footprint is invalid: size=0x{size:X} layers={view.ImageLayers}.");
        }

        if (!volume)
        {
            // A 2D attachment needs the array prefix through CB_COLOR_VIEW.SLICE_MAX. MIP0_DEPTH
            // can describe trailing layers that the current view does not access.
            backingSize = size * view.ImageLayers;
        }

        if (backingSize == 0)
        {
            throw GpuFatal.Fatal($"The render-target backing is empty: address=0x{words.BaseAddress:X16}.");
        }

        if (!new GuestSpan(baseAddress, backingSize).IsValid)
        {
            throw GpuFatal.Fatal($"The render-target backing range is invalid: address=0x{words.BaseAddress:X16} size=0x{backingSize:X}.");
        }

        var viewExtent = new GpuExtent2D(Math.Max(width >> (int)words.MipLevel, 1), Math.Max(height >> (int)words.MipLevel, 1));
        var viewDepth = Math.Max(depth >> (int)words.MipLevel, 1);
        if (volume && view.BaseLayer < viewDepth && view.LayerCount > viewDepth - view.BaseLayer)
        {
            // Titles bind a whole volume with the last slice set to its depth, one past the end;
            // the color block stops at the last slice of the mip.
            view = view with { LayerCount = viewDepth - view.BaseLayer, ImageLayers = viewDepth };
        }

        if (volume && view.BaseLayer >= viewDepth)
        {
            throw GpuFatal.Fatal($"The 3D render-target view starts past the mip depth: base={view.BaseLayer} count={view.LayerCount} depth={viewDepth} mip={words.MipLevel}.");
        }
        if (volume)
        {
            // The slice window does not increase the storage depth of a volume.
            view = view with { LayerCount = Math.Min(view.LayerCount, viewDepth - view.BaseLayer) };
        }
        if (volume)
        {
            // The slice window does not increase the storage depth of a volume.
            view = view with { LayerCount = Math.Min(view.LayerCount, viewDepth - view.BaseLayer) };
        }

        var description = ImageDescription.Create();
        description.Data = new GuestSpan(baseAddress, backingSize);
        description.PixelFormat = targetFormat.HostFormat;
        description.GuestFormat = transferFormat;
        description.Type = imageType;
        description.Extent = new GpuExtent3D(width, height, depth);
        description.Resources = new SubresourceCount(levels, volume ? 1 : view.ImageLayers);
        description.Pitch = pitch;
        description.BytesPerBlock = bytesPerElement;
        description.Samples = samples;
        description.TileMode = tileMode;
        description.PipeBankXor = pipeBankXor;
        var hasDcc = words.DccEnabled && words.DccAddress != 0;
        if (hasDcc)
        {
            // DCC lives in its own allocation; the address lets the cache match fills seen before the target.
            _ = TileGeometry.TryGetDccSize(
                width, height, volume ? depth : view.ImageLayers, bytesPerElement, levels, tileMode,
                out var metadataSize, words.FragmentsLog2);
            description.Metadata.Kind = MetadataKind.Dcc;
            description.Metadata.Range = new GuestSpan(words.DccAddress, metadataSize.Size);
            description.Metadata.DccClearWord = words.ClearWord0;
            description.Metadata.DccClearWord1 = words.ClearWord1;
            description.Metadata.DccClearRegisterValid = true;
            description.Metadata.DccAlphaMsb = DccAlphaOnMsb(words);
        }

        Span<MipLevelLayout> layouts = stackalloc MipLevelLayout[ImageDescription.MaxLevels];
        for (var level = 0; level < levels; level++)
        {
            if (volume)
            {
                var mip = volumeLayout!.Mips[level];
                layouts[level] = new MipLevelLayout { Offset = mip.Offset, Size = mip.Size, Pitch = mip.PaddedWidth, Height = mip.PaddedHeight };
                continue;
            }

            var span = mipSpans[level];
            var levelOffset = span.SourceSize != 0 ? span.SourceOffset : span.Offset;
            var levelSize = (ulong)(span.SourceSize != 0 ? span.SourceSize : span.Size) * view.ImageLayers;
            layouts[level] = new MipLevelLayout { Offset = levelOffset, Size = levelSize, Pitch = mipPadded[level].Width, Height = mipPadded[level].Height };
        }
        description.MipLayout.SetPrefix(layouts[..(int)levels]);

        var viewType = is1D
            ? view.LayerCount == 1 ? GpuImageViewType.Type1D : GpuImageViewType.Type1DArray
            : view.LayerCount == 1 ? GpuImageViewType.Type2D : GpuImageViewType.Type2DArray;
        var viewDescription = new ImageViewDescription(
            targetFormat.HostFormat, viewType, GpuImageAspect.ColorBit, words.MipLevel, 1, view.BaseLayer, view.LayerCount, default, GpuImageUsage.ColorAttachmentBit);
        var request = new ImageRequest(description, viewDescription, ImageRole.ColorTarget);
        var (clearSupported, fixedClearSupported, clearValue) = DccClearInfo(targetFormat.HostFormat, hasDcc, in words);
        // A format the native path has no colours for keeps the generic metadata, as a texture's does.
        if (NativeColorClearMetadata && hasDcc && fixedClearSupported && words.Order == ChannelOrder.Standard &&
            NativeColorClear.TryDecode(0x40, targetFormat.HostFormat, alphaOnLeastSignificantBits: false, out _) &&
            !is1D && levels == 1 && samples == 1 && tileMode == GuestTileMode.RenderTarget)
        {
            var sliceSize = NativeColorClear.SliceSize(width, height, bytesPerElement);
            var metadataSize = sliceSize * description.TransferLayers;
            if (sliceSize != 0 && (words.DccAddress & 4095) == 0 &&
                metadataSize <= ulong.MaxValue - words.DccAddress)
            {
                description.Metadata.Range = new GuestSpan(words.DccAddress, metadataSize);
                description.Metadata.NativeColorClear = true;
                description.Metadata.ColorAlphaOnLeastSignificantBits = words.Layout is
                    ChannelLayout.Bits8 or ChannelLayout.Bits16 or ChannelLayout.Bits32 or
                    ChannelLayout.Bits2_10_10_10 or ChannelLayout.Bits1_5_5_5;
                description.Metadata.ColorMetadataBaseLayer = view.BaseLayer;
                description.Metadata.PackedColorClearSupported = clearSupported;
                description.Metadata.PackedColorClear = clearValue;
                request = new ImageRequest(description, viewDescription, ImageRole.ColorTarget);
            }
        }
        // DCC takes precedence. CMASK register clears apply only to single-sample color targets; a target that may be fast
        // cleared and is not described says so.
        if ((NativeColorClearMetadata || CmaskClearMetadata) && !words.DccEnabled && words.FastClear && words.CmaskAddress != 0)
        {
            var sliceSize = NativeColorClear.CmaskSliceSize(width, height);
            var metadataSize = sliceSize * description.TransferLayers;
            var refused =
                words.FmaskCompression || samples != 1 ? "it is multisampled" :
                words.WriteVrsRateHintToCmask ? "its CMASK holds shading rates" :
                is1D || levels != 1 || tileMode != GuestTileMode.RenderTarget ? "the layout of its CMASK is not known" :
                sliceSize == 0 || (words.CmaskAddress & 4095) != 0 || metadataSize > ulong.MaxValue - words.CmaskAddress
                    ? "its CMASK is not a valid range" : null;
            // Zero is every format's zero colour.
            if (!PackedClearValue.TryDecodeRegisterColor(targetFormat.HostFormat, words.ClearWord0, words.ClearWord1, out var cmaskClear) &&
                (words.ClearWord0 | words.ClearWord1) != 0)
            {
                refused ??= "its clear colour is not decoded";
            }

            if (refused is not null)
            {
                ReportIgnoredCmaskClear(targetFormat.HostFormat, refused, in words);
            }
            else
            {
                description.Metadata.Kind = MetadataKind.Cmask;
                description.Metadata.Range = new GuestSpan(words.CmaskAddress, metadataSize);
                description.Metadata.NativeColorClear = true;
                description.Metadata.ColorMetadataBaseLayer = view.BaseLayer;
                description.Metadata.PackedColorClearSupported = true;
                description.Metadata.PackedColorClear = cmaskClear;
                request = new ImageRequest(description, viewDescription, ImageRole.ColorTarget);
            }
        }
        if (ImageClearTrace.Enabled)
        {
            ImageClearTrace.Write($"target image=0x{words.BaseAddress:X16} extent={width}x{height} format={targetFormat.HostFormat} " +
                $"metadata=0x{words.DccAddress:X16} enabled={hasDcc} mip={words.MipLevel} layer={view.BaseLayer} layers={view.LayerCount} " +
                $"info=0x{words.Info:X8} control=0x{words.DccControl:X8} clear0=0x{words.ClearWord0:X8} clear1=0x{words.ClearWord1:X8} " +
                $"packedSupported={clearSupported} fixedSupported={fixedClearSupported}");
        }
        if (normalizedDepth != 0) ReportNormalizedSliceRange(normalizedDepth);
        return new ColorTargetResolution(
            request, baseAddress, backingSize, viewExtent, words.MipLevel, view.BaseLayer, samples, targetFormat.ExportMapping,
            clearSupported, fixedClearSupported, clearValue);
    }
}
