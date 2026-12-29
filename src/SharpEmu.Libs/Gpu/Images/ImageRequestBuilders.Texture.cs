// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Images;

// A descriptor the texture builder rejected inside ImageRequestBuilders.RejectInvalidDescriptors.
public sealed class TextureDescriptorRejectedException(string message) : Exception(message);

// A texture request built from the descriptor words and the shape the shader was compiled with. Fields, not properties:
// a request is about 560 bytes, and passing a property to an `in` parameter copies it.
public struct TextureRequestResolution(ImageRequest request, bool exactFormat, GpuFormat viewFormat, uint swizzle)
{
    public ImageRequest Request = request;
    public bool ExactFormat = exactFormat;
    public GpuFormat ViewFormat = viewFormat;
    public uint Swizzle = swizzle;
}

public static partial class ImageRequestBuilders
{
    [ThreadStatic] private static int _rejectInvalidDescriptors;

    // Inside this scope a descriptor the builder cannot turn into a texture request throws TextureDescriptorRejectedException
    // instead of stopping the GPU: a bindless heap record holds whatever the game last wrote there.
    public static RejectionScope RejectInvalidDescriptors()
    {
        _rejectInvalidDescriptors++;
        return default;
    }

    public readonly struct RejectionScope : IDisposable
    {
        public void Dispose() => _rejectInvalidDescriptors--;
    }

    internal static Exception InvalidDescriptor(string message) =>
        _rejectInvalidDescriptors > 0 ? new TextureDescriptorRejectedException(message) : GpuFatal.Fatal(message);

    internal static ShaderImageShape ShapeOf(ImageResource image) => new(
        Volume: image.Dimension == ImageDimension.Dim3D,
        Arrayed: image.Cube || image.Dimension is ImageDimension.Dim1DArray or ImageDimension.Dim2DArray or ImageDimension.Dim2DMsaaArray,
        Cube: image.Cube,
        Storage: image.ResourceClass == ImageResourceClass.Storage,
        DynamicMip: image.MipMode == ImageMipMode.DynamicStorage,
        NumericClass: NumericClassOf(image),
        OneDimensional: image.Dimension is ImageDimension.Dim1D or ImageDimension.Dim1DArray,
        R128: image.R128,
        Multisampled: image.Dimension is ImageDimension.Dim2DMsaa or ImageDimension.Dim2DMsaaArray,
        DepthCompare: image.DepthCompare,
        Atomic: image.Atomic,
        Atomic64: image.Atomic64);

    // The unsigned format of a signed-integer one: the view of a write-only signed storage image the program writes as
    // unsigned bits (ResourceMaterializer). Undefined for any other format.
    private static GpuFormat UnsignedOfSigned(GpuFormat format) => format switch
    {
        GpuFormat.R8Sint => GpuFormat.R8Uint,
        GpuFormat.R8G8Sint => GpuFormat.R8G8Uint,
        GpuFormat.R8G8B8A8Sint => GpuFormat.R8G8B8A8Uint,
        GpuFormat.R16Sint => GpuFormat.R16Uint,
        GpuFormat.R16G16Sint => GpuFormat.R16G16Uint,
        GpuFormat.R16G16B16A16Sint => GpuFormat.R16G16B16A16Uint,
        GpuFormat.R32Sint => GpuFormat.R32Uint,
        GpuFormat.R32G32Sint => GpuFormat.R32G32Uint,
        GpuFormat.R32G32B32A32Sint => GpuFormat.R32G32B32A32Uint,
        GpuFormat.A2B10G10R10SintPack32 => GpuFormat.A2B10G10R10UintPack32,
        _ => GpuFormat.Undefined,
    };

    private static TextureNumericClass NumericClassOf(ImageResource image) => image.NumericClass switch
    {
        ImageNumericClass.Uint or ImageNumericClass.Uint64 => TextureNumericClass.Uint,
        ImageNumericClass.Sint => TextureNumericClass.Sint,
        _ => TextureNumericClass.Float,
    };

    internal static readonly GpuComponentMapping NullTextureMapping =
        new(GpuComponentSwizzle.Zero, GpuComponentSwizzle.Zero, GpuComponentSwizzle.Zero, GpuComponentSwizzle.Zero);

    // A null descriptor binds a one-texel image of the numeric class the shader expects.
    public static ImageRequest NullTexture(in ShaderImageShape shape)
    {
        var numericClass = shape.NumericClass;
        var storage = shape.Storage;
        var (format, guestFormat) = numericClass switch
        {
            TextureNumericClass.Float => (GpuFormat.R32Sfloat, GuestPixelFormat.Bits32Float),
            TextureNumericClass.Uint => (GpuFormat.R32Uint, GuestPixelFormat.Bits32UInt),
            TextureNumericClass.Sint => (GpuFormat.R32Sint, GuestPixelFormat.Bits32SInt),
            _ => throw GpuFatal.Fatal($"A null image needs a supported numeric class: class={numericClass}."),
        };
        // A 64-bit atomic binding is typed over RG32Uint texels, so its placeholder is too.
        if (shape.Atomic64)
        {
            (format, guestFormat) = (shape.NativeInt64Atomics ? GpuFormat.R64Uint : GpuFormat.R32G32Uint, GuestPixelFormat.Bits32_32UInt);
        }
        // Depth-reference sampling needs a depth view even for the placeholder.
        var depthCompare = shape.DepthCompare && numericClass == TextureNumericClass.Float && !storage;
        if (depthCompare)
        {
            format = GpuFormat.D32Sfloat;
        }

        var description = ImageDescription.Create();
        description.PixelFormat = format;
        description.GuestFormat = guestFormat;
        description.Type = shape.Volume
            ? GuestImageType.Color3D
            : shape.OneDimensional ? GuestImageType.Color1D : GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(1, 1, 1);
        description.Resources = SubresourceCount.Single;
        description.BytesPerBlock = shape.Atomic64 ? 8u : 4u;
        description.Samples = shape.Multisampled ? 4u : 1u;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = 0, Pitch = 1, Height = 1 };
        var view = ImageViewDescription.Default with
        {
            Format = format,
            Type = shape.Volume
                ? GpuImageViewType.Type3D
                : shape.OneDimensional
                    ? shape.Arrayed ? GpuImageViewType.Type1DArray : GpuImageViewType.Type1D
                    : shape.Arrayed ? GpuImageViewType.Type2DArray : GpuImageViewType.Type2D,
            Aspect = depthCompare ? GpuImageAspect.DepthBit : GpuImageAspect.ColorBit,
            Usage = storage ? GpuImageUsage.StorageBit : GpuImageUsage.SampledBit,
            // A null descriptor's destination selects are all zero (SEL_0), so the hardware reads 0 in every channel
            // whatever the placeholder holds. Storage views take no component swizzle.
            Mapping = storage || depthCompare ? default : NullTextureMapping,
        };
        return new ImageRequest(description, view, storage ? ImageRole.StorageImage : ImageRole.Texture);
    }

    // A depth placeholder reads its value into red, as sampled depth views do.
    private static TextureRequestResolution NullTextureResolution(in ShaderImageShape shape)
    {
        var request = NullTexture(shape);
        var swizzle = request.Description.IsDepth ? ViewFormatRules.PackDestinationSelect(4, 0, 0, 1) : 0u;
        return new TextureRequestResolution(request, false, request.View.Format, swizzle);
    }

    // Fills the mip layout of a texture from the guest tiling rules.
    public static void PopulateTextureMipLayout(ref ImageDescription description)
    {
        Span<MipLevelLayout> layouts = stackalloc MipLevelLayout[ImageDescription.MaxLevels];
        if (description.IsVolume && description.TileMode != GuestTileMode.Linear)
        {
            var surfaceDescription = new TiledSurfaceDescription(
                description.GuestFormat, description.TileMode, TileSurfaceDimension.Volume3D,
                description.Extent.Width, description.Extent.Height, description.Extent.Depth, description.Resources.Levels, 1);
            if (!TileGeometry.TryGetTiledTextureLayout(surfaceDescription, out var surface))
            {
                throw InvalidDescriptor(
                    $"The volume texture layout is not supported: format={(uint)description.GuestFormat} tile={(uint)description.TileMode} " +
                    $"extent={description.Extent.Width}x{description.Extent.Height}x{description.Extent.Depth} levels={description.Resources.Levels}.");
            }

            for (var level = 0; level < description.Resources.Levels; level++)
            {
                var mip = surface.Mips[level];
                layouts[level] = new MipLevelLayout { Offset = mip.Offset, Size = mip.Size, Pitch = mip.PaddedWidth, Height = mip.PaddedHeight };
            }

            description.MipLayout.SetPrefix(layouts[..(int)description.Resources.Levels]);
            return;
        }

        var (spans, padded) = MipLayoutScratch.Rent();
        TileGeometry.TryGetTextureSize(
            description.GuestFormat, description.Extent.Width, description.Extent.Height, description.Resources.Levels, description.TileMode,
            out _, spans, padded);
        var hasBlock = TileGeometry.TryGetTextureBlockLayout(description.GuestFormat, description.TileMode, false, out var block);
        for (var level = 0; level < description.Resources.Levels; level++)
        {
            var span = spans[level];
            var offset = span.SourceSize != 0 ? span.SourceOffset : span.Offset;
            ulong size = span.SourceSize != 0 ? span.SourceSize : span.Size;
            size *= description.IsVolume ? Math.Max(description.Extent.Depth >> level, 1) : description.Resources.Layers;
            var tailOffset = 0u;
            if ((span.X | span.Y) != 0 && hasBlock && !TileGeometry.TryGetBlockOffset(block.Block, span.X, span.Y, 0, out tailOffset))
            {
                tailOffset = 0;
            }

            layouts[level] = new MipLevelLayout
            {
                Offset = offset,
                Size = size,
                Pitch = padded[level].Width != 0 ? padded[level].Width : Math.Max(description.Pitch >> level, 1),
                Height = padded[level].Height != 0 ? padded[level].Height : Math.Max(description.Extent.Height >> level, 1),
                TailOffset = tailOffset,
            };
        }
        description.MipLayout.SetPrefix(layouts[..(int)description.Resources.Levels]);
    }

    // The view follows the compiled module: a volume, a layer window to the last layer, or one layer.
    private static ImageViewDescription TextureView(
        in TextureDescriptorWords descriptor, in ShaderImageShape shape, GpuFormat format, bool shaderConversion, uint viewLevels, uint imageLayers,
        ulong shaderHash, int imageIndex, uint firstLevel)
    {
        // The image's levels count from its first resident guest level.
        var baseLevel = Math.Max(descriptor.BaseLevel, firstLevel) - firstLevel;
        var mapping = shape.Storage || shaderConversion ? default :
            ViewFormatRules.ComponentMapping(DestinationSwizzle(descriptor), GuestPixelFormats.HostComponentOrder(descriptor.Format));
        var usage = shape.Storage ? GpuImageUsage.StorageBit : GpuImageUsage.SampledBit;
        if (shape.Volume)
        {
            return WithMinLod(new ImageViewDescription(format, GpuImageViewType.Type3D, GpuImageAspect.ColorBit, baseLevel, viewLevels, 0, 1, mapping, usage), descriptor, shape, firstLevel);
        }

        var baseLayer = descriptor.BaseArray;
        if (baseLayer >= imageLayers)
        {
            var words = new uint[8];
            for (var index = 0; index < words.Length; index++) words[index] = descriptor[index];
            throw InvalidDescriptor($"The texture base layer is outside the image: baseLayer={baseLayer} layers={imageLayers} address=0x{descriptor.BaseAddress:X16}. " +
                $"shaderHash=0x{shaderHash:X16} image={imageIndex} type={descriptor.Type} depth={descriptor.Depth} " +
                $"shape={shape} words={string.Join(',', words.Select(word => word.ToString("X8")))}");
        }

        var layerCount = shape.Arrayed ? imageLayers - baseLayer : 1;
        var type = shape.OneDimensional
            ? shape.Arrayed ? GpuImageViewType.Type1DArray : GpuImageViewType.Type1D
            : shape.Arrayed ? GpuImageViewType.Type2DArray : GpuImageViewType.Type2D;
        return WithMinLod(new ImageViewDescription(format, type, GpuImageAspect.ColorBit, baseLevel, viewLevels, baseLayer, layerCount, mapping, usage), descriptor, shape, firstLevel);
    }

    // Set by a backend whose image cache understands ImageDescription.FirstLevel (an image of the
    // resident levels only, WithWholeMipChain): Vulkan, and Metal unless SHARPEMU_METAL_V2_PARTIAL_MIP_CHAINS=0
    // (MetalImageCache.ResidentLevels takes the request as its whole chain and holds the texture from its level).
    // Requests cached under the other setting describe other images: a change drops every thread's cache at its next
    // lookup (_textureCacheSetting).
    public static bool PartialMipChains
    {
        get => _partialMipChains;
        set
        {
            if (_partialMipChains != value)
            {
                _partialMipChains = value;
                Interlocked.Increment(ref _partialMipChainsSetting);
            }
        }
    }

    private static volatile bool _partialMipChains;
    private static int _partialMipChainsSetting;
    [ThreadStatic]
    private static int _textureCacheSetting;

    // MIN_LOD (4.8 fixed point, absolute mip levels) keeps sampling off mips a streamed texture has not
    // loaded yet; ignoring it sampled the unloaded mip 0 of Astro Bot's stadium sky and bloom spread its
    // garbage HDR values over the screen. Storage views address levels explicitly and are not clamped.
    private static ImageViewDescription WithMinLod(ImageViewDescription view, in TextureDescriptorWords descriptor, in ShaderImageShape shape, uint firstLevel)
    {
        // The view's levels are host levels, which start at the image's first guest level.
        var minLod = descriptor.MinLod / 256f - firstLevel;
        if (shape.Storage || minLod <= view.BaseLevel)
        {
            return view;
        }

        return view with { MinLod = Math.Min(minLod, view.BaseLevel + view.LevelCount - 1) };
    }

    // The same texture as an image of the whole guest mip chain, viewed from the descriptor's base
    // level: the request a texture gets when its larger mips are mapped or another image holds them.
    public static ImageRequest WithWholeMipChain(in ImageRequest request)
    {
        var firstLevel = request.Description.FirstLevel;
        if (firstLevel == 0)
        {
            return request;
        }

        var whole = request;
        whole.Description.Resources = new SubresourceCount(request.Description.Resources.Levels + firstLevel, request.Description.Resources.Layers);
        whole.Description.FirstLevel = 0;
        whole.View = RebaseView(request.View, firstLevel);
        return whole;
    }

    // A view of an image whose first level is `levels` guest levels lower than the view was built for.
    public static ImageViewDescription RebaseView(in ImageViewDescription view, uint levels) =>
        levels == 0 ? view : view with
        {
            BaseLevel = view.BaseLevel + levels,
            MinLod = view.MinLod == 0 ? 0 : view.MinLod + levels,
        };

    public static uint DestinationSwizzle(in TextureDescriptorWords descriptor) =>
        ViewFormatRules.PackDestinationSelect(descriptor.DestinationSelectX, descriptor.DestinationSelectY, descriptor.DestinationSelectZ, descriptor.DestinationSelectW);

    // Cube maps become two-dimensional arrays; the multisample kinds keep their own type.
    private static GuestImageType TextureType(GuestImageType type) => type == GuestImageType.Cube ? GuestImageType.Color2DArray : type;

    private static GuestImageType TextureBaseType(GuestImageType type) => type switch
    {
        GuestImageType.Color1DArray => GuestImageType.Color1D,
        GuestImageType.Color2DArray or GuestImageType.Color2DMsaa or GuestImageType.Color2DMsaaArray => GuestImageType.Color2D,
        _ => type,
    };

    private static bool IsMultisampledTexture(GuestImageType type) => type is GuestImageType.Color2DMsaa or GuestImageType.Color2DMsaaArray;

    private readonly record struct TextureKey(uint W0, uint W1, uint W2, uint W3, uint W4, uint W5, uint W6, uint W7, ShaderImageShape Shape);

    private const int TextureCacheLimit = 8192;
    // Null-binding warnings: one line per distinct shader, image slot and descriptor, with no total cap. TryAdd on a
    // concurrent dictionary keeps the repeat check cheap.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong Hash, int Image, int Case, TextureKey Words), byte> _nullTextureWarnings = new();

    private static bool FirstNullTextureWarning(ulong shaderHash, int imageIndex, int warningCase, ReadOnlySpan<uint> words)
    {
        var key = new TextureKey(words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7], default);
        return _nullTextureWarnings.TryAdd((shaderHash, imageIndex, warningCase, key), 0);
    }

    // Every texture binding of every draw resolves its T# here, and the tiled layout math
    // allocates several arrays each time; the result depends only on the words and shape
    // and is a pure value, so it is memoised per thread.
    [ThreadStatic]
    private static Dictionary<TextureKey, TextureRequestResolution>? _textureCache;

    // Builds the request for a sampled or storage texture; the words are the eight T# dwords.
    public static TextureRequestResolution Texture(ReadOnlySpan<uint> words, in ShaderImageShape shape,
        ulong shaderHash = 0, int imageIndex = -1)
    {
        Span<uint> key = stackalloc uint[8];
        words[..Math.Min(words.Length, 8)].CopyTo(key);
        var cacheKey = new TextureKey(key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7], shape);
        var setting = Volatile.Read(ref _partialMipChainsSetting);
        if (_textureCacheSetting != setting)
        {
            _textureCache = null;
            _textureCacheSetting = setting;
        }

        var cache = _textureCache ??= new Dictionary<TextureKey, TextureRequestResolution>();
        if (cache.TryGetValue(cacheKey, out var cached))
        {
            return cached;
        }

        var resolution = BuildTexture(key, shape, shaderHash, imageIndex);
        // The image cache stops on such a request (ImageDescription.Validate); name the shader, the slot and the words
        // here, where they are known (Demon's Souls r44: DCC metadata at 0x3F8000002000, float bits read as a T#).
        if (resolution.Request.Description.Metadata is { Kind: MetadataKind.Dcc } metadata &&
            (metadata.Range.Address == 0 || metadata.Range.Address >= TrackerLayout.SpaceBytes))
        {
            Console.Error.WriteLine(
                $"[GPU][IMAGE] texture with invalid DCC metadata: shaderHash=0x{shaderHash:X16} image={imageIndex} " +
                $"metadata=0x{metadata.Range.Address:X16} words={string.Join(",", key.ToArray().Select(word => word.ToString("X8")))}.");
        }

        if (cache.Count >= TextureCacheLimit)
        {
            cache.Clear();
        }

        cache[cacheKey] = resolution;
        return resolution;
    }

    // IMG_FORMAT values RDNA2 leaves undefined, and INVALID, which reads as zero. Words that hold other data (a float in
    // the format's place) usually land here. A format the hardware has but the host does not is not one of them.
    private static bool HasNoHardwareFormat(GuestPixelFormat format) => (uint)format is 0 or (>= 78 and <= 127) or >= 286;

    private static TextureRequestResolution BuildTexture(ReadOnlySpan<uint> words, in ShaderImageShape shape,
        ulong shaderHash, int imageIndex)
    {
        Span<uint> padded = stackalloc uint[8];
        words[..Math.Min(words.Length, 8)].CopyTo(padded);
        var descriptor = new TextureDescriptorWords(padded);
        if (ImageClearTrace.Enabled && descriptor.Type == GuestImageType.Color3D)
            ImageClearTrace.Write($"volume-descriptor address=0x{descriptor.BaseAddress:X16} words={Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes(padded))}");
        var storage = shape.Storage;
        if (descriptor.BaseAddress == 0)
        {
            return NullTextureResolution(shape);
        }

        var address = descriptor.BaseAddress;
        var width = descriptor.Width + 1;
        var height = descriptor.Height + 1;
        var baseLevel = descriptor.BaseLevel;
        var lastLevel = descriptor.LastLevel;
        var type = TextureType(descriptor.Type);
        // A 1D T# has no height: the hardware ignores the field, and games leave stale bits in it (Horizon Zero Dawn
        // binds a 1D array T# reading 2352 rows for a texture its shader never samples).
        if (type is GuestImageType.Color1D or GuestImageType.Color1DArray)
            height = 1;
        // The hardware addresses a texture by its T#'s type whatever dimension the instruction names: a 2D instruction
        // reads a 1D texture's single row, and a 1D instruction reads a 2D texture one texel high. A Vulkan view needs an
        // image of its own dimension, so a linear one-row texture is made in the dimension the shader reads it by.
        if (height == 1 && descriptor.TileMode == GuestTileMode.Linear &&
            !shape.Storage && !shape.Volume && !shape.Cube && !shape.Multisampled)
        {
            type = (type, shape.OneDimensional) switch
            {
                (GuestImageType.Color1D, false) => GuestImageType.Color2D,
                (GuestImageType.Color1DArray, false) => GuestImageType.Color2DArray,
                (GuestImageType.Color2D, true) => GuestImageType.Color1D,
                (GuestImageType.Color2DArray, true) => GuestImageType.Color1DArray,
                _ => type,
            };
        }
        var multisampled = IsMultisampledTexture(type);
        var maxMip = shape.R128 ? lastLevel : descriptor.MaxMip;
        // Levels past the chain's 1x1 level are dropped: they are the last ones in guest memory,
        // so the rest keep their offsets, and no host texture can hold them (Beast of
        // Reincarnation: a 32x32 texture with 8 levels aborted Metal's descriptor validation).
        var guestLevels = maxMip + 1;
        var levels = multisampled ? 1 : Math.Min(guestLevels,
            ImageDescription.FullChainLevels(width, height, type == GuestImageType.Color3D ? descriptor.Depth + 1 : 1));
        var dynamicStorage = storage && shape.DynamicMip;
        var viewLastLevel = !multisampled && !dynamicStorage ? Math.Min(lastLevel, maxMip) : lastLevel;
        if (!multisampled && viewLastLevel < guestLevels)
        {
            viewLastLevel = Math.Min(viewLastLevel, levels - 1);
        }
        var tile = descriptor.TileMode;
        address = ImageDescription.SplitPipeBankXor(tile, address, out var pipeBankXor);
        var depthTile = tile == GuestTileMode.Depth;
        var msaaTile = depthTile || tile == GuestTileMode.RenderTarget;
        var msaaArray = type == GuestImageType.Color2DMsaaArray;
     
        if (!multisampled && baseLevel >= levels)
        {
            return NullTextureResolution(shape);
        }

        if ((!multisampled && (baseLevel > viewLastLevel || viewLastLevel >= levels)) ||
            (multisampled &&
             (baseLevel != 0 || lastLevel == 0 || lastLevel > 3 || maxMip != lastLevel || !msaaTile || (descriptor.MsaaDepth && !depthTile) ||
              (!msaaArray && (descriptor.Depth != 0 || descriptor.BaseArray != 0)))))
        {
            throw InvalidDescriptor(
                $"The texture mip view is not supported: address=0x{address:X16} type={(uint)type} baseLevel={baseLevel} lastLevel={lastLevel} maxMip={maxMip} " +
                $"levels={levels} tile={(uint)tile} depth={descriptor.Depth} baseArray={descriptor.BaseArray} msaaDepth={descriptor.MsaaDepth} storage={storage}.");
        }

        var samples = multisampled ? 1u << (int)lastLevel : 1u;
        var viewLevels = multisampled ? 1 : viewLastLevel - baseLevel + 1;
        var depth = descriptor.Depth + 1;
        var format = descriptor.Format;
        // An FMASK with one fragment maps every sample to fragment 0, which is what a null texture reads: the host keeps
        // multisampled color uncompressed and has no FMASK surface to bind.
        if (format is GuestPixelFormat.Fmask8S2F1 or GuestPixelFormat.Fmask8S4F1 or GuestPixelFormat.Fmask8S8F1 or
            GuestPixelFormat.Fmask16S16F1)
        {
            if (SharpEmu.HLE.BranchPathCounters.Enabled)
                SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.NullFmaskOneFragment);
            return NullTextureResolution(shape);
        }
        if (HasNoHardwareFormat(format))
        {
            throw InvalidDescriptor($"The texture format does not exist: address=0x{address:X16} format={(uint)format}.");
        }

        // One the console has: the caller that lets a slot bind as null logs the words and this reason, so the missing
        // picture has a name.
        if (GuestPixelFormats.HostFormat(GuestPixelFormats.RemapTextureFormat(format)) == GpuFormat.Undefined)
        {
            throw InvalidDescriptor($"The guest texture format has no host format: format={(uint)format}.");
        }

        var surfaceFormat = GuestSurfaceFormats.SurfaceFormat(format);
        var shaderConversion = surfaceFormat.ConversionFormat != GuestPixelFormat.Invalid;
        var volume = type == GuestImageType.Color3D;
        var layered = type is GuestImageType.Color1DArray or GuestImageType.Color2DArray or GuestImageType.Color2DMsaaArray;
        var imageLayers = layered ? depth : 1;
        // Cube image_load/store can address a face subset. Our 2D-array views need
        // valid slice bounds, not the six-face alignment required by native cube views.
        if (shape.Cube &&
            (volume || multisampled || width != height || descriptor.BaseArray > descriptor.Depth))
        {
            throw InvalidDescriptor(
                $"The cubemap view is invalid: address=0x{address:X16} extent={width}x{height} layers={imageLayers} baseArray={descriptor.BaseArray} samples={samples} " +
                $"type={descriptor.Type} shape={shape} shaderHash=0x{shaderHash:X16} image={imageIndex} words={Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes(padded))}.");
        }
        uint pitch;
        TileSizeAndAlignment size;
        if (multisampled)
        {
            var bytes = GuestPixelFormats.BytesPerElement(format);
            pitch = depthTile ? TileGeometry.DepthPitch(width, bytes, lastLevel) : TileGeometry.RenderTargetPitch(width, bytes, lastLevel);
            if (pitch == 0 || !TileGeometry.TryGetRenderTargetSize(width, height, pitch, bytes, out size, lastLevel) || size.Size > uint.MaxValue / imageLayers)
            {
                throw InvalidDescriptor(
                    $"The multisample texture layout is not supported: address=0x{address:X16} extent={width}x{height} bytes={bytes} pitch={pitch} samplesLog2={lastLevel} layers={imageLayers}.");
            }

            size = new TileSizeAndAlignment(size.Size * imageLayers, size.Align);
        }
        else
        {
            // The hardware has no swizzle for this format (a depth swizzle of a block-compressed format): the T# describes
            // no texture, and a shader that sampled it would fault on the console too. Games leave such words in slots
            // their shaders skip (Horizon Zero Dawn 0x1A6BA386452A2E45), so it binds as null.
            if (!volume && tile != GuestTileMode.Linear && !TileGeometry.TryGetTextureBlockLayout(format, tile, false, out _))
            {
                if (FirstNullTextureWarning(shaderHash, imageIndex, 0, padded))
                {
                    Console.Error.WriteLine(
                        $"[GPU][WARN] Texture descriptor with no hardware layout binds as null: hash=0x{shaderHash:X16} image={imageIndex} " +
                        $"address=0x{address:X} type={type} format={format} extent={width}x{height} tile={tile} " +
                        $"words={string.Join(",", padded.ToArray().Select(word => word.ToString("X8")))}");
                }

                if (SharpEmu.HLE.BranchPathCounters.Enabled)
                    SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.NullNoHardwareLayout);
                return NullTextureResolution(shape);
            }

            pitch = TileGeometry.TexturePitch(format, width, tile);
            size = TileGeometry.TextureTotalSize(format, width, height, volume ? depth : imageLayers, levels, tile, volume);
        }

        // A T# encodes its byte address in 256-byte units. The layout alignment describes a new surface
        // allocation, not an addressed view inside one, and tiled offsets are relative to this base
        // (from sharpemu/sharpemu#1097).
        if (size.Size == 0 || size.Align == 0 || (address & 0xFFUL) != 0)
        {
            throw InvalidDescriptor(
                $"The texture footprint or alignment is invalid: address=0x{address:X16} size=0x{size.Size:X} align=0x{size.Align:X} format={(uint)format} tile={(uint)tile}.");
        }

        var pixelFormat = surfaceFormat.HostFormat;
        // Comparison sampling needs a depth image, even when no depth target created it.
        if (shape.DepthCompare && DepthFormatRule.FindByGuestFormat(format) is { } depthFormat)
        {
            pixelFormat = depthFormat.DepthAttachmentFormat;
        }
        // Atomic storage images are declared as UINT, including float atomics, and a raw 32-bit
        // sint store is compiled as uint; other sint storage keeps its *_SINT view. A 64-bit atomic
        // keeps its 32_32_UINT texels whole: MSL types it ulong over RG32Uint.
        var rawSint32 = format == GuestPixelFormat.Bits32SInt && shape.NumericClass != TextureNumericClass.Sint;
        var storageViewFormat = storage && shape.Atomic64
            ? shape.NativeInt64Atomics ? GpuFormat.R64Uint : GpuFormat.R32G32Uint
            : storage && (shape.Atomic || rawSint32) ? GpuFormat.R32Uint
            : storage && shape.NumericClass == TextureNumericClass.Uint && UnsignedOfSigned(pixelFormat) is var unsigned and not GpuFormat.Undefined
                ? unsigned
            : storage && shape.NumericClass == TextureNumericClass.Uint && GuestImageFormat.IsPacked16Unorm((uint)format)
                ? GpuFormat.R16Uint
                : ViewFormatRules.SrgbStorageFormat(pixelFormat);
        var viewFormat = storage && storageViewFormat != GpuFormat.Undefined ? storageViewFormat : pixelFormat;
        var blockBytes = GuestPixelFormats.BlockCompressedBytes(format);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, size.Size);
        description.PixelFormat = pixelFormat;
        description.GuestFormat = format;
        description.Type = TextureBaseType(type);
        description.Extent = new GpuExtent3D(width, height, volume ? depth : 1);
        description.Resources = new SubresourceCount(levels, imageLayers);
        description.Pitch = pitch;
        description.BytesPerBlock = blockBytes != 0 ? blockBytes : GuestPixelFormats.BytesPerElement(format);
        description.Samples = samples;
        description.TileMode = tile;
        description.PipeBankXor = pipeBankXor;
        if (!shape.R128 && words.Length >= 8 && descriptor.MetadataCompress &&
            tile != GuestTileMode.Depth && !description.IsDepth)
        {
            _ = TileGeometry.TryGetDccSize(
                width, height, volume ? depth : imageLayers, description.BytesPerBlock, levels, tile,
                out var metadataSize, (uint)System.Numerics.BitOperations.TrailingZeroCount(samples));
            description.Metadata.Kind = MetadataKind.Dcc;
            description.Metadata.Range = new GuestSpan(descriptor.MetadataAddress << 8, metadataSize.Size);
            description.Metadata.DccAlphaMsb = descriptor.DccAlphaMsb;
        }

        if (samples > 1)
        {
            description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size.Size, Pitch = pitch, Height = height };
        }
        else
        {
            PopulateTextureMipLayout(ref description);
        }

        // A sampled texture whose descriptor starts past mip 0 never reads the levels before it, and a
        // streamed texture has not even mapped them: the request holds only the levels from there.
        // The image cache returns it to the whole chain when that memory is mapped, so a texture view
        // of a lower mip of a rendered or fully loaded chain stays the same image (WithWholeMipChain).
        // Only a backend whose image cache sizes images by ImageDescription.FirstLevel takes the
        // resident levels alone (PartialMipChains); the others keep the whole chain, as before.
        // A streamed texture also keeps BASE_LEVEL at 0 and raises MIN_LOD: the hardware never samples below
        // floor(MIN_LOD), and the levels under it are not mapped (Horizon Zero Dawn). The view keeps one level at least.
        var firstLevel = 0u;
        if (PartialMipChains && !storage && !volume && samples == 1 && description.Metadata.Kind == MetadataKind.None &&
            !description.IsDepth)
        {
            firstLevel = Math.Max(baseLevel, descriptor.MinLod / 256);
            firstLevel = Math.Min(firstLevel, Math.Min(viewLastLevel, levels - 1));
            if (firstLevel > baseLevel)
            {
                if (SharpEmu.HLE.BranchPathCounters.Enabled)
                    SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.MinLodFirstLevel);
                viewLevels = viewLastLevel - firstLevel + 1;
            }
        }
        if (firstLevel != 0)
        {
            description.FirstLevel = firstLevel;
            description.Resources = new SubresourceCount(levels - firstLevel, imageLayers);
        }

        var view = TextureView(descriptor, shape, viewFormat, shaderConversion, viewLevels, description.Resources.Layers,
            shaderHash, imageIndex, firstLevel);
        if (NativeColorClearMetadata && !shape.R128 && descriptor.MetadataCompress && !description.IsDepth && !shaderConversion &&
            tile == GuestTileMode.RenderTarget && levels == 1 && samples == 1 &&
            type is GuestImageType.Color2D or GuestImageType.Color2DArray or GuestImageType.Color3D &&
            NativeColorClear.TryDecode(0x40, pixelFormat, !descriptor.DccAlphaOnMostSignificantBits, out _))
        {
            var clearMetadataAddress = descriptor.MetadataAddress << 8;
            var sliceSize = NativeColorClear.SliceSize(width, height, description.BytesPerBlock);
            var metadataSize = sliceSize * description.TransferLayers;
            if (clearMetadataAddress != 0 && (clearMetadataAddress & 4095) == 0 && sliceSize != 0 &&
                metadataSize <= ulong.MaxValue - clearMetadataAddress)
            {
                description.Metadata.Kind = MetadataKind.Dcc;
                description.Metadata.Range = new GuestSpan(clearMetadataAddress, metadataSize);
                description.Metadata.NativeColorClear = true;
                description.Metadata.ColorAlphaOnLeastSignificantBits = !descriptor.DccAlphaOnMostSignificantBits;
                description.Metadata.ColorMetadataBaseLayer = volume ? 0 : view.BaseLayer;
            }
        }
        // A T# whose texels lie outside guest GPU memory cannot name a texture the game wrote: it is a table entry the
        // shader loads but does not sample on this draw (stale or never initialized). It binds as null, as a T# with a
        // zero address does, instead of stopping on the image store's range check.
        if (!description.Data.IsValid ||
            (description.HasStencil && !description.Stencil.IsValid) ||
            (description.Metadata.Kind != MetadataKind.None && !description.Metadata.Range.IsValid))
        {
            if (SharpEmu.HLE.BranchPathCounters.Enabled)
                SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.NullOutsideGpuMemory);
            if (FirstNullTextureWarning(shaderHash, imageIndex, 1, padded))
            {
                Console.Error.WriteLine(
                    $"[GPU][WARN] Texture descriptor outside guest GPU memory binds as null: hash=0x{shaderHash:X16} image={imageIndex} " +
                    $"address=0x{description.Data.Address:X} size=0x{description.Data.Size:X} type={type} format={description.GuestFormat} " +
                    $"extent={width}x{height} tile={tile} words={string.Join(",", padded.ToArray().Select(word => word.ToString("X8")))}");
            }

            return NullTextureResolution(shape);
        }

        var request = new ImageRequest(description, view, storage ? ImageRole.StorageImage : ImageRole.Texture);
        if (tile == GuestTileMode.Depth && !shape.R128 && words.Length >= 8 && descriptor.MetadataCompress)
        {
            var htile = descriptor.MetadataAddress << 8;
            if (storage) request.StorageHtileAddress = htile;
            else request.TextureHtileAddress = htile;
        }

        if (ImageClearTrace.Enabled && volume)
        {
            request.TraceTextureMetadataAddress = descriptor.MetadataAddress << 8;
            request.TraceMetadataCompress = descriptor.MetadataCompress;
            request.TraceWriteCompress = descriptor.WriteCompress;
            request.TraceTextureDescriptor = string.Join(",", ((ReadOnlySpan<uint>)descriptor.Fields).ToArray().Select(word => word.ToString("X8")));
        }
        // Metal runs a texture atomic only on a texture created for it, never on a view of
        // another format, so a 64-bit atomic asks for an RG32Uint image of its own.
        return new TextureRequestResolution(request, shaderConversion || shape.Atomic64, pixelFormat, DestinationSwizzle(descriptor));
    }

    // After the lookup: a stencil association redirects to its depth owner; the view rules run
    // on the owner. The found image is passed in as its description plus depth owner rather than
    // as a cache handle, so the view rules stay in the shared engine while the image cache that
    // resolved the handle stays in the graphics backend.
    public static ResourceSlotIdentifier ValidateTextureOwner(
        in ImageDescription description,
        ResourceSlotIdentifier depthOwner,
        ResourceSlotIdentifier imageIdentifier,
        in TextureRequestResolution resolution)
    {
        if (depthOwner.IsValid)
        {
            return depthOwner;
        }

        var storage = resolution.Request.Role == ImageRole.StorageImage;
        if (description.IsDepth)
        {
            if (storage)
            {
                throw GpuFatal.Fatal($"A depth target cannot be bound as a storage image: address=0x{description.Data.Address:X16}.");
            }

            _ = ViewFormatRules.SelectSampledDepthView(description.PixelFormat, resolution.ViewFormat, resolution.Swizzle);
        }
        else if (storage)
        {
            ViewFormatRules.ValidateStorageColorView(description.PixelFormat, resolution.Request.View.Format, resolution.Swizzle);
        }
        else
        {
            _ = ViewFormatRules.SelectSampledColorView(description.PixelFormat, resolution.ViewFormat, resolution.Swizzle);
        }

        return imageIdentifier;
    }
}
