// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The HTile words of one rendered depth slice (MetalImageCache.Htile.cs): the depth (and stencil) plane is copied linear into
/// staging, then one thread per 8x8 tile writes the dword the DB would have left, into guest memory. A port of upstream's
/// TilerShaders.CreateHtileGeneration: the same min/max Z, ZMask and stencil state, the same in-block swizzle
/// (HtileAddressing), the same float rounding (precise division, floor for the minimum and ceil for the maximum). A
/// multisampled texture has no copy to a buffer: its tiles are read from the texture itself, every sample of them.
/// </summary>
internal sealed partial class MetalImageTransfer
{
    private const string HtileKernel = "sharpemu_htile_generate";
    private const string HtileSamplesKernel = "sharpemu_htile_generate_samples";
    private const string HtileSamplesStencilKernel = "sharpemu_htile_generate_samples_stencil";

    // The 16-bit guest depth a float texture holds (MetalHtileDepthEncoding.Float32AsUnorm16) is what the narrowing
    // writeback stores (MetalTilerShaders.CreateConversionLibrary narrow: sharpemu_norm_encode(raw, 16, false)).
    private static readonly string HtileSource = """
        #include <metal_stdlib>
        using namespace metal;

        """ + SharpEmu.ShaderCompiler.Metal.Gen5MslTranslator.NormalizedConversionPrelude + "\n" + """
        struct sharpemu_htile_args
        {
            uint width;
            uint height;
            uint slice;
            uint stencil_offset;
            uint clear_depth;
            uint clear_stencil;
            uint clear_quantized;
            uint encoding;
            uint stencil;
            uint samples;
        };

        // The words a pixel's depth and stencil are stored as, from the planes copied linear.
        struct sharpemu_htile_planes
        {
            device const uint* source;
            uint width;
            uint stencil_offset;
            uint encoding;

            uint depth_word(uint2 pixel, uint) const
            {
                const uint texel = pixel.y * width + pixel.x;
                if (encoding != 0u)
                {
                    return source[texel];
                }

                const uint address = texel * 2u;
                return (source[address >> 2] >> ((address & 2u) * 8u)) & 0xFFFFu;
            }

            uint stencil_value(uint2 pixel, uint) const
            {
                const uint address = stencil_offset + pixel.y * width + pixel.x;
                return (source[address >> 2] >> ((address & 3u) * 8u)) & 0xFFu;
            }
        };

        // The same from a multisampled texture.
        struct sharpemu_htile_samples
        {
            depth2d_ms<float> depth;
            texture2d_ms<uint> stencil;
            uint encoding;

            uint depth_word(uint2 pixel, uint sample) const
            {
                const float value = depth.read(pixel, sample);
                return encoding == 0u ? uint(rint(value * 65535.0f)) : as_type<uint>(value);
            }

            uint stencil_value(uint2 pixel, uint sample) const { return stencil.read(pixel, sample).r; }
        };

        static inline float sharpemu_htile_normalize(uint key, uint encoding)
        {
            return encoding == 2u ? as_type<float>(key) : precise::divide(float(key), 65535.0f);
        }

        template <typename Source>
        static inline void sharpemu_htile_tile(Source source, device uint* htile, constant sharpemu_htile_args& args, uint2 tile)
        {
            const uint left = tile.x << 3;
            const uint top = tile.y << 3;
            if (left >= args.width || top >= args.height)
            {
                return;
            }

            const uint lastX = args.width - 1u;
            const uint lastY = args.height - 1u;
            uint minimum = 0xFFFFFFFFu;
            uint maximum = 0u;
            uint depthDifference = 0u;
            uint stencilDifference = 0u;
            // A pixel past the extent reads the last one inside it.
            for (uint index = 0u; index < 64u; index++)
            {
                const uint2 pixel = uint2(min(left + (index & 7u), lastX), min(top + (index >> 3), lastY));
                for (uint sample = 0u; sample < args.samples; sample++)
                {
                    const uint word = source.depth_word(pixel, sample);
                    // A float texture holding a 16-bit guest depth: the key is the code the guest's memory holds.
                    // Non-negative floats order as their bits; the range clamps to [0, 1].
                    const uint key = args.encoding == 0u ? word
                        : args.encoding == 3u ? sharpemu_norm_encode(word, 16u, false)
                        : word > 0x7FFFFFFFu ? 0u : min(word, 0x3F800000u);
                    minimum = min(minimum, key);
                    maximum = max(maximum, key);
                    depthDifference |= (args.encoding == 3u ? key : word) ^ args.clear_depth;
                    if (args.stencil != 0u)
                    {
                        stencilDifference |= source.stencil_value(pixel, sample) ^ args.clear_stencil;
                    }
                }
            }

            const bool allClear = depthDifference == 0u;
            const uint zMask = allClear ? 0u : 0xFu;
            uint word;
            if (args.stencil != 0u)
            {
                // SR0 and SR1 unknown, the stencil memory state by whether any stencil moved off the clear, the Z range as radv's
                // initial value (all of it) once a pixel left the clear.
                const uint stencilMemory = stencilDifference == 0u ? 0u : 3u;
                const uint range = allClear ? (args.clear_quantized << 6) : 0xFFFFFu;
                word = zMask | 0xF0u | (stencilMemory << 8) | (range << 12);
            }
            else
            {
                const uint minimumQuantized = allClear ? args.clear_quantized
                    : min(uint(floor(sharpemu_htile_normalize(minimum, args.encoding) * 16383.0f)), 16383u);
                const uint maximumQuantized = allClear ? args.clear_quantized
                    : min(uint(ceil(sharpemu_htile_normalize(maximum, args.encoding) * 16383.0f)), 16383u);
                word = (maximumQuantized << 18) | (minimumQuantized << 4) | zMask;
            }

            const uint x = tile.x;
            const uint y = tile.y;
            const uint slice = args.slice;
            uint inBlock = ((x & 1u) << 2) | (((y >> 1) & 1u) << 3) | (((x >> 3) & 1u) << 4) | (((y >> 3) & 1u) << 5) |
                (((x >> 4) & 1u) << 6) | (((y >> 4) & 1u) << 7);
            inBlock |= (((x ^ y) & 1u) ^ ((slice >> 3) & 1u)) << 8;
            inBlock |= ((((x >> 1) ^ (y >> 1)) & 1u) ^ ((slice >> 2) & 1u)) << 9;
            inBlock |= ((((x >> 3) ^ (y >> 2)) & 1u) ^ ((slice >> 1) & 1u)) << 10;
            inBlock |= ((((x >> 2) ^ (y >> 3)) & 1u) ^ (slice & 1u)) << 11;
            inBlock |= (((x >> 5) & 1u) << 12) | (((y >> 5) & 1u) << 13) | (((x >> 6) & 1u) << 14);
            const uint pitchBlocks = (args.width + 1023u) >> 10;
            const uint block = (y >> 6) * pitchBlocks + (x >> 7);
            htile[(block * 32768u + inBlock) >> 2] = word;
        }

        kernel void sharpemu_htile_generate(
            device const uint* source [[buffer(0)]],
            device uint* htile [[buffer(1)]],
            constant sharpemu_htile_args& args [[buffer(2)]],
            uint2 tile [[thread_position_in_grid]])
        {
            sharpemu_htile_tile(sharpemu_htile_planes{ source, args.width, args.stencil_offset, args.encoding }, htile, args, tile);
        }

        kernel void sharpemu_htile_generate_samples(
            depth2d_ms<float> depth [[texture(0)]],
            device uint* htile [[buffer(1)]],
            constant sharpemu_htile_args& args [[buffer(2)]],
            uint2 tile [[thread_position_in_grid]])
        {
            sharpemu_htile_tile(sharpemu_htile_samples{ depth, texture2d_ms<uint>(), args.encoding }, htile, args, tile);
        }

        kernel void sharpemu_htile_generate_samples_stencil(
            depth2d_ms<float> depth [[texture(0)]],
            texture2d_ms<uint> stencil [[texture(1)]],
            device uint* htile [[buffer(1)]],
            constant sharpemu_htile_args& args [[buffer(2)]],
            uint2 tile [[thread_position_in_grid]])
        {
            sharpemu_htile_tile(sharpemu_htile_samples{ depth, stencil, args.encoding }, htile, args, tile);
        }
        """;

    [StructLayout(LayoutKind.Sequential)]
    private struct HtileArguments
    {
        public uint Width;
        public uint Height;
        public uint Slice;
        public uint StencilOffset;
        public uint ClearDepth;
        public uint ClearStencil;
        public uint ClearQuantized;
        public uint Encoding;
        public uint Stencil;
        public uint Samples;
    }

    private readonly Dictionary<string, nint> _htilePipelines = [];

    private nint HtilePipeline(nint device, string kernel)
    {
        if (_htilePipelines.TryGetValue(kernel, out var known))
        {
            return known;
        }

        var options = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        MetalNative.SetMslLanguageVersion(options);
        // The quantisation must round as upstream's does: no fast-math reassociation or approximate division.
        MetalNative.SendVoidBool(options, MetalNative.Selector("setFastMathEnabled:"), false);
        nint error = 0;
        var library = MetalCompilerService.Send(
            device, MetalNative.Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(HtileSource), options, ref error);
        MetalNative.SendVoid(options, MetalNative.Selector("release"));
        if (library == 0)
        {
            throw GpuFatal.Fatal($"The HTile generation kernel did not compile: {MetalNative.DescribeError(error)}.");
        }

        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(kernel));
        error = 0;
        var pipeline = function == 0 ? 0 : MetalCompilerService.Send(
            device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
        if (function != 0)
        {
            MetalNative.SendVoid(function, MetalNative.Selector("release"));
        }

        MetalNative.SendVoid(library, MetalNative.Selector("release"));
        if (pipeline == 0)
        {
            throw GpuFatal.Fatal($"The HTile generation pipeline did not build: {MetalNative.DescribeError(error)}.");
        }

        _htilePipelines[kernel] = pipeline;
        return pipeline;
    }

    public bool EncodeHtileGeneration(
        IMetalSubmissionContext context, nint depthTexture, in MetalHtileGeneration generation, MetalGuestRange destination)
    {
        if (depthTexture == 0 || !destination.IsValid || generation.Width == 0 || generation.Height == 0 ||
            (destination.Offset & 3) != 0)
        {
            return false;
        }

        if (generation.Samples > 1)
        {
            return EncodeSampledHtileGeneration(context, depthTexture, in generation, destination);
        }

        var texels = (ulong)generation.Width * generation.Height;
        var depthBytes = texels * generation.DepthBytes;
        var stencilOffset = (depthBytes + 255) & ~255UL;
        var size = generation.Stencil ? stencilOffset + texels : depthBytes;
        if (size > uint.MaxValue)
        {
            return false;
        }

        var staging = _tiler.Acquire(context, size);
        if (!staging.IsValid)
        {
            return false;
        }

        var extent = new MtlSize { Width = generation.Width, Height = generation.Height, Depth = 1 };
        var hasStencilPlane = MetalGuestFormats.HasStencilPlane((MtlPixelFormat)generation.PixelFormat);
        var blit = _tiler.BeginBlit(context);
        blit.CopyTextureToBuffer(
            depthTexture, generation.Slice, 0, default, extent,
            staging.Buffer, (nuint)staging.Offset, (nuint)(generation.Width * generation.DepthBytes), (nuint)depthBytes,
            (nuint)(hasStencilPlane ? MtlBlitOption.DepthFromDepthStencil : MtlBlitOption.None));
        if (generation.Stencil)
        {
            blit.CopyTextureToBuffer(
                depthTexture, generation.Slice, 0, default, extent,
                staging.Buffer, (nuint)(staging.Offset + stencilOffset), generation.Width, (nuint)texels,
                (nuint)MtlBlitOption.StencilFromDepthStencil);
        }

        MetalTiler.EndEncoding(context, blit);
        var encoder = _tiler.BeginCompute(context);
        encoder.SetComputePipelineState(HtilePipeline(context.Device, HtileKernel));
        encoder.SetBuffer(MetalStage.Compute, staging.Buffer, (nuint)staging.Offset, 0);
        DispatchHtileTiles(context, encoder, in generation, (uint)stencilOffset, destination);
        return true;
    }

    // Reads the samples through one-layer views of the texture; the command buffer keeps them for its work.
    private bool EncodeSampledHtileGeneration(
        IMetalSubmissionContext context, nint depthTexture, in MetalHtileGeneration generation, MetalGuestRange destination)
    {
        var info = MetalTileViews.Read(depthTexture);
        var hasStencilPlane = MetalGuestFormats.HasStencilPlane((MtlPixelFormat)generation.PixelFormat);
        if ((info.Usage & MtlTextureUsage.ShaderRead) == 0 ||
            (generation.Stencil && (!hasStencilPlane || (info.Usage & MtlTextureUsage.PixelFormatView) == 0)))
        {
            return false;
        }

        var slice = (nuint)generation.Slice;
        nint View(MtlPixelFormat format) => MetalV2Native.SendNewTextureView(
            depthTexture, SelNewTextureView, (nuint)format, (nuint)MtlTextureType.Type2DMultisample,
            new NsRange { Location = 0, Length = 1 }, new NsRange { Location = slice, Length = 1 });

        var depth = View(info.Format);
        var stencil = generation.Stencil ? View(MtlPixelFormat.X32Stencil8) : 0;
        try
        {
            if (depth == 0 || (generation.Stencil && stencil == 0))
            {
                return false;
            }

            var encoder = _tiler.BeginCompute(context);
            encoder.SetComputePipelineState(
                HtilePipeline(context.Device, generation.Stencil ? HtileSamplesStencilKernel : HtileSamplesKernel));
            encoder.SetTexture(MetalStage.Compute, depth, 0);
            if (stencil != 0)
            {
                encoder.SetTexture(MetalStage.Compute, stencil, 1);
            }

            DispatchHtileTiles(context, encoder, in generation, stencilOffset: 0, destination);
            return true;
        }
        finally
        {
            foreach (var view in (ReadOnlySpan<nint>)[depth, stencil])
            {
                if (view != 0)
                {
                    MetalNative.SendVoid(view, SelReleaseView);
                }
            }
        }
    }

    // One thread a tile; ends the encoder.
    private static unsafe void DispatchHtileTiles(
        IMetalSubmissionContext context, MetalEncoder encoder, in MetalHtileGeneration generation, uint stencilOffset, MetalGuestRange destination)
    {
        var arguments = new HtileArguments
        {
            Width = generation.Width,
            Height = generation.Height,
            Slice = generation.Slice,
            StencilOffset = stencilOffset,
            ClearDepth = generation.ClearDepthStored,
            ClearStencil = generation.ClearStencil,
            ClearQuantized = generation.ClearQuantized,
            Encoding = (uint)generation.Encoding,
            Stencil = generation.Stencil ? 1u : 0u,
            Samples = generation.Samples,
        };
        encoder.SetBuffer(MetalStage.Compute, destination.Buffer, (nuint)destination.Offset, 1);
        encoder.SetBytes(MetalStage.Compute, (nint)(&arguments), (nuint)sizeof(HtileArguments), 2);
        encoder.DispatchThreadgroups(
            new MtlSize { Width = (generation.Width + 63) / 64, Height = (generation.Height + 63) / 64, Depth = 1 },
            new MtlSize { Width = 8, Height = 8, Depth = 1 });
        MetalTiler.EndEncoding(context, encoder);
    }
}
