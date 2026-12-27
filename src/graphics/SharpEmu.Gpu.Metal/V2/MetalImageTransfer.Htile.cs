// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The HTile words of one rendered depth slice (MetalImageCache.Htile.cs): the depth (and stencil) plane is copied linear into
/// staging, then one thread per 8x8 tile writes the dword the DB would have left, into guest memory. A port of upstream's
/// TilerShaders.CreateHtileGeneration: the same min/max Z, ZMask and stencil state, the same in-block swizzle
/// (HtileAddressing), the same float rounding (precise division, floor for the minimum and ceil for the maximum).
/// </summary>
internal sealed partial class MetalImageTransfer
{
    private const string HtileKernel = "sharpemu_htile_generate";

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
        };

        static inline float sharpemu_htile_normalize(uint key, uint encoding)
        {
            return encoding == 2u ? as_type<float>(key) : precise::divide(float(key), 65535.0f);
        }

        kernel void sharpemu_htile_generate(
            device const uint* source [[buffer(0)]],
            device uint* htile [[buffer(1)]],
            constant sharpemu_htile_args& args [[buffer(2)]],
            uint2 tile [[thread_position_in_grid]])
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
                const uint pixelX = min(left + (index & 7u), lastX);
                const uint pixelY = min(top + (index >> 3), lastY);
                const uint texel = pixelY * args.width + pixelX;
                uint key;
                uint stored;
                if (args.encoding == 0u)
                {
                    const uint address = texel * 2u;
                    const uint word = source[address >> 2];
                    key = (word >> ((address & 2u) * 8u)) & 0xFFFFu;
                    stored = key;
                }
                else if (args.encoding == 3u)
                {
                    // A float texture holding a 16-bit guest depth: the key is the code the guest's memory holds.
                    key = sharpemu_norm_encode(source[texel], 16u, false);
                    stored = key;
                }
                else
                {
                    // Non-negative floats order as their bits; the range clamps to [0, 1].
                    const uint word = source[texel];
                    key = word > 0x7FFFFFFFu ? 0u : min(word, 0x3F800000u);
                    stored = word;
                }

                minimum = min(minimum, key);
                maximum = max(maximum, key);
                depthDifference |= stored ^ args.clear_depth;
                if (args.stencil != 0u)
                {
                    const uint address = args.stencil_offset + texel;
                    const uint word = source[address >> 2];
                    stencilDifference |= ((word >> ((address & 3u) * 8u)) & 0xFFu) ^ args.clear_stencil;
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
    }

    private static readonly nint SelHtileSetBuffer = MetalNative.Selector("setBuffer:offset:atIndex:");
    private static readonly nint SelHtileSetBytes = MetalNative.Selector("setBytes:length:atIndex:");
    private static readonly nint SelHtileSetPipeline = MetalNative.Selector("setComputePipelineState:");
    private static readonly nint SelHtileDispatch = MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:");
    private nint _htilePipeline;

    private nint HtilePipeline(nint device)
    {
        if (_htilePipeline != 0)
        {
            return _htilePipeline;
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

        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(HtileKernel));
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

        _htilePipeline = pipeline;
        return pipeline;
    }

    public unsafe bool EncodeHtileGeneration(
        IMetalSubmissionContext context, nint depthTexture, in MetalHtileGeneration generation, MetalGuestRange destination)
    {
        if (depthTexture == 0 || !destination.IsValid || generation.Width == 0 || generation.Height == 0 ||
            (destination.Offset & 3) != 0)
        {
            return false;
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
        MetalNative.SendCopyTextureToBufferOptions(blit, SelCopyTextureToBuffer,
            depthTexture, generation.Slice, 0, default, extent,
            staging.Buffer, (nuint)staging.Offset, (nuint)(generation.Width * generation.DepthBytes), (nuint)depthBytes,
            (nuint)(hasStencilPlane ? MtlBlitOption.DepthFromDepthStencil : MtlBlitOption.None));
        if (generation.Stencil)
        {
            MetalNative.SendCopyTextureToBufferOptions(blit, SelCopyTextureToBuffer,
                depthTexture, generation.Slice, 0, default, extent,
                staging.Buffer, (nuint)(staging.Offset + stencilOffset), generation.Width, (nuint)texels,
                (nuint)MtlBlitOption.StencilFromDepthStencil);
        }

        MetalTiler.EndEncoding(context, blit);
        var arguments = new HtileArguments
        {
            Width = generation.Width,
            Height = generation.Height,
            Slice = generation.Slice,
            StencilOffset = (uint)stencilOffset,
            ClearDepth = generation.ClearDepthStored,
            ClearStencil = generation.ClearStencil,
            ClearQuantized = generation.ClearQuantized,
            Encoding = (uint)generation.Encoding,
            Stencil = generation.Stencil ? 1u : 0u,
        };
        var encoder = _tiler.BeginCompute(context);
        MetalNative.SendVoid(encoder, SelHtileSetPipeline, HtilePipeline(context.Device));
        MetalNative.SendSetBuffer(encoder, SelHtileSetBuffer, staging.Buffer, (nuint)staging.Offset, 0);
        MetalNative.SendSetBuffer(encoder, SelHtileSetBuffer, destination.Buffer, (nuint)destination.Offset, 1);
        MetalNative.SendSetBytes(encoder, SelHtileSetBytes, (nint)(&arguments), (nuint)sizeof(HtileArguments), 2);
        MetalNative.SendDispatch(encoder, SelHtileDispatch,
            new MtlSize { Width = (generation.Width + 63) / 64, Height = (generation.Height + 63) / 64, Depth = 1 },
            new MtlSize { Width = 8, Height = 8, Depth = 1 });
        MetalTiler.EndEncoding(context, encoder);
        return true;
    }
}
