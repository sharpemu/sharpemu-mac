// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The copies around a mixed-sample pass (MetalRenderHost.MixedSampleColor) made inside it, in tile memory:
///
///   fill    a tile kernel before the first draw reads the real texel into every sample. A cleared attachment needs none.
///   settle  a tile kernel after the last draw gives every sample the value the pass leaves in the real texel: sample 0's, or
///           with more samples that count (RenderingState.CoverageSamples) the lowest of them whose bits differ from the real
///           texel. Where the samples agree they already hold it, so only edges read the real texel.
///   store   where Metal resolves the format (8-bit and 10-bit normalized colour), the resolve of equal samples is that value bit
///           for bit and writes the real texture; the pass then loads and stores the target once, as one without temporaries.
///           Integers, 32-bit floats and 16-bit normalized formats have no resolve, and the resolve of a NaN is 0, so for those
///           and for every float the samples are stored and one pass copies sample 0 of them all, without reading the targets.
///           They need no settling where sample 0 is the value.
///
/// As passes of their own the copies are two encoders a target, each behind the fence of the one before it, and a load, a
/// broadcast, a multisample load and store and a second load of memory traffic.
///
/// A pass that ends without a draw fills, settles, stores and copies nothing: its real textures already hold what it leaves.
///
/// A pass that is cut settles and stores, and the pass that goes on fills from the real texture, as with the copies: what is
/// carried over is the one-sample target, depth and any target that holds the pass's sample count itself. Where sample 0 is
/// the value the pass leaves the target in its temporary instead, and the next one goes on from there
/// (MetalRenderHost.MixedSampleKeep).
///
/// The temporaries keep their memory. Tiles go there when a pass has more geometry than the GPU's parameter buffer holds and
/// is rendered in parts; the real texture is written at the pass's end only, so settle still reads what fill read.
///
/// The rest keeps the copies: a GPU without tile kernels (they came with Apple4), a layered pass, a level larger than the pass's area, and a format with two encodings of one value
/// (signed normalized, shared exponent), whose untouched texels would change their bits.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private static readonly bool MixedColorInTilesDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_MIXED_COPIES") != "1";

    // Per host, so tests can drive both designs in one process.
    internal bool MixedColorInTiles { get; set; } = MixedColorInTilesDefault;

    private const nint GpuFamilyApple4 = 1004;
    private bool? _tileKernelsSupported;

    private bool TileKernelsSupported => _tileKernelsSupported ??=
        MetalNative.SendBool(_device, MetalNative.Selector("respondsToSelector:"), MetalNative.Selector("supportsFamily:")) &&
        MetalNative.SendBool(_device, MetalNative.Selector("supportsFamily:"), GpuFamilyApple4);

    // The attachments of the open pass whose copies are made in tile memory, those of them the pass does not clear, and those
    // whose temporary resolves into the real texture.
    private uint _mixedTiled;
    private uint _mixedTileFills;
    private uint _mixedTileResolves;

    // Not filled yet (no draw so far); and, once the pass ends that way, never drawn into.
    private bool _mixedTilesUndrawn;
    private readonly Dictionary<MixedTileKey, nint> _mixedTilePipelines = [];

    // Formats: the pass's colour formats, 16 bits an attachment. Attachments: those the kernel works on. Arrays: those of
    // them whose real texture is an array.
    private readonly record struct MixedTileKey(bool Settle, uint Samples, uint Coverage, uint Attachments, uint Arrays, UInt128 Formats);

    /// <summary>Attachments whose copies were made in tile memory since the last call (tests).</summary>
    internal long TakeMixedTiledAttachments() => Interlocked.Exchange(ref _mixedTiledAttachments, 0);

    private long _mixedTiledAttachments;

    private const string MixedTileFunction = "sharpemu_mixed_tile";
    private readonly Dictionary<UInt128, nint> _mixedStoredPipelines = [];

    private bool CopiesInTiles(int index) => (_mixedTiled & (1u << index)) != 0;

    private bool ResolvesTiles(int index) => (_mixedTileResolves & (1u << index)) != 0;

    private static bool ResolvesExactly(ulong format) => format is
        MtlFormat.R8Unorm or MtlFormat.R8UnormSrgb or MtlFormat.Rg8Unorm or MtlFormat.Rg8UnormSrgb or
        MtlFormat.Rgba8Unorm or MtlFormat.Rgba8UnormSrgb or MtlFormat.Bgra8Unorm or MtlFormat.Bgra8UnormSrgb or
        MtlFormat.Rgb10A2Unorm or MtlFormat.Bgr10A2Unorm;

    private static bool HasTwoEncodings(ulong format) => format is
        MtlFormat.R8Snorm or MtlFormat.Rg8Snorm or MtlFormat.Rgba8Snorm or
        MtlFormat.R16Snorm or MtlFormat.Rg16Snorm or MtlFormat.Rgba16Snorm or MtlFormat.Rgb9E5Float;

    // Copies the attachment in tile memory if it can; false leaves it to the copies.
    private bool TakeMixedColorTiles(int index, nint real, ulong format, uint level, uint layers, uint width, uint height, bool clears)
    {
        if (!MixedColorInTiles || !TileKernelsSupported || layers != 1 || HasTwoEncodings(format) ||
            Math.Max((uint)MetalV2Native.SendValue(real, SelTextureWidth) >> (int)level, 1u) != width ||
            Math.Max((uint)MetalV2Native.SendValue(real, SelTextureHeight) >> (int)level, 1u) != height)
        {
            return false;
        }

        var bit = 1u << index;
        _mixedTiled |= bit;
        _mixedTileFills |= clears ? 0 : bit;
        _mixedTileResolves |= ResolvesExactly(format) ? bit : 0;
        _mixedTilesUndrawn = true;
        return true;
    }

    // The attachment is the temporary already. A cleared one keeps its clear.
    private void AttachMixedColorTiles(nint slot, int index)
    {
        if ((_mixedTileFills & (1u << index)) != 0)
        {
            MetalV2Native.SendVoidValue(slot, SelSetLoadAction, Mtl.LoadActionDontCare);
        }
        else if ((_mixedContinued & (1u << index)) != 0)
        {
            // Holds the target already (MetalRenderHost.MixedSampleKeep).
            MetalV2Native.SendVoidValue(slot, SelSetLoadAction, Mtl.LoadActionLoad);
        }

        // Named at the end, when it is known whether anything was drawn.
        MetalV2Native.SendVoidValue(slot, SelSetStoreAction, Mtl.StoreActionUnknown);
        if (!ResolvesTiles(index))
        {
            return;
        }

        MetalNative.SendVoid(slot, SelSetResolveTexture, _mixedColorReal[index]);
        MetalV2Native.SendVoidValue(slot, SelSetResolveLevel, _mixedColorLevel[index]);
        MetalV2Native.SendVoidValue(slot, SelSetResolveSlice, _mixedColorSlice[index]);
    }

    /// <summary>Ahead of the pass's first draw.</summary>
    private void FillMixedColorTiles()
    {
        _mixedTilesUndrawn = false;
        if (EncoderOrdering == EncoderOrderingMode.Fence)
        {
            // The passes before this one wrote what the kernels read; the wait every pass makes holds its vertex stage only.
            _renderEncoder.WaitForFence(EncoderFence(), Mtl.RenderStageTile);
        }

        Interlocked.Add(ref _mixedTiledAttachments, System.Numerics.BitOperations.PopCount(_mixedTiled));
        if (_mixedTileFills != 0)
        {
            DispatchMixedColorTiles(settle: false, _mixedTileFills);
        }
    }

    /// <summary>Last in the pass's encoder.</summary>
    private void SettleMixedColorTiles()
    {
        if (_mixedTiled == 0)
        {
            return;
        }

        if (_mixedTilesUndrawn)
        {
            // Nothing to keep but what the pass loaded or cleared.
            _mixedKept &= ~_mixedTileFills;
        }

        var settles = _mixedColorCoverage == 1 ? _mixedTileResolves & _mixedWritten : _mixedWritten;
        if (!_mixedTilesUndrawn && settles != 0)
        {
            DispatchMixedColorTiles(settle: true, settles);
        }

        for (var index = 0; index < _mixedColorCount; index++)
        {
            if (CopiesInTiles(index))
            {
                var (keeps, resolves) = ((_mixedKept & (1u << index)) != 0, ResolvesTiles(index) && (_mixedWritten & (1u << index)) != 0);
                _renderEncoder.SetColorStoreAction(
                    _mixedTilesUndrawn ? (keeps ? Mtl.StoreActionStore : Mtl.StoreActionDontCare) :
                    !resolves ? Mtl.StoreActionStore : keeps ? StoreActionStoreAndMultisampleResolve : Mtl.StoreActionMultisampleResolve, (nuint)index);
            }
        }
    }

    private unsafe void DispatchMixedColorTiles(bool settle, uint attachments)
    {
        UInt128 formats = 0;
        var arrays = 0u;
        var places = stackalloc uint[2 * MaxColorAttachments];
        for (var index = 0; index < _mixedColorCount; index++)
        {
            formats |= (UInt128)_mixedColorFormat[index] << (16 * index);
            if ((attachments & (1u << index)) == 0)
            {
                continue;
            }

            var real = _mixedColorReal[index];
            arrays |= (ulong)MetalV2Native.SendValue(real, SelTextureType) == Mtl.TextureType2DArray ? 1u << index : 0;
            places[2 * index] = _mixedColorLevel[index];
            places[(2 * index) + 1] = _mixedColorSlice[index];
            _renderEncoder.SetTexture(MetalStage.Tile, real, (nuint)index);
        }

        _renderEncoder.SetRenderPipelineState(
            MixedTilePipeline(new MixedTileKey(settle, _mixedColorSamples, settle ? _mixedColorCoverage : 0, attachments, arrays, formats)));
        _renderEncoder.SetBytes(MetalStage.Tile, (nint)places, 2 * MaxColorAttachments * sizeof(uint), 0);
        _renderEncoder.DispatchTiles();
    }

    private static string MixedTileSource(in MixedTileKey key)
    {
        var (members, textures, body) = (new StringBuilder(), new StringBuilder(), new StringBuilder());
        for (var index = 0; index < MaxColorAttachments; index++)
        {
            if ((key.Attachments & (1u << index)) == 0)
            {
                continue;
            }

            // Tile memory and the texture answer differently for a channel the format does not have.
            var channels = MixedChannels(MixedFormat(key.Formats, index)) switch
            {
                1 => "bool4(true, false, false, false)",
                2 => "bool4(true, true, false, false)",
                3 => "bool4(true, true, true, false)",
                _ => "bool4(true)",
            };
            var array = (key.Arrays & (1u << index)) != 0;
            var read = $"real{index}.read(pixel, {(array ? $"places[{index}].y, " : "")}places[{index}].x)";
            var texel = MixedTexelType(MixedFormat(key.Formats, index));
            members.Append(CultureInfo.InvariantCulture, $"    {texel}4 c{index} [[color({index})]];\n");
            textures.Append(CultureInfo.InvariantCulture,
                $"    texture2d{(array ? "_array" : "")}<{texel}> real{index} [[texture({index})]],\n");
            body.Append(key.Settle
                ? FormattableString.Invariant($$"""
                        differs = false;
                        for (ushort sample = 1; sample < samples; sample++)
                        {
                            differs |= !same(texels[sample].c{{index}}, texels[0].c{{index}}, {{channels}});
                        }

                        settles |= differs;

                    """) + (key.Coverage == 1 ? "" : FormattableString.Invariant($$"""
                        if (differs)
                        {
                            const {{texel}}4 real = {{read}};
                            ushort sample = 0;
                            while (sample < {{key.Coverage - 1}} && same(texels[sample].c{{index}}, real, {{channels}}))
                            {
                                sample++;
                            }

                            texel.c{{index}} = texels[sample].c{{index}};
                        }

                    """))
                : FormattableString.Invariant($"    texel.c{index} = {read};\n"));
        }

        // The bits are compared, as the copy out does it (sharpemu_mixed_color_out_ms), but a NaN is every NaN: tile memory
        // does not keep the bits of one. A write without a mask reaches the samples of the pixel's first colour only.
        return $$"""
            #include <metal_stdlib>
            using namespace metal;

            constant ushort every_sample = {{(1u << (int)key.Samples) - 1}};

            struct sharpemu_mixed_texel
            {
            {{members}}};

            static inline bool same(uint4 a, uint4 b, bool4 has) { return all(!has || a == b); }
            static inline bool same(int4 a, int4 b, bool4 has) { return all(!has || a == b); }
            static inline bool same(float4 a, float4 b, bool4 has)
            {
                const uint4 x = as_type<uint4>(a), y = as_type<uint4>(b);
                return all(!has || x == y || ((x & 0x7FFFFFFFu) > 0x7F800000u && (y & 0x7FFFFFFFu) > 0x7F800000u));
            }

            kernel void {{MixedTileFunction}}(
                imageblock<sharpemu_mixed_texel, imageblock_layout_implicit> block,
            {{textures}}    constant uint2* places [[buffer(0)]],
                ushort2 at [[thread_position_in_threadgroup]],
                uint2 pixel [[thread_position_in_grid]])
            {
            """ + "\n" + (key.Settle
            ? $$"""
                  constexpr ushort samples = {{key.Samples}};
                  sharpemu_mixed_texel texels[samples];
                  for (ushort sample = 0; sample < samples; sample++)
                  {
                      texels[sample] = block.read(at, sample, imageblock_data_rate::sample);
                  }

                  sharpemu_mixed_texel texel = texels[0];
                  bool differs, settles = false;

              """ + body + "    if (settles)\n    {\n        block.write(texel, at, every_sample);\n    }\n}\n"
            : "    sharpemu_mixed_texel texel;\n" + body + "    block.write(texel, at, every_sample);\n}\n");
    }

    /// <summary>After the pass: sample 0 of every settled target Metal does not resolve, in one encoder.</summary>
    private void CopyStoredMixedColor(MetalCommandBuffer commandBuffer)
    {
        var stored = _mixedWritten & ~_mixedTileResolves;
        if (stored == 0 || _mixedTilesUndrawn)
        {
            return;
        }

        var copies = new List<KeptColor>(MaxColorAttachments);
        for (var index = 0; index < _mixedColorCount; index++)
        {
            if ((stored & (1u << index)) != 0)
            {
                copies.Add(new KeptColor(_mixedColorReal[index], _mixedColorLevel[index], _mixedColorSlice[index], 0, 0, 0,
                    _mixedColorTemporary[index], _mixedColorFormat[index], _mixedColorSamples, _mixedColorWidth, _mixedColorHeight, false));
            }
        }

        EncodeStoredMixedColor(commandBuffer, CollectionsMarshal.AsSpan(copies), "mixed-sample colour stored");
    }

    // Sample 0 of each temporary into its real texture: all of one size, at most as many as a pass has attachments.
    private void EncodeStoredMixedColor(MetalCommandBuffer commandBuffer, ReadOnlySpan<KeptColor> copies, string label)
    {
        UInt128 formats = 0;
        var descriptor = NewMixedColorPass(out _);
        try
        {
            var colors = MetalNative.Send(descriptor, SelColorAttachments);
            for (var index = 0; index < copies.Length; index++)
            {
                formats |= (UInt128)copies[index].Format << (16 * index);
                var slot = MetalNative.SendAtIndex(colors, SelObjectAtIndex, (nuint)index);
                MetalNative.SendVoid(slot, SelSetTexture, copies[index].View);
                MetalV2Native.SendVoidValue(slot, SelSetLevel, copies[index].Level);
                MetalV2Native.SendVoidValue(slot, SelSetSlice, copies[index].Slice);
                MetalV2Native.SendVoidValue(slot, SelSetLoadAction, Mtl.LoadActionDontCare);
                MetalV2Native.SendVoidValue(slot, SelSetStoreAction, Mtl.StoreActionStore);
            }

            var encoder = OpenMixedColorEncoder(commandBuffer, descriptor, label);
            encoder.SetRenderPipelineState(MixedStoredPipeline(formats));
            for (var index = 0; index < copies.Length; index++)
            {
                encoder.SetTexture(MetalStage.Fragment, copies[index].Temporary, (nuint)index);
            }

            encoder.Draw(Mtl.PrimitiveTriangle, 0, 3);
            CloseMixedColorEncoder(encoder);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    private static int MixedChannels(ulong format) => format switch
    {
        MtlFormat.R8Unorm or MtlFormat.R8UnormSrgb or MtlFormat.R8Uint or MtlFormat.R8Sint or
            MtlFormat.R16Unorm or MtlFormat.R16Uint or MtlFormat.R16Sint or MtlFormat.R16Float or
            MtlFormat.R32Uint or MtlFormat.R32Sint or MtlFormat.R32Float => 1,
        MtlFormat.Rg8Unorm or MtlFormat.Rg8UnormSrgb or MtlFormat.Rg8Uint or MtlFormat.Rg8Sint or
            MtlFormat.Rg16Unorm or MtlFormat.Rg16Uint or MtlFormat.Rg16Sint or MtlFormat.Rg16Float or
            MtlFormat.Rg32Uint or MtlFormat.Rg32Sint or MtlFormat.Rg32Float => 2,
        MtlFormat.Rg11B10Float => 3,
        _ => 4,
    };

    private static string MixedTexelType(ulong format) => MixedColorClass(format) switch { 'u' => "uint", 'i' => "int", _ => "float" };

    private static ulong MixedFormat(UInt128 formats, int index) => (ulong)((formats >> (16 * index)) & 0xFFFF);

    private nint MixedStoredPipeline(UInt128 formats)
    {
        if (_mixedStoredPipelines.TryGetValue(formats, out var existing))
        {
            return existing;
        }

        var (members, textures, body) = (new StringBuilder(), new StringBuilder(), new StringBuilder());
        for (var index = 0; index < MaxColorAttachments; index++)
        {
            if (MixedFormat(formats, index) is not 0 and var format)
            {
                var texel = MixedTexelType(format);
                members.Append(CultureInfo.InvariantCulture, $"    {texel}4 c{index} [[color({index})]];\n");
                textures.Append(CultureInfo.InvariantCulture, $",\n    texture2d_ms<{texel}> stored{index} [[texture({index})]]");
                body.Append(CultureInfo.InvariantCulture, $"    texel.c{index} = stored{index}.read(uint2(position.xy), 0);\n");
            }
        }

        var source = $$"""
            #include <metal_stdlib>
            using namespace metal;

            struct sharpemu_mixed_texel
            {
            {{members}}};

            vertex float4 sharpemu_mixed_stored_vs(uint vertex_id [[vertex_id]])
            {
                const float2 corner = float2(float((vertex_id << 1) & 2u), float(vertex_id & 2u));
                return float4(corner * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            }

            fragment sharpemu_mixed_texel sharpemu_mixed_stored_fs(float4 position [[position]]{{textures}})
            {
                sharpemu_mixed_texel texel;
            {{body}}    return texel;
            }
            """;
        var library = MixedTileLibrary(source);
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        var newFunction = MetalNative.Selector("newFunctionWithName:");
        var vertex = MetalNative.Send(library, newFunction, MetalNative.NsString("sharpemu_mixed_stored_vs"));
        var fragment = MetalNative.Send(library, newFunction, MetalNative.NsString("sharpemu_mixed_stored_fs"));
        try
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), vertex);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), fragment);
            SetMixedFormats(descriptor, formats);
            nint error = 0;
            var pipeline = MetalCompilerService.Send(
                _device, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error);
            if (pipeline == 0)
            {
                throw Fatal($"The copy of stored mixed-sample colour did not build (formats 0x{formats:X}): {MetalNative.DescribeError(error)}.");
            }

            _mixedStoredPipelines[formats] = pipeline;
            return pipeline;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
            MetalNative.SendVoid(vertex, SelRelease);
            MetalNative.SendVoid(fragment, SelRelease);
            MetalNative.SendVoid(library, SelRelease);
        }
    }

    private static void SetMixedFormats(nint descriptor, UInt128 formats)
    {
        var colors = MetalNative.Send(descriptor, SelColorAttachments);
        for (var index = 0; index < MaxColorAttachments; index++)
        {
            MetalV2Native.SendVoidValue(MetalNative.SendAtIndex(colors, SelObjectAtIndex, (nuint)index),
                MetalNative.Selector("setPixelFormat:"), (nuint)MixedFormat(formats, index));
        }
    }

    private nint MixedTileLibrary(string source)
    {
        var options = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        MetalNative.SetMslLanguageVersion(options);
        nint error = 0;
        var library = MetalCompilerService.Send(
            _device, MetalNative.Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(source), options, ref error);
        MetalNative.SendVoid(options, SelRelease);
        return library != 0 ? library
            : throw Fatal($"The mixed-sample tile functions did not compile: {MetalNative.DescribeError(error)}.");
    }

    private nint MixedTilePipeline(in MixedTileKey key)
    {
        if (_mixedTilePipelines.TryGetValue(key, out var existing))
        {
            return existing;
        }

        var library = MixedTileLibrary(MixedTileSource(in key));
        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(MixedTileFunction));
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLTileRenderPipelineDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        try
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setTileFunction:"), function);
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setRasterSampleCount:"), key.Samples);
            MetalNative.SendVoidBool(descriptor, MetalNative.Selector("setThreadgroupSizeMatchesTileSize:"), true);
            SetMixedFormats(descriptor, key.Formats);
            nint error = 0;
            var pipeline = MetalNative.SendNewMeshPipeline(_device,
                MetalNative.Selector("newRenderPipelineStateWithTileDescriptor:options:reflection:error:"), descriptor, 0, 0, ref error);
            if (pipeline == 0)
            {
                throw Fatal($"A mixed-sample tile pipeline did not build ({key}): {MetalNative.DescribeError(error)}.");
            }

            _mixedTilePipelines[key] = pipeline;
            return pipeline;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
            MetalNative.SendVoid(function, SelRelease);
            MetalNative.SendVoid(library, SelRelease);
        }
    }
}
