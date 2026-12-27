// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A pass whose one-sample colour targets are drawn against a multisample depth target (EQAA:
/// Horizon Zero Dawn Remastered, Ghost of Tsushima's checkerboard G-buffer). Prospero rasterises
/// such a pass at the depth target's sample count, tests depth per sample and writes a colour
/// pixel when any of its samples is covered, with the value the pixel shader produced once.
/// Metal wants one sample count per pass, so the shared recorder hands this host the pass with
/// <see cref="RenderingState.SubstitutedColorSamples"/> set (upstream's MixedSampleColorResolver
/// contract) and each colour attachment is replaced for the pass by a multisample temporary:
///
///   begin  the real attachment (a pending clear applied to it first) is broadcast into every
///          sample of its temporary; the pass then renders at the depth sample count.
///   end    per texel, the lowest sample whose bits differ from the real texel is written to it;
///          a texel whose samples all still equal it was covered by no draw and is left alone.
///
/// Depth keeps every sample the pass wrote. SHARPEMU_METAL_V2_MIXED_TEMPORARIES=0 goes back to
/// the one-sample depth proxy (MetalRenderHost.MixedSampleDepth), which tests each pixel at its
/// centre only and writes one depth value to every sample.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private static readonly bool MixedColorTemporariesDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_MIXED_TEMPORARIES") != "0";

    // Per host, so tests can drive both designs in one process.
    internal bool MixedColorTemporaries { get; set; } = MixedColorTemporariesDefault;

    // Without temporaries the host stands in for the depth target itself (MixedSampleDepth).
    public bool SupportsMixedDepthSamples => !MixedColorTemporaries;

    private const string MixedColorVertex = "sharpemu_mixed_color_vs";

    private static string MixedColorFunctions(string suffix, string scalar, string vector) => $$"""
        fragment {{vector}} sharpemu_mixed_color_in_2d_{{suffix}}(
            sharpemu_mixed_color_position in [[stage_in]], texture2d<{{scalar}}> real [[texture(0)]],
            constant sharpemu_mixed_color_args& args [[buffer(0)]])
        {
            return real.read(uint2(in.position.xy), args.level);
        }

        fragment {{vector}} sharpemu_mixed_color_in_array_{{suffix}}(
            sharpemu_mixed_color_position in [[stage_in]], texture2d_array<{{scalar}}> real [[texture(0)]],
            constant sharpemu_mixed_color_args& args [[buffer(0)]])
        {
            return real.read(uint2(in.position.xy), args.slice, args.level);
        }

        // The texel as the real target holds it arrives through framebuffer fetch; the bits are compared,
        // so a signed zero or a NaN payload a draw wrote counts as a write.
        fragment {{vector}} sharpemu_mixed_color_out_ms_{{suffix}}(
            sharpemu_mixed_color_position in [[stage_in]], {{vector}} current [[color(0)]],
            texture2d_ms<{{scalar}}> temporary [[texture(0)]], constant sharpemu_mixed_color_args& args [[buffer(0)]])
        {
            const uint2 pixel = uint2(in.position.xy);
            for (uint sample = 0; sample < args.samples; sample++)
            {
                const {{vector}} value = temporary.read(pixel, sample);
                if (any(as_type<uint4>(value) != as_type<uint4>(current)))
                {
                    return value;
                }
            }

            discard_fragment();
            return current;
        }

        fragment {{vector}} sharpemu_mixed_color_out_msarray_{{suffix}}(
            sharpemu_mixed_color_position in [[stage_in]], {{vector}} current [[color(0)]],
            texture2d_ms_array<{{scalar}}> temporary [[texture(0)]], constant sharpemu_mixed_color_args& args [[buffer(0)]])
        {
            const uint2 pixel = uint2(in.position.xy);
            for (uint sample = 0; sample < args.samples; sample++)
            {
                const {{vector}} value = temporary.read(pixel, args.layer, sample);
                if (any(as_type<uint4>(value) != as_type<uint4>(current)))
                {
                    return value;
                }
            }

            discard_fragment();
            return current;
        }

        """;

    private static readonly string MixedColorSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct sharpemu_mixed_color_position
        {
            float4 position [[position]];
        };

        struct sharpemu_mixed_color_args
        {
            uint level;
            uint slice;
            uint layer;
            uint samples;
        };

        vertex sharpemu_mixed_color_position sharpemu_mixed_color_vs(uint vertex_id [[vertex_id]])
        {
            const float2 corner = float2(float((vertex_id << 1) & 2u), float(vertex_id & 2u));
            sharpemu_mixed_color_position out;
            out.position = float4(corner * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            return out;
        }

        """ + MixedColorFunctions("f", "float", "float4") + MixedColorFunctions("u", "uint", "uint4") +
        MixedColorFunctions("i", "int", "int4");

    private struct MixedColorArgs
    {
        public uint Level;
        public uint Slice;
        public uint Layer;
        public uint Samples;
    }

    private nint _mixedColorLibrary;
    private readonly Dictionary<(ulong Format, uint Samples, string Function), nint> _mixedColorPipelines = [];
    private readonly Dictionary<(int Index, ulong Format, uint Width, uint Height, uint Layers, uint Samples), nint> _mixedColorTemporaries = [];

    // The open pass's substitution: per colour attachment, the real texture and where it is attached, and the temporary.
    private int _mixedColorCount;
    private uint _mixedColorSamples;
    private uint _mixedColorLayers;
    private uint _mixedColorWidth;
    private uint _mixedColorHeight;
    private readonly nint[] _mixedColorReal = new nint[MaxColorAttachments];
    private readonly nint[] _mixedColorTemporary = new nint[MaxColorAttachments];
    private readonly ulong[] _mixedColorFormat = new ulong[MaxColorAttachments];
    private readonly uint[] _mixedColorLevel = new uint[MaxColorAttachments];
    private readonly uint[] _mixedColorSlice = new uint[MaxColorAttachments];
    private readonly bool[] _mixedColorArray = new bool[MaxColorAttachments];
    private long _mixedColorPasses;

    /// <summary>Passes drawn through multisample colour temporaries since the last call.</summary>
    internal long TakeMixedColorPasses() => Interlocked.Exchange(ref _mixedColorPasses, 0);

    private bool MixedColorActive => _mixedColorCount != 0;

    private static char MixedColorClass(ulong format) =>
        format is MtlFormat.R8Uint or MtlFormat.Rg8Uint or MtlFormat.R16Uint or MtlFormat.Rg16Uint or MtlFormat.R32Uint or
            MtlFormat.Rg32Uint or MtlFormat.Rgba8Uint or MtlFormat.Rgba16Uint or MtlFormat.Rgba32Uint or MtlFormat.Rgb10A2Uint
            ? 'u'
            : IsIntegerFormat(format) ? 'i' : 'f';

    /// <summary>
    /// Replaces the colour attachments of a pass that draws one-sample colour against multisample depth by
    /// temporaries of the depth sample count holding their content. Called with no encoder open, after the
    /// attachment arrays describe the pass.
    /// </summary>
    private void BeginMixedColor(nint commandBuffer, in RenderingState opening)
    {
        _mixedColorCount = 0;
        var samples = opening.Samples;
        if (samples is not (2 or 4 or 8))
        {
            throw Fatal($"A mixed-sample pass rasterises with {samples} samples: its colour cannot be drawn through temporaries.");
        }

        var layers = Math.Max(opening.Layers, 1u);
        for (var index = 0; index < opening.ColorAttachmentCount; index++)
        {
            ref readonly var attachment = ref opening.ColorAttachments[index];
            var real = (nint)attachment.View.Handle;
            if (real == 0 || index >= _attachmentCount)
            {
                throw Fatal($"A mixed-sample pass has no colour texture to substitute: attachment={index}.");
            }

            var type = (ulong)MetalV2Native.SendValue(real, SelTextureType);
            var realSamples = (uint)MetalV2Native.SendValue(real, SelSampleCount);
            var format = (ulong)MetalV2Native.SendValue(real, SelPixelFormat);
            if ((type != Mtl.TextureType2D && type != Mtl.TextureType2DArray) || realSamples != 1 ||
                _attachmentDepthPlanes[index] != 0)
            {
                throw Fatal(
                    $"Mixed colour and depth sample counts cannot be drawn through temporaries: attachment={index} " +
                    $"textureType={type} colorSamples={realSamples} depthSamples={samples}: " +
                    "the colour target is not a one-sample 2D image.");
            }

            var level = _attachmentLevels[index];
            var slice = _attachmentSlices[index];
            if (type == Mtl.TextureType2D && (slice != 0 || layers != 1))
            {
                throw Fatal($"A mixed-sample pass attaches slice {slice} x{layers} of a 2D colour texture: attachment={index}.");
            }

            var temporary = MixedColorTemporary(index, format, opening.Width, opening.Height, layers, samples);
            var clears = attachment.IsClear || (index < MaxColorAttachments && _overrideClear[index]);
            if (clears)
            {
                // The clear lands in the real texel first: an uncovered texel ends the pass as the clear value, and
                // the end compares every sample with it.
                var color = attachment.IsClear ? ClearColorOf(in attachment, format) : _overrideClearColor[index];
                for (var layer = 0u; layer < layers; layer++)
                {
                    EncodeMixedColorClear(commandBuffer, real, level, slice + layer, color);
                }
            }

            for (var layer = 0u; layer < layers; layer++)
            {
                EncodeMixedColorBroadcast(commandBuffer, real, type == Mtl.TextureType2DArray, format, level, slice + layer,
                    temporary, layer, samples, opening.Width, opening.Height);
            }

            _mixedColorReal[index] = real;
            _mixedColorTemporary[index] = temporary;
            _mixedColorFormat[index] = format;
            _mixedColorLevel[index] = level;
            _mixedColorSlice[index] = slice;
            _mixedColorArray[index] = layers > 1;
        }

        _mixedColorCount = (int)opening.ColorAttachmentCount;
        _mixedColorSamples = samples;
        _mixedColorLayers = layers;
        _mixedColorWidth = opening.Width;
        _mixedColorHeight = opening.Height;
        Interlocked.Increment(ref _mixedColorPasses);
    }

    /// <summary>After a pass drawn through temporaries: every covered texel of each real target takes its sample.</summary>
    private void FinishMixedColor()
    {
        if (_mixedColorCount == 0)
        {
            return;
        }

        var commandBuffer = EnsureCommandBuffer();
        for (var index = 0; index < _mixedColorCount; index++)
        {
            for (var layer = 0u; layer < _mixedColorLayers; layer++)
            {
                EncodeMixedColorResolve(commandBuffer, index, layer);
            }

            _mixedColorReal[index] = 0;
            _mixedColorTemporary[index] = 0;
        }

        _mixedColorCount = 0;
    }

    private nint MixedColorTemporary(int index, ulong format, uint width, uint height, uint layers, uint samples)
    {
        var key = (index, format, width, height, layers, samples);
        if (_mixedColorTemporaries.TryGetValue(key, out var existing))
        {
            return existing;
        }

        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLTextureDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setTextureType:"),
            (nuint)(layers > 1 ? Mtl.TextureType2DMultisampleArray : Mtl.TextureType2DMultisample));
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setPixelFormat:"), (nuint)format);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setWidth:"), width);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setHeight:"), height);
        if (layers > 1)
        {
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setArrayLength:"), layers);
        }

        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setSampleCount:"), samples);
        MetalV2Native.SendVoidValue(
            descriptor, MetalNative.Selector("setUsage:"), (nuint)(Mtl.TextureUsageRenderTarget | Mtl.TextureUsageShaderRead));
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setStorageMode:"), Mtl.StorageModePrivate);
        var texture = MetalNative.Send(_device, MetalNative.Selector("newTextureWithDescriptor:"), descriptor);
        MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        if (texture == 0)
        {
            throw Fatal($"A {width}x{height}x{layers} {samples}-sample colour temporary (format {format}) could not be created.");
        }

        SetLabel(texture, "SharpEmu mixed-sample colour temporary");
        _mixedColorTemporaries[key] = texture;
        return texture;
    }

    private nint NewMixedColorPass(out nint slot)
    {
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (descriptor == 0)
        {
            throw Fatal("A mixed-sample colour pass descriptor could not be created.");
        }

        slot = MetalNative.SendAtIndex(MetalNative.Send(descriptor, SelColorAttachments), SelObjectAtIndex, 0);
        return descriptor;
    }

    private nint OpenMixedColorEncoder(nint commandBuffer, nint descriptor, string label)
    {
        var encoder = RetainEncoder(MetalNative.Send(commandBuffer, SelRenderEncoder, descriptor));
        if (encoder == 0)
        {
            throw Fatal($"A mixed-sample colour encoder ({label}) could not be created.");
        }

        WaitForPreviousEncoder(encoder, render: true);
        LabelEncoder(encoder, label);
        return encoder;
    }

    private void EncodeMixedColorClear(nint commandBuffer, nint real, uint level, uint slice, MtlClearColor color)
    {
        var descriptor = NewMixedColorPass(out var slot);
        try
        {
            MetalNative.SendVoid(slot, SelSetTexture, real);
            MetalV2Native.SendVoidValue(slot, SelSetLevel, level);
            MetalV2Native.SendVoidValue(slot, SelSetSlice, slice);
            MetalV2Native.SendVoidValue(slot, SelSetLoadAction, Mtl.LoadActionClear);
            MetalV2Native.SendVoidValue(slot, SelSetStoreAction, Mtl.StoreActionStore);
            MetalNative.SendVoidClearColor(slot, SelSetClearColor, color);
            EndAndReleaseEncoder(OpenMixedColorEncoder(commandBuffer, descriptor, "mixed-sample colour clear"), render: true);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        }
    }

    private unsafe void EncodeMixedColorBroadcast(nint commandBuffer, nint real, bool realIsArray, ulong format, uint level,
        uint slice, nint temporary, uint layer, uint samples, uint width, uint height)
    {
        var descriptor = NewMixedColorPass(out var slot);
        try
        {
            MetalNative.SendVoid(slot, SelSetTexture, temporary);
            MetalV2Native.SendVoidValue(slot, SelSetSlice, layer);
            MetalV2Native.SendVoidValue(slot, SelSetLoadAction, Mtl.LoadActionDontCare);
            MetalV2Native.SendVoidValue(slot, SelSetStoreAction, Mtl.StoreActionStore);
            var encoder = OpenMixedColorEncoder(commandBuffer, descriptor, "mixed-sample colour in");
            var function = $"sharpemu_mixed_color_in_{(realIsArray ? "array" : "2d")}_{MixedColorClass(format)}";
            MetalNative.SendVoid(encoder, SelSetRenderPipelineState, MixedColorPipeline(format, samples, function));
            var args = new MixedColorArgs { Level = level, Slice = slice, Layer = layer, Samples = samples };
            MetalNative.SendSetAtIndex(encoder, MetalNative.Selector("setFragmentTexture:atIndex:"), real, 0);
            MetalNative.SendSetBytes(encoder, MetalNative.Selector("setFragmentBytes:length:atIndex:"), (nint)(&args),
                (nuint)sizeof(MixedColorArgs), 0);
            MetalNative.SendDrawPrimitives(
                encoder, MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:"), Mtl.PrimitiveTriangle, 0, 3);
            EndAndReleaseEncoder(encoder, render: true);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        }
    }

    private unsafe void EncodeMixedColorResolve(nint commandBuffer, int index, uint layer)
    {
        var descriptor = NewMixedColorPass(out var slot);
        try
        {
            MetalNative.SendVoid(slot, SelSetTexture, _mixedColorReal[index]);
            MetalV2Native.SendVoidValue(slot, SelSetLevel, _mixedColorLevel[index]);
            MetalV2Native.SendVoidValue(slot, SelSetSlice, _mixedColorSlice[index] + layer);
            MetalV2Native.SendVoidValue(slot, SelSetLoadAction, Mtl.LoadActionLoad);
            MetalV2Native.SendVoidValue(slot, SelSetStoreAction, Mtl.StoreActionStore);
            var encoder = OpenMixedColorEncoder(commandBuffer, descriptor, "mixed-sample colour out");
            var format = _mixedColorFormat[index];
            var function = $"sharpemu_mixed_color_out_{(_mixedColorArray[index] ? "msarray" : "ms")}_{MixedColorClass(format)}";
            MetalNative.SendVoid(encoder, SelSetRenderPipelineState, MixedColorPipeline(format, 1, function));
            // The temporary covers the pass's area only; the real level may be larger.
            MetalNative.SendVoidScissor(encoder, MetalNative.Selector("setScissorRect:"),
                new MtlScissorRect { X = 0, Y = 0, Width = _mixedColorWidth, Height = _mixedColorHeight });
            var args = new MixedColorArgs { Level = 0, Slice = 0, Layer = layer, Samples = _mixedColorSamples };
            MetalNative.SendSetAtIndex(encoder, MetalNative.Selector("setFragmentTexture:atIndex:"), _mixedColorTemporary[index], 0);
            MetalNative.SendSetBytes(encoder, MetalNative.Selector("setFragmentBytes:length:atIndex:"), (nint)(&args),
                (nuint)sizeof(MixedColorArgs), 0);
            MetalNative.SendDrawPrimitives(
                encoder, MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:"), Mtl.PrimitiveTriangle, 0, 3);
            EndAndReleaseEncoder(encoder, render: true);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        }
    }

    private nint MixedColorPipeline(ulong format, uint samples, string function)
    {
        if (_mixedColorPipelines.TryGetValue((format, samples, function), out var existing))
        {
            return existing;
        }

        if (_mixedColorLibrary == 0)
        {
            var options = MetalNative.Send(
                MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")),
                MetalNative.Selector("init"));
            MetalNative.SetMslLanguageVersion(options);
            nint error = 0;
            _mixedColorLibrary = MetalCompilerService.Send(
                _device, MetalNative.Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(MixedColorSource),
                options, ref error);
            MetalNative.SendVoid(options, MetalNative.Selector("release"));
            if (_mixedColorLibrary == 0)
            {
                throw Fatal($"The mixed-sample colour shaders did not compile: {MetalNative.DescribeError(error)}.");
            }
        }

        var newFunction = MetalNative.Selector("newFunctionWithName:");
        var vertex = MetalNative.Send(_mixedColorLibrary, newFunction, MetalNative.NsString(MixedColorVertex));
        var fragment = MetalNative.Send(_mixedColorLibrary, newFunction, MetalNative.NsString(function));
        if (vertex == 0 || fragment == 0)
        {
            throw Fatal($"The mixed-sample colour function {function} is missing.");
        }

        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        try
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), vertex);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), fragment);
            var color = MetalNative.SendAtIndex(
                MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")), SelObjectAtIndex, 0);
            MetalV2Native.SendVoidValue(color, MetalNative.Selector("setPixelFormat:"), (nuint)format);
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setRasterSampleCount:"), samples);
            nint error = 0;
            var pipeline = MetalCompilerService.Send(
                _device, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error);
            if (pipeline == 0)
            {
                throw Fatal($"The mixed-sample colour pipeline {function} (format {format}) did not build: {MetalNative.DescribeError(error)}.");
            }

            _mixedColorPipelines[(format, samples, function)] = pipeline;
            return pipeline;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
            MetalNative.SendVoid(vertex, MetalNative.Selector("release"));
            MetalNative.SendVoid(fragment, MetalNative.Selector("release"));
        }
    }
}
