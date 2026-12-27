// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The jitter-compensated blit upstream's basic PSSR upscaler records
/// (JitterCompensatedBlit.cs, BlitShaders.CreateJitterCompensatedBlit), as MSL: every output
/// pixel samples the colour bilinearly at the place the guest's jittered projection moved it
/// to, clamped to half a texel inside the render rectangle. With zero jitter it is the plain
/// scaled blit (a bilinear scale of the render rectangle into the output rectangle).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal readonly record struct MetalBlitParameters(
    Vector2 FirstSample, Vector2 Step, Vector2 Minimum, Vector2 Maximum, uint OutputWidth, uint OutputHeight)
{
    /// <summary>
    /// Upstream's BlitParameters: <paramref name="jitter"/> is the guest jitter in render pixels
    /// (after SHARPEMU_PSSR_JITTER_SIGN); the raster the guest drew is displaced by it, so the
    /// sample for an output pixel is taken at the displaced position.
    /// </summary>
    public static MetalBlitParameters For(
        uint colorWidth, uint colorHeight, uint renderX, uint renderY, uint renderWidth, uint renderHeight,
        uint outputWidth, uint outputHeight, Vector2 jitter)
    {
        var size = new Vector2(colorWidth, colorHeight);
        var origin = new Vector2(renderX, renderY);
        var extent = new Vector2(renderWidth, renderHeight);
        var step = extent / size / new Vector2(outputWidth, outputHeight);
        return new MetalBlitParameters(
            (origin + jitter) / size + step * 0.5f,
            step,
            (origin + new Vector2(0.5f)) / size,
            (origin + extent - new Vector2(0.5f)) / size,
            outputWidth,
            outputHeight);
    }

    /// <summary>
    /// Upstream's TryExpand (BlitShaders.CreateAreaUpscaleBlit): the whole source over a larger output, with the sample
    /// positions in source texels. An output pixel inside one source texel takes it as it is, one across a seam takes
    /// the share it covers of each side.
    /// </summary>
    public static MetalBlitParameters Expand(uint sourceWidth, uint sourceHeight, uint outputWidth, uint outputHeight)
    {
        var size = new Vector2(sourceWidth, sourceHeight);
        var step = size / new Vector2(outputWidth, outputHeight);
        return new MetalBlitParameters(step * 0.5f, step, new Vector2(0.5f), size - new Vector2(0.5f), outputWidth, outputHeight);
    }
}

/// <summary>
/// A copy of one rectangle of a guest texture into a scaler's own texture: destination pixel
/// p reads the source at Origin + (p + 0.5) * Step + Offset (source pixels). Sampled = 0 reads
/// the texel that position falls in; 1 samples bilinearly (a jitter offset or a resample), never beyond the rectangle.
/// Replicate = 1 fills the whole destination, repeating the rectangle's last row and column past
/// its extent: a scaler filters past the content rectangle it is given, and must find the edge there.
/// Bias is added to the value's first two channels (zero except for the motion vectors, where it
/// removes the camera jitter from vectors that include it).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal readonly record struct MetalStageParameters(
    Vector2 Origin, Vector2 Step, Vector2 Offset, Vector2 InverseSize, uint Width, uint Height, uint Sampled, uint Replicate = 0,
    Vector2 Bias = default)
{
    public static MetalStageParameters Exact(
        uint x, uint y, uint width, uint height, uint sourceWidth, uint sourceHeight, bool replicate = false) =>
        new(new Vector2(x, y), Vector2.One, Vector2.Zero, Vector2.One / new Vector2(sourceWidth, sourceHeight), width, height, 0,
            replicate ? 1u : 0u);
}

/// <summary>The fixed MSL kernels of the PSSR paths, built once per render host.</summary>
internal sealed unsafe class MetalSuperResolutionKernels : IDisposable
{
    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;

        struct BlitParameters { float2 firstSample; float2 step; float2 minimum; float2 maximum; uint2 outputSize; };
        struct StageParameters { float2 origin; float2 step; float2 offset; float2 inverseSize; uint2 extent; uint sampled; uint replicate; float2 bias; };

        constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

        kernel void sr_blit(texture2d<float, access::sample> source [[texture(0)]],
                            texture2d<float, access::write> destination [[texture(1)]],
                            constant BlitParameters& p [[buffer(0)]],
                            uint2 pixel [[thread_position_in_grid]])
        {
            if (any(pixel >= p.outputSize)) return;
            float2 uv = clamp(p.firstSample + float2(pixel) * p.step, p.minimum, p.maximum);
            destination.write(source.sample(linearClamp, uv, level(0.0)), pixel);
        }

        kernel void sr_expand(texture2d<float, access::sample> source [[texture(0)]],
                              texture2d<float, access::write> destination [[texture(1)]],
                              constant BlitParameters& p [[buffer(0)]],
                              uint2 pixel [[thread_position_in_grid]])
        {
            if (any(pixel >= p.outputSize)) return;
            float2 position = p.firstSample + float2(pixel) * p.step;
            float2 seam = floor(position + 0.5);
            float2 texel = seam + clamp((position - seam) / p.step, -0.5, 0.5);
            float2 uv = clamp(texel, p.minimum, p.maximum) / float2(source.get_width(), source.get_height());
            destination.write(source.sample(linearClamp, uv, level(0.0)), pixel);
        }

        kernel void sr_stage(texture2d<float, access::sample> source [[texture(0)]],
                             texture2d<float, access::write> destination [[texture(1)]],
                             constant StageParameters& p [[buffer(0)]],
                             uint2 pixel [[thread_position_in_grid]])
        {
            uint2 size = p.replicate != 0 ? uint2(destination.get_width(), destination.get_height()) : p.extent;
            if (any(pixel >= size)) return;
            float2 position = p.origin + (float2(min(pixel, p.extent - 1)) + 0.5) * p.step + p.offset;
            // The filter stays half a texel inside the rectangle: a full-size target holds older pixels beside it.
            float2 inside = clamp(position, p.origin + 0.5, max(p.origin + float2(p.extent) * p.step - 0.5, p.origin + 0.5));
            float4 value = p.sampled != 0
                ? source.sample(linearClamp, inside * p.inverseSize, level(0.0))
                : source.read(uint2(clamp(position, float2(0.0), float2(source.get_width() - 1, source.get_height() - 1))));
            value.xy += p.bias;
            destination.write(value, pixel);
        }

        kernel void sr_stage_depth(depth2d<float, access::read> source [[texture(0)]],
                                   texture2d<float, access::write> destination [[texture(1)]],
                                   constant StageParameters& p [[buffer(0)]],
                                   uint2 pixel [[thread_position_in_grid]])
        {
            uint2 size = p.replicate != 0 ? uint2(destination.get_width(), destination.get_height()) : p.extent;
            if (any(pixel >= size)) return;
            float2 position = p.origin + (float2(min(pixel, p.extent - 1)) + 0.5) * p.step + p.offset;
            float depth = source.read(uint2(clamp(position, float2(0.0), float2(source.get_width() - 1, source.get_height() - 1))));
            destination.write(float4(depth, 0.0, 0.0, 1.0), pixel);
        }
        """;

    private static readonly nint SelSetPipeline = MetalNative.Selector("setComputePipelineState:");
    private static readonly nint SelSetTexture = MetalNative.Selector("setTexture:atIndex:");
    private static readonly nint SelSetBytes = MetalNative.Selector("setBytes:length:atIndex:");
    private static readonly nint SelDispatch = MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:");
    private static readonly nint SelRelease = MetalNative.Selector("release");

    private readonly nint _blit;
    private readonly nint _expand;
    private readonly nint _stage;
    private readonly nint _stageDepth;

    public MetalSuperResolutionKernels(nint device)
    {
        var options = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        MetalNative.ApplyMslCompileOptions(options);
        nint error = 0;
        var library = MetalCompilerService.Send(device, MetalNative.Selector("newLibraryWithSource:options:error:"),
            MetalNative.NsString(Source), options, ref error);
        MetalNative.SendVoid(options, SelRelease);
        if (library == 0)
        {
            throw GpuFatalException($"The PSSR kernels did not compile: {MetalNative.DescribeError(error)}.");
        }

        try
        {
            _blit = Pipeline(device, library, "sr_blit");
            _expand = Pipeline(device, library, "sr_expand");
            _stage = Pipeline(device, library, "sr_stage");
            _stageDepth = Pipeline(device, library, "sr_stage_depth");
        }
        finally
        {
            MetalNative.SendVoid(library, SelRelease);
        }
    }

    private static Exception GpuFatalException(string message) => SharpEmu.Libs.Gpu.Scheduling.GpuFatal.Fatal(message);

    private static nint Pipeline(nint device, nint library, string name)
    {
        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(name));
        if (function == 0)
        {
            throw GpuFatalException($"The PSSR kernel {name} is missing.");
        }

        nint error = 0;
        var pipeline = MetalCompilerService.Send(device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
        MetalNative.SendVoid(function, SelRelease);
        return pipeline != 0
            ? pipeline
            : throw GpuFatalException($"The PSSR kernel {name} did not build: {MetalNative.DescribeError(error)}.");
    }

    /// <summary>The jitter-compensated (or, with zero jitter, plain) scaled blit into <paramref name="destination"/>.</summary>
    public void Blit(nint encoder, nint source, nint destination, in MetalBlitParameters parameters)
    {
        var copy = parameters;
        Encode(encoder, _blit, source, destination, &copy, sizeof(MetalBlitParameters), parameters.OutputWidth, parameters.OutputHeight);
    }

    /// <summary>The area upscale of the whole <paramref name="source"/> into <paramref name="destination"/> (<see cref="MetalBlitParameters.Expand"/>).</summary>
    public void Expand(nint encoder, nint source, nint destination, in MetalBlitParameters parameters)
    {
        var copy = parameters;
        Encode(encoder, _expand, source, destination, &copy, sizeof(MetalBlitParameters), parameters.OutputWidth, parameters.OutputHeight);
    }

    /// <summary>A rectangle of a colour-class texture (or a depth image's colour twin) into a scaler texture.</summary>
    /// <remarks>With Replicate set, <paramref name="destinationWidth"/> x <paramref name="destinationHeight"/> is the destination's size.</remarks>
    public void Stage(nint encoder, nint source, nint destination, in MetalStageParameters parameters, bool depthTexture = false,
        uint destinationWidth = 0, uint destinationHeight = 0)
    {
        var copy = parameters;
        var replicate = parameters.Replicate != 0;
        Encode(encoder, depthTexture ? _stageDepth : _stage, source, destination, &copy, sizeof(MetalStageParameters),
            replicate ? destinationWidth : parameters.Width, replicate ? destinationHeight : parameters.Height);
    }

    private static void Encode(nint encoder, nint pipeline, nint source, nint destination, void* parameters, int bytes,
        uint width, uint height)
    {
        MetalNative.SendVoid(encoder, SelSetPipeline, pipeline);
        MetalNative.SendSetAtIndex(encoder, SelSetTexture, source, 0);
        MetalNative.SendSetAtIndex(encoder, SelSetTexture, destination, 1);
        MetalNative.SendSetBytes(encoder, SelSetBytes, (nint)parameters, (nuint)bytes, 0);
        MetalNative.SendDispatch(
            encoder,
            SelDispatch,
            new MtlSize { Width = (width + 7) / 8, Height = (height + 7) / 8, Depth = 1 },
            new MtlSize { Width = 8, Height = 8, Depth = 1 });
    }

    public void Dispose()
    {
        MetalNative.SendVoid(_blit, SelRelease);
        MetalNative.SendVoid(_expand, SelRelease);
        MetalNative.SendVoid(_stage, SelRelease);
        MetalNative.SendVoid(_stageDepth, SelRelease);
    }
}
