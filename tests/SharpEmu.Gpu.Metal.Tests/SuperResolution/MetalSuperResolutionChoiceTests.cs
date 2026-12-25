// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Numerics;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.SuperResolution;

/// <summary>
/// The PSSR path choice and the packet-to-frame mapping, without a device: which path each request
/// takes and why, and how the packet's fields become the scaler's inputs.
/// </summary>
public sealed class MetalSuperResolutionChoiceTests
{
    private static readonly (float, float) Range = (1f, 3f);

    private static MetalSuperResolutionFrame Frame(
        bool depth = true, bool motion = true, uint renderX = 0, bool viewSpace = false, bool motionOffset = false,
        bool passThrough = false, float jitter = 0.25f, uint render = 960, uint output = 1920, ulong format = MtlFormat.Rgba16Float) => new()
    {
        Output = 1, Color = 2, Depth = depth ? 3 : 0, Motion = motion ? 4 : 0,
        ColorWidth = 1920, ColorHeight = 1080, RenderX = renderX, RenderWidth = render, RenderHeight = render * 9 / 16,
        OutputWidth = output, OutputHeight = output * 9 / 16, JitterX = jitter, JitterY = -jitter,
        ViewSpaceDepth = viewSpace, MotionVectorOffset = motionOffset, PassThrough = passThrough,
        ColorFormat = format, OutputFormat = MtlFormat.Rgba16Float,
    };

    public static TheoryData<string, string, string> Cases => new()
    {
        { "full", "Temporal", "None" },
        { "no-motion", "Spatial", "NoMotionVectors" },
        { "no-depth", "Spatial", "NoDepth" },
        { "render-offset", "Spatial", "RenderOffset" },
        { "motion-offset", "Spatial", "MotionVectorOffset" },
        { "view-space", "Spatial", "ViewSpaceDepth" },
        { "too-far", "Spatial", "ScaleOutOfRange" },
        { "pass-through", "Plain", "PassThrough" },
        { "integer", "None", "IntegerFormat" },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void TheTemporalBackendTakesTheTemporalScalerUnlessARequestCannotUseIt(
        string scenario, string pathName, string reasonName)
    {
        var path = Enum.Parse<MetalSuperResolutionPath>(pathName);
        var reason = Enum.Parse<MetalSuperResolutionReason>(reasonName);
        var frame = scenario switch
        {
            "no-motion" => Frame(motion: false),
            "no-depth" => Frame(depth: false),
            "render-offset" => Frame(renderX: 8),
            "motion-offset" => Frame(motionOffset: true),
            "view-space" => Frame(viewSpace: true),
            "too-far" => Frame(render: 480),
            "pass-through" => Frame(passThrough: true),
            "integer" => Frame(format: MtlFormat.Rgba8Uint),
            _ => Frame(),
        };
        Assert.Equal((path, reason),
            MetalSuperResolution.Choose(frame, SuperResolutionBackend.MetalFxTemporal, temporalSupported: true, spatialSupported: true, Range));
    }

    [Fact]
    public void WithoutMetalFxEachRequestTakesTheJitterCompensatedBlitElseThePlainBlit()
    {
        Assert.Equal((MetalSuperResolutionPath.Spatial, MetalSuperResolutionReason.TemporalUnsupported),
            MetalSuperResolution.Choose(Frame(), SuperResolutionBackend.MetalFxTemporal, false, true, Range));
        Assert.Equal((MetalSuperResolutionPath.JitterCompensated, MetalSuperResolutionReason.TemporalUnsupported),
            MetalSuperResolution.Choose(Frame(), SuperResolutionBackend.MetalFxTemporal, false, false, Range));
        Assert.Equal((MetalSuperResolutionPath.Plain, MetalSuperResolutionReason.TemporalUnsupported),
            MetalSuperResolution.Choose(Frame(jitter: 0), SuperResolutionBackend.MetalFxTemporal, false, false, Range));
        Assert.Equal((MetalSuperResolutionPath.JitterCompensated, MetalSuperResolutionReason.Configured),
            MetalSuperResolution.Choose(Frame(), SuperResolutionBackend.Basic, true, true, Range));
        Assert.Equal((MetalSuperResolutionPath.Plain, MetalSuperResolutionReason.ZeroJitter),
            MetalSuperResolution.Choose(Frame(jitter: 0), SuperResolutionBackend.Basic, true, true, Range));
        Assert.Equal((MetalSuperResolutionPath.Spatial, MetalSuperResolutionReason.Configured),
            MetalSuperResolution.Choose(Frame(), SuperResolutionBackend.MetalFxSpatial, true, true, Range));
        Assert.Equal((MetalSuperResolutionPath.JitterCompensated, MetalSuperResolutionReason.SpatialUnsupported),
            MetalSuperResolution.Choose(Frame(), SuperResolutionBackend.MetalFxSpatial, true, false, Range));
        // A downscale is no job for the spatial scaler.
        Assert.Equal((MetalSuperResolutionPath.JitterCompensated, MetalSuperResolutionReason.ScaleOutOfRange),
            MetalSuperResolution.Choose(Frame(render: 1920, output: 960), SuperResolutionBackend.MetalFxSpatial, true, true, Range));
    }

    private static SuperResolutionDispatch Dispatch(Action<byte[]> parameters, uint outputWidth = 0, uint outputHeight = 0, bool jittered = false)
    {
        var block = new byte[SuperResolutionPacket.ParameterBytes];
        parameters(block);
        return new SuperResolutionDispatch(7, outputWidth, outputHeight, 0x1F, jittered, new uint[64], block);
    }

    private static void Single(byte[] block, int offset, float value) =>
        BinaryPrimitives.WriteSingleLittleEndian(block.AsSpan(offset - SuperResolutionPacket.ParameterOffset), value);

    private static void UInt(byte[] block, int offset, uint value) =>
        BinaryPrimitives.WriteUInt32LittleEndian(block.AsSpan(offset - SuperResolutionPacket.ParameterOffset), value);

    [Fact]
    public void ThePacketMapsToTheFrameAsUpstreamsFsrPathMapsIt()
    {
        var dispatch = Dispatch(block =>
        {
            UInt(block, 0xF0, 1280);
            UInt(block, 0xF4, 720);
            Single(block, 0x100, 0.375f);
            Single(block, 0x104, -0.125f);
            Single(block, 0x64, 2.5f);
            UInt(block, 0x120, (uint)SuperResolutionFlags.ReverseDepth);
            block[0x11C - SuperResolutionPacket.ParameterOffset] = 1;
        }, outputWidth: 2560, outputHeight: 1440);
        var frame = MetalSuperResolutionFrame.Describe(dispatch, 1920, 1080, 3840, 2160, motionWidth: 1920, motionHeight: 1080);
        Assert.Equal((0u, 0u, 1280u, 720u), (frame.RenderX, frame.RenderY, frame.RenderWidth, frame.RenderHeight));
        Assert.Equal((2560u, 1440u), (frame.OutputWidth, frame.OutputHeight)); // the context size inside the output image
        Assert.Equal((0.375f, -0.125f), (frame.JitterX, frame.JitterY));
        // A zero motion-vector scale falls back to the render size (render-resolution motion texture).
        Assert.Equal((1280f, 720f), (frame.MotionScaleX, frame.MotionScaleY));
        Assert.False(frame.DisplayMotion);
        Assert.Equal(2.5f, frame.PreExposure);
        Assert.True(frame.DepthReversed);
        Assert.True(frame.Reset);
        Assert.Equal(7u, frame.ContextId);
    }

    [Fact]
    public void AnOutputSizedMotionTextureIsDisplayResolutionMotionScaledByTheOutputSize()
    {
        var dispatch = Dispatch(block =>
        {
            UInt(block, 0xF0, 1280);
            UInt(block, 0xF4, 720);
            Single(block, 0x10C, -3f);
        });
        var frame = MetalSuperResolutionFrame.Describe(dispatch, 1280, 720, 2560, 1440, motionWidth: 2560, motionHeight: 1440);
        Assert.True(frame.DisplayMotion);
        Assert.Equal(2560f, frame.MotionScaleX);
        Assert.Equal(-3f, frame.MotionScaleY); // a guest scale is kept, sign included
    }

    [Fact]
    public void TheExposureTextureIsUsedOnlyWhenItIsOneTexelAndAutoExposureIsOff()
    {
        var manual = Dispatch(_ => { });
        var automatic = Dispatch(block => UInt(block, 0x120, (uint)SuperResolutionFlags.AutoExposure));
        Assert.True(MetalSuperResolutionFrame.Describe(manual, 64, 64, 128, 128, exposureWidth: 1, exposureHeight: 1).UseExposureTexture);
        Assert.False(MetalSuperResolutionFrame.Describe(automatic, 64, 64, 128, 128, exposureWidth: 1, exposureHeight: 1).UseExposureTexture);
        Assert.False(MetalSuperResolutionFrame.Describe(manual, 64, 64, 128, 128, exposureWidth: 4, exposureHeight: 4).UseExposureTexture);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheDepthDirectionIsTheFlagOrWhatTheProjectionImplies(bool reversedProjection)
    {
        // A row-vector perspective projection (w = z) with near 0.1, far 100: forward maps near to 0, reversed to 1.
        float near = 0.1f, far = 100f;
        var m33 = reversedProjection ? near / (near - far) : far / (far - near);
        var m43 = reversedProjection ? -far * near / (near - far) : -near * far / (far - near);
        var dispatch = Dispatch(block =>
        {
            Single(block, 0x6C + (0 * 4 + 0) * 4, 1);
            Single(block, 0x6C + (1 * 4 + 1) * 4, 1);
            Single(block, 0x6C + (2 * 4 + 2) * 4, m33);
            Single(block, 0x6C + (2 * 4 + 3) * 4, 1);
            Single(block, 0x6C + (3 * 4 + 2) * 4, m43);
        });
        Assert.Equal(reversedProjection, MetalSuperResolutionFrame.Describe(dispatch, 64, 64, 128, 128).DepthReversed);
    }

    [Fact]
    public void TheBlitParametersAreUpstreams()
    {
        var parameters = MetalBlitParameters.For(6, 5, 1, 1, 3, 2, 5, 3, new Vector2(0.25f, -0.25f));
        var size = new Vector2(6, 5);
        var step = new Vector2(3, 2) / size / new Vector2(5, 3);
        Assert.Equal((new Vector2(1.25f, 0.75f)) / size + step * 0.5f, parameters.FirstSample);
        Assert.Equal(step, parameters.Step);
        Assert.Equal(new Vector2(1.5f) / size, parameters.Minimum);
        Assert.Equal(new Vector2(3.5f, 2.5f) / size, parameters.Maximum);
        Assert.Equal((5u, 3u), (parameters.OutputWidth, parameters.OutputHeight));
    }

    [Fact]
    public void JitteredMotionHasTheJitterChangeRemovedInTextureUnits()
    {
        // A static point drawn with the raster displaced by +jitter moves by previous - current render
        // pixels: its jittered vector plus the bias reads zero motion once MetalFX applies the scale.
        var previous = new Vector2(0.25f, -0.375f);
        var current = new Vector2(-0.125f, 0.0625f);
        var scale = new Vector2(1280f, -720f);
        var staticVector = (previous - current) / scale;
        var bias = MetalSuperResolution.MotionJitterBias(previous, current, scale);
        Assert.NotNull(bias);
        Assert.Equal(0f, ((staticVector + bias.Value) * scale).X, 4);
        Assert.Equal(0f, ((staticVector + bias.Value) * scale).Y, 4);

        // A moving point keeps its own motion: (3, -2) render pixels plus the jitter change becomes (3, -2).
        var movingVector = (new Vector2(3f, -2f) + previous - current) / scale;
        var corrected = (movingVector + bias.Value) * scale;
        Assert.Equal(3f, corrected.X, 4);
        Assert.Equal(-2f, corrected.Y, 4);

        // No jitter change, no correction; a scale that cannot carry it is refused.
        Assert.Equal(Vector2.Zero, MetalSuperResolution.MotionJitterBias(current, current, scale));
        Assert.Null(MetalSuperResolution.MotionJitterBias(previous, current, new Vector2(0f, 720f)));
        Assert.Null(MetalSuperResolution.MotionJitterBias(previous, current, new Vector2(float.NaN, 720f)));
    }

    [Theory]
    [InlineData(MtlFormat.Rgba16Float, null, "hdr")]
    [InlineData(MtlFormat.Rgba16Float, "1", "hdr")]
    [InlineData(MtlFormat.Rgba16Float, "0", "perceptual")]
    [InlineData(MtlFormat.Rgba16Float, "yes", "hdr")]
    [InlineData(MtlFormat.Rgba8Unorm, null, "perceptual")]
    [InlineData(MtlFormat.Rgba8Unorm, "1", "hdr")]
    [InlineData(MtlFormat.Rgba8Unorm, "0", "perceptual")]
    [InlineData(MtlFormat.Rgb10A2Unorm, "1", "hdr")]
    [InlineData(MtlFormat.Rgba8UnormSrgb, null, "linear")]
    [InlineData(MtlFormat.Rgba8UnormSrgb, "0", "linear")]
    [InlineData(MtlFormat.Rgba8UnormSrgb, "1", "hdr")]
    public void TheSpatialColourProcessingFollowsSharpEmuPssrHdrElseTheFormat(ulong format, string? hdr, string expected)
    {
        var mode = expected switch
        {
            "hdr" => MetalFxNative.SpatialHdr,
            "linear" => MetalFxNative.SpatialLinear,
            _ => MetalFxNative.SpatialPerceptual,
        };
        Assert.Equal(mode, MetalSuperResolution.SpatialProcessingMode(format, hdr));
    }

    // PS5-mode upscaling: the scaler stops at the plan's output when the request is the plan's, on both axes.
    [Theory]
    [InlineData(1280u, 720u, 3840u, 2160u, 1920u, 1080u)]
    [InlineData(1920u, 1080u, 3840u, 2160u, 1920u, 1080u)] // DLAA: no upscale before the expansion
    [InlineData(2560u, 1440u, 3840u, 2160u, 3840u, 2160u)] // renders above the plan's output: not the plan's request
    [InlineData(1280u, 720u, 1920u, 1080u, 1920u, 1080u)]  // the game outputs the display size itself
    [InlineData(960u, 540u, 3840u, 1080u, 3840u, 1080u)]   // larger on one axis only
    public void ARequestOfThePlanIsScaledToThePlansOutput(
        uint renderWidth, uint renderHeight, uint outputWidth, uint outputHeight, uint scaledWidth, uint scaledHeight)
    {
        var dispatch = Dispatch(block =>
        {
            UInt(block, 0xF0, renderWidth);
            UInt(block, 0xF4, renderHeight);
        });
        var plan = new SuperResolutionPlan(1280, 720, 1920, 1080);
        var frame = MetalSuperResolutionFrame.Describe(dispatch, 3840, 2160, outputWidth, outputHeight, plan: plan);
        Assert.Equal((outputWidth, outputHeight), (frame.OutputWidth, frame.OutputHeight));
        Assert.Equal((scaledWidth, scaledHeight), (frame.ScaledWidth, frame.ScaledHeight));
        Assert.Equal((scaledWidth, scaledHeight) != (outputWidth, outputHeight), frame.Expands);

        var unplanned = MetalSuperResolutionFrame.Describe(dispatch, 3840, 2160, outputWidth, outputHeight);
        Assert.Equal((outputWidth, outputHeight), (unplanned.ScaledWidth, unplanned.ScaledHeight));
        Assert.False(unplanned.Expands);
    }

    [Fact]
    public void ThePlansOutputDecidesTheScaleRangeAndTheScalersInputSize()
    {
        var dispatch = Dispatch(block =>
        {
            UInt(block, 0xF0, 1280);
            UInt(block, 0xF4, 720);
        });
        MetalSuperResolutionFrame Describe(uint colorWidth, uint colorHeight, SuperResolutionPlan? plan) =>
            MetalSuperResolutionFrame.Describe(dispatch, colorWidth, colorHeight, 3840, 2160, plan: plan);
        MetalSuperResolutionFrame WithInputs(MetalSuperResolutionFrame frame) => new()
        {
            Depth = 1, Motion = 2, RenderWidth = frame.RenderWidth, RenderHeight = frame.RenderHeight,
            OutputWidth = frame.OutputWidth, OutputHeight = frame.OutputHeight, ScaledWidth = frame.ScaledWidth, ScaledHeight = frame.ScaledHeight,
        };
        var plan = new SuperResolutionPlan(1280, 720, 1920, 1080);

        // 1280 to 3840 is 3x, to the plan's 1920 1.5x.
        Assert.Equal((MetalSuperResolutionPath.Spatial, MetalSuperResolutionReason.ScaleOutOfRange), MetalSuperResolution.Choose(
            WithInputs(Describe(3840, 2160, null)), SuperResolutionBackend.MetalFxTemporal, true, true, (1f, 2f)));
        Assert.Equal((MetalSuperResolutionPath.Temporal, MetalSuperResolutionReason.None), MetalSuperResolution.Choose(
            WithInputs(Describe(3840, 2160, plan)), SuperResolutionBackend.MetalFxTemporal, true, true, (1f, 2f)));

        // A full-size colour image is staged into textures no larger than the scaler's output, a small one as it is.
        Assert.Equal((1920u, 1080u), MetalSuperResolution.ScalerInputSize(Describe(3840, 2160, plan)));
        Assert.Equal((1280u, 720u), MetalSuperResolution.ScalerInputSize(Describe(1280, 720, plan)));
        Assert.Equal((3840u, 2160u), MetalSuperResolution.ScalerInputSize(Describe(3840, 2160, null)));
    }
}
