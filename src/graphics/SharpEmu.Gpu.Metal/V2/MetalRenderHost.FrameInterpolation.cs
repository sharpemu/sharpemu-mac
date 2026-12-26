// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.VideoOut.Upscaling;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_FRAME_INTERPOLATION=1: at a flip that follows a temporal PSSR upscale, MetalFX makes the frame halfway between
// the previous flip and this one (MetalFrameInterpolator), in the same command buffer as the flip's copy. The presenter
// shows it where it would have shown the flip, and the flip half a frame later (MetalV2Presenter); the guest is told the
// flip was shown at the first of the two, so its timing does not change.
internal sealed partial class MetalRenderHost
{
    private MetalFrameInterpolator? _interpolator;
    private bool? _interpolationSupported;
    private readonly MetalInterpolationCadence _interpolationCadence = new();
    private readonly long[] _interpolationRefusals = new long[Enum.GetValues<MetalInterpolationRefusal>().Length];
    private long _interpolatedFrames;
    private long _interpolationReported;
    private long _previousFlipTimestamp;

    // The rate takes some flips to settle after a pause or a change: only a refusal that lasts this long is worth a line.
    internal const int LastingFlips = 120;
    private int _frameRateRefusalsInARow;

    // The upscales since the last flip, and what the last of them left.
    private int _upscalesSinceFlip;
    private MetalInterpolationInputs? _interpolationInputs;
    private MetalInterpolationCamera? _interpolationCamera;
    private string _interpolationCameraDetail = "";

    // A copy of the upscaled image before the game draws its HUD over it, when that image is itself a display buffer.
    private MetalCachedImage? _interpolationSceneOf;
    private nint _interpolationScene;
    private (uint Width, uint Height, ulong Format) _interpolationSceneShape;

    /// <summary>Whether flips are interpolated (tests set it per host).</summary>
    internal bool FrameInterpolation { get; set; } = SuperResolutionSettings.FrameInterpolationRequested;

    /// <summary>The refresh rate a generated frame has to fit into; the display's.</summary>
    internal Func<int> InterpolationRefreshRate { get; set; } = static () => HostVideoHost.DisplayRefreshRate;

    /// <summary>The time a flip is captured at, in Stopwatch ticks.</summary>
    internal Func<long> InterpolationClock { get; set; } = Stopwatch.GetTimestamp;

    /// <summary>Whether the log has the line about a frame rate that leaves no room for generated frames.</summary>
    internal bool FrameRateRefusalLogged { get; private set; }

    internal long InterpolatedFrames => Interlocked.Read(ref _interpolatedFrames);

    internal long InterpolationRefusals(MetalInterpolationRefusal refusal) => Interlocked.Read(ref _interpolationRefusals[(int)refusal]);

    // After a PSSR dispatch was encoded.
    private void NoteUpscaleForInterpolation(SuperResolutionDispatch dispatch, ResourceSlotIdentifier output, MetalCachedImage image)
    {
        if (!FrameInterpolation)
        {
            return;
        }

        _upscalesSinceFlip++;
        _interpolationInputs = _superResolution?.LastTemporal;
        _interpolationCamera = MetalInterpolationCamera.From(dispatch);
        _interpolationSceneOf = null;
        if (_interpolationCamera is null && InterpolationRefusals(MetalInterpolationRefusal.NoCamera) == 0)
        {
            _interpolationCameraDetail = FormattableString.Invariant(
                $" projection={MetalSuperResolutionTuning.Projection(dispatch)} near={dispatch.NearZ} far={dispatch.FarZ}");
        }

        if (_interpolationInputs is null || _interpolationCamera is null || image.FlipView is not { } view)
        {
            return;
        }

        // The game upscales into a display buffer: what it draws over it before the flip is its HUD.
        var source = _imageCache.AcquirePresentationView(output, in view);
        var shape = (ViewWidth(source), ViewHeight(source),
            MetalSuperResolution.StagingColorFormat(MetalV2Native.SendValue(source, SelSrPixelFormat)));
        if (_interpolationScene == 0 || _interpolationSceneShape != shape)
        {
            ReleaseInterpolationScene();
            _interpolationScene = MetalSuperResolution.NewTexture(_device, shape.Item3, shape.Item1, shape.Item2, Mtl.TextureUsageShaderRead);
            _interpolationSceneShape = shape;
        }

        var encoder = MetalSuperResolution.OpenCompute(EnsureCommandBuffer(), _superResolutionEncoderStarted);
        (_interpolationKernels ??= new MetalSuperResolutionKernels(_device)).Stage(encoder, source, _interpolationScene,
            MetalStageParameters.Exact(0, 0, shape.Item1, shape.Item2, shape.Item1, shape.Item2));
        MetalSuperResolution.CloseCompute(encoder, _superResolutionEncoderEnding);
        if (EncoderOrdering == EncoderOrderingMode.Event)
        {
            // What the game draws over the picture next comes after this copy of it.
            EncodeEventBarrier(EnsureCommandBuffer());
        }

        _interpolationSceneOf = image;
    }

    private MetalSuperResolutionKernels? _interpolationKernels;

    /// <summary>
    /// The frame between the previous flip and this one, in the stream after the flip's copy; zero when there is none.
    /// <paramref name="frame"/> is what the presenter shows for the flip.
    /// </summary>
    private nint InterpolateFlip(MetalCachedImage image, nint frame, bool copied)
    {
        var now = InterpolationClock();
        var seconds = _previousFlipTimestamp == 0 ? 0 : (now - _previousFlipTimestamp) / (double)Stopwatch.Frequency;
        _previousFlipTimestamp = now;
        var worthwhile = _interpolationCadence.Note(seconds, InterpolationRefreshRate());
        var upscales = _upscalesSinceFlip;
        var inputs = _interpolationInputs;
        var camera = _interpolationCamera;
        var otherPicture = _interpolationSceneOf is not null && _interpolationSceneOf != image;
        var scene = _interpolationSceneOf == image ? _interpolationScene : 0;
        _upscalesSinceFlip = 0;
        _interpolationInputs = null;
        _interpolationCamera = null;
        _interpolationSceneOf = null;

        var width = ViewWidth(frame);
        var height = ViewHeight(frame);
        var format = (ulong)MetalV2Native.SendValue(frame, SelSrPixelFormat);
        var refusal = InterpolationRefusal(
            _interpolationSupported ??= SuperResolutionSettings.MetalFxAllowed && MetalFrameInterpolator.Supported(_device),
            upscales, otherPicture, inputs, camera, width, height, copied, MetalV2Formats.IsShaderWritable(format), worthwhile);
        _frameRateRefusalsInARow = refusal == MetalInterpolationRefusal.FrameRate ? _frameRateRefusalsInARow + 1 : 0;
        nint generated = 0;
        if (refusal == MetalInterpolationRefusal.None &&
            !MetalFlipCopyPool.TryAcquireGenerated(_device, format, width, height, frame, out generated))
        {
            refusal = MetalInterpolationRefusal.NoTexture;
        }

        if (refusal != MetalInterpolationRefusal.None)
        {
            _interpolator?.Skip();
            return RefuseInterpolation(refusal, $"{width}x{height} format={format} upscales={upscales}" +
                (refusal == MetalInterpolationRefusal.NoCamera ? _interpolationCameraDetail : ""));
        }

        EndEncoders(PassEndCause.Present);
        var interpolator = _interpolator ??= new MetalFrameInterpolator(_device);
        var commandBuffer = EnsureCommandBuffer();
        var made = interpolator.Encode(
            commandBuffer,
            new MetalInterpolationFrame(inputs!.Value, camera!.Value, frame, width, height, format, scene, (float)seconds),
            generated, out refusal, _superResolutionEncoderStarted, _superResolutionEncoderEnding);
        if (EncoderOrdering == EncoderOrderingMode.Event)
        {
            EncodeEventBarrier(commandBuffer);
        }

        NoteRecordedWork();
        if (!made)
        {
            return RefuseInterpolation(refusal, $"{width}x{height} format={format}");
        }

        Interlocked.Increment(ref _interpolatedFrames);
        if (_dumpThisFlip) { DumpTexture(generated, "flip-generated"); }
        return generated;
    }

    /// <summary>Why a flip cannot have a generated frame, before anything is encoded.</summary>
    internal static MetalInterpolationRefusal InterpolationRefusal(
        bool supported, int upscales, bool otherPicture, MetalInterpolationInputs? inputs, MetalInterpolationCamera? camera,
        uint width, uint height, bool copied, bool writable, bool worthwhile)
    {
        if (!supported)
        {
            return MetalInterpolationRefusal.Unsupported;
        }

        if (upscales != 1)
        {
            return upscales == 0 ? MetalInterpolationRefusal.NoUpscale : MetalInterpolationRefusal.SeveralUpscales;
        }

        // Another frame's depth, motion and reset flag would warp this one.
        if (otherPicture)
        {
            return MetalInterpolationRefusal.OtherPicture;
        }

        if (inputs is not { } upscaled)
        {
            return MetalInterpolationRefusal.NoMotionOrDepth;
        }

        if (camera is null)
        {
            return MetalInterpolationRefusal.NoCamera;
        }

        // The motion vectors cover the whole upscaled image, so the flip has to show the whole of it.
        if (Math.Abs((double)width / height - (double)upscaled.OutputWidth / upscaled.OutputHeight) > 0.02)
        {
            return MetalInterpolationRefusal.Aspect;
        }

        if (!copied)
        {
            return MetalInterpolationRefusal.FrameNotCopied;
        }

        return !writable ? MetalInterpolationRefusal.Format
            : worthwhile ? MetalInterpolationRefusal.None : MetalInterpolationRefusal.FrameRate;
    }

    private nint RefuseInterpolation(MetalInterpolationRefusal refusal, string detail)
    {
        var first = Interlocked.Increment(ref _interpolationRefusals[(int)refusal]) == 1;
        var lasting = _frameRateRefusalsInARow == LastingFlips && !FrameRateRefusalLogged;
        FrameRateRefusalLogged |= lasting;
        // The first frame after a cut is expected, and so are the menus without an upscale: counted, not logged.
        if (refusal switch
        {
            MetalInterpolationRefusal.FirstFrame or MetalInterpolationRefusal.NoUpscale => false,
            MetalInterpolationRefusal.FrameRate => lasting,
            _ => first,
        })
        {
            Console.Error.WriteLine($"[PSSR][WARN] A flip gets no interpolated frame: {Describe(refusal)}. {detail}");
        }

        return 0;
    }

    private static string Describe(MetalInterpolationRefusal refusal) => refusal switch
    {
        MetalInterpolationRefusal.Unsupported => "MetalFX is off (SHARPEMU_METAL_V2_METALFX=0) or has no frame interpolator here",
        MetalInterpolationRefusal.SeveralUpscales => "the game upscaled more than one image for it",
        MetalInterpolationRefusal.OtherPicture => "the game upscaled into another display buffer than the one it flipped",
        MetalInterpolationRefusal.NoMotionOrDepth => "the upscale did not take the temporal path, which has the motion vectors and depth",
        MetalInterpolationRefusal.NoCamera => "the PSSR request has no perspective projection or near plane",
        MetalInterpolationRefusal.Aspect => "the flipped image does not have the shape of the upscaled one",
        MetalInterpolationRefusal.FrameNotCopied => "its frame was not copied (SHARPEMU_METAL_V2_PRESENT_SNAPSHOT)",
        MetalInterpolationRefusal.Format => "a shader cannot write its format",
        MetalInterpolationRefusal.FrameRate => "the display shows no more frames than the game makes, or the game runs below 10 frames per second",
        MetalInterpolationRefusal.NoTexture => "every presentation texture is in use",
        _ => refusal.ToString(),
    };

    // The PERF line's interp field, only once a flip was looked at.
    private string TakeInterpolationReport()
    {
        var frames = InterpolatedFrames;
        var text = "";
        long refused = 0;
        foreach (var refusal in Enum.GetValues<MetalInterpolationRefusal>())
        {
            if (InterpolationRefusals(refusal) is > 0 and var count)
            {
                refused += count;
                text += FormattableString.Invariant($" {refusal}={count}");
            }
        }

        if (frames + refused == 0)
        {
            return "";
        }

        var since = frames - _interpolationReported;
        _interpolationReported = frames;
        return $" interp=[frames={frames} new={since} builds={_interpolator?.Builds ?? 0}{text}]";
    }

    private void ReleaseInterpolationScene()
    {
        if (_interpolationScene != 0)
        {
            MetalNative.SendVoid(_interpolationScene, SelRelease);
            _interpolationScene = 0;
        }

        _interpolationSceneOf = null;
    }

    // The game stopped upscaling: the interpolator goes with the upscaler, whose textures the last inputs name. They are
    // still waiting when every flip since that upscale named no buffer.
    private void ReleaseInterpolation()
    {
        _interpolationInputs = null;
        _upscalesSinceFlip = 0;
        _interpolator?.ReleaseResources();
        ReleaseInterpolationScene();
    }

    private void DisposeInterpolation()
    {
        ReleaseInterpolationScene();
        _interpolator?.Dispose();
        _interpolator = null;
        _interpolationKernels?.Dispose();
        _interpolationKernels = null;
        _interpolationInputs = null;
    }
}
