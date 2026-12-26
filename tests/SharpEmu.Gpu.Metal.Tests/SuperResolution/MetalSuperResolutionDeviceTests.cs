// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut.Upscaling;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.SuperResolution;

/// <summary>
/// The PSSR paths on the device: a synthetic scene rendered at 64x64 with a known sub-pixel jitter
/// (and, for the moving scene, known motion vectors) upscaled to 128x128 through MetalFX temporal and
/// spatial scaling and the two basic blits, measured against the scene sampled at the output resolution.
/// The temporal tests pin MetalFX's jitter and motion-vector conventions against upstream's: the
/// right mapping converges, the negated and axis-swapped ones measurably do not.
/// </summary>
public sealed class MetalSuperResolutionDeviceTests(ITestOutputHelper output)
{
    private const uint Render = 64;
    private const uint Out = 128;
    private const float Sentinel = -1f;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("MetalFX runs on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        Assert.True(MetalFxNative.TemporalSupported(Device.Value), "MetalFX temporal scaling is required on this machine.");
        Assert.True(MetalFxNative.SpatialSupported(Device.Value), "MetalFX spatial scaling is required on this machine.");
        return true;
    }

    /// <summary>One upscaler and its input textures, fed a frame sequence.</summary>
    private sealed class Sequence : IDisposable
    {
        private readonly SuperResolutionRig _rig;

        public Sequence(SuperResolutionRig rig, SuperResolutionBackend backend, uint outputSize = Out, ulong colorFormat = SuperResolutionRig.Rgba16Float,
            bool cancelMotionJitter = true)
        {
            _rig = rig;
            Upscaler = new MetalSuperResolution(rig.Device, backend) { CancelMotionJitter = cancelMotionJitter };
            ColorFormat = colorFormat;
            Color = rig.Texture(colorFormat, Render, Render);
            Depth = rig.Texture(SuperResolutionRig.R32Float, Render, Render);
            Motion = rig.Texture(SuperResolutionRig.Rg16Float, Render, Render);
            Exposure = rig.Texture(SuperResolutionRig.R16Float, 1, 1);
            Output = rig.Texture(SuperResolutionRig.Rgba16Float, outputSize, outputSize);
            OutputSize = outputSize;
            rig.Fill(Depth, SuperResolutionRig.R32Float, Render, Render, 0.5f);
            rig.Fill(Motion, SuperResolutionRig.Rg16Float, Render, Render, 0);
            rig.Fill(Exposure, SuperResolutionRig.R16Float, 1, 1, 1);
            rig.Fill(Output, SuperResolutionRig.Rgba16Float, outputSize, outputSize, Sentinel);
        }

        public MetalSuperResolution Upscaler { get; }
        public ulong ColorFormat { get; }
        public nint Color { get; }
        public nint Depth { get; }
        public nint Motion { get; }
        public nint Exposure { get; }
        public nint Output { get; }
        public uint OutputSize { get; }

        public MetalSuperResolutionFrame Frame((float X, float Y) jitter, float motionScale = Render, bool reset = false,
            bool depth = true, bool motion = true, uint renderX = 0, uint? outputWidth = null, bool jitteredMotion = false) => new()
        {
            ContextId = 1,
            Output = Output,
            Color = Color,
            Depth = depth ? Depth : 0,
            Motion = motion ? Motion : 0,
            Exposure = Exposure,
            ColorWidth = Render,
            ColorHeight = Render,
            MotionWidth = Render,
            MotionHeight = Render,
            ExposureWidth = 1,
            ExposureHeight = 1,
            ColorFormat = ColorFormat,
            OutputFormat = SuperResolutionRig.Rgba16Float,
            RenderX = renderX,
            RenderWidth = Render - renderX,
            RenderHeight = Render,
            OutputWidth = outputWidth ?? OutputSize,
            OutputHeight = outputWidth ?? OutputSize,
            JitterX = jitter.X,
            JitterY = jitter.Y,
            MotionScaleX = motionScale,
            MotionScaleY = motionScale,
            UseExposureTexture = true,
            Reset = reset,
            MotionVectorsJittered = jitteredMotion,
        };

        /// <summary>Draws the scene for a frame: the pattern shifted by <paramref name="shift"/> output pixels, at the true jitter.</summary>
        public void Draw(SuperResolutionScene.Pattern pattern, (float X, float Y) jitter, (double X, double Y) shift) =>
            _rig.UploadGray(Color, Render, Render,
                (i, j) => SuperResolutionScene.RenderSample(pattern, i, j, jitter, (double)Out / Render, shift));

        public MetalSuperResolutionPath Run(MetalSuperResolutionFrame frame) => _rig.Run(Upscaler, frame);

        public float[] Read() => _rig.ReadRgba16(Output, OutputSize, OutputSize);

        public double Error(SuperResolutionScene.Pattern pattern, (double X, double Y) shift) =>
            SuperResolutionScene.Error(Read(), OutputSize, OutputSize, pattern, shift);

        public void Dispose() => Upscaler.Dispose();
    }

    private enum JitterFeed { Upstream, Negated, Swapped }

    // A static jittered scene: the error of the first and of the last frame of a 32-frame sequence.
    private static (double First, double Last) Converge(SuperResolutionRig rig, JitterFeed feed, int frames = 32)
    {
        using var sequence = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal);
        double first = 0, last = 0;
        for (var frame = 0; frame < frames; frame++)
        {
            var jitter = SuperResolutionScene.Jitter(frame);
            sequence.Draw(SuperResolutionScene.Gratings, jitter, (0, 0));
            var fed = feed switch
            {
                JitterFeed.Negated => (-jitter.X, -jitter.Y),
                JitterFeed.Swapped => (jitter.Y, jitter.X),
                _ => jitter,
            };
            Assert.Equal(MetalSuperResolutionPath.Temporal, sequence.Run(sequence.Frame(fed)));
            last = sequence.Error(SuperResolutionScene.Gratings, (0, 0));
            if (frame == 0)
            {
                first = last;
            }
        }

        return (first, last);
    }

    [Fact]
    public void TheTemporalScalerConvergesOnAJitteredStaticSceneOnlyWithUpstreamsJitterConvention()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var upstream = Converge(rig, JitterFeed.Upstream);
        var negated = Converge(rig, JitterFeed.Negated);
        var swapped = Converge(rig, JitterFeed.Swapped);

        // The spatial scaler on the last frame's input (de-jittered by its staging copy) and the basic blits.
        using var spatial = new Sequence(rig, SuperResolutionBackend.MetalFxSpatial);
        var lastJitter = SuperResolutionScene.Jitter(31);
        spatial.Draw(SuperResolutionScene.Gratings, lastJitter, (0, 0));
        Assert.Equal(MetalSuperResolutionPath.Spatial, spatial.Run(spatial.Frame(lastJitter, depth: false, motion: false)));
        var spatialError = spatial.Error(SuperResolutionScene.Gratings, (0, 0));
        using var basic = new Sequence(rig, SuperResolutionBackend.Basic);
        basic.Draw(SuperResolutionScene.Gratings, lastJitter, (0, 0));
        Assert.Equal(MetalSuperResolutionPath.JitterCompensated, basic.Run(basic.Frame(lastJitter)));
        var basicError = basic.Error(SuperResolutionScene.Gratings, (0, 0));

        output.WriteLine(FormattableString.Invariant(
            $"rms: upstream first={upstream.First:F4} last={upstream.Last:F4}; negated last={negated.Last:F4}; swapped last={swapped.Last:F4}; spatial={spatialError:F4}; jitter-blit={basicError:F4}"));
        Assert.True(upstream.Last < upstream.First * 0.8, "the temporal scaler did not converge over the jitter sequence");
        Assert.True(upstream.Last < spatialError * 0.85, "the temporal scaler does not beat the spatial scaler on a converged static scene");
        Assert.True(upstream.Last < basicError * 0.85, "the temporal scaler does not beat the jitter-compensated blit");
        Assert.True(negated.Last > upstream.Last * 1.15, "a negated jitter is not measurably worse: the jitter sign is not pinned");
        Assert.True(swapped.Last > upstream.Last * 1.15, "a swapped jitter is not measurably worse: the jitter axes are not pinned");
    }

    private enum MotionFeed { Zero, Jittered, JitteredUncorrected }

    // A static jittered scene whose motion vectors are zero, or carry the jitter change (previous - current
    // render pixels, flagged as jittered) with the correction on or off: the error of the last frame.
    private static double ConvergeWithMotion(SuperResolutionRig rig, MotionFeed feed, int frames = 32)
    {
        using var sequence = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal, cancelMotionJitter: feed != MotionFeed.JitteredUncorrected);
        var motion = new Half[Render * Render * 2];
        var previous = SuperResolutionScene.Jitter(0);
        var error = 0.0;
        for (var frame = 0; frame < frames; frame++)
        {
            var jitter = SuperResolutionScene.Jitter(frame);
            sequence.Draw(SuperResolutionScene.Gratings, jitter, (0, 0));
            if (feed != MotionFeed.Zero)
            {
                // Texture values in UV units of the render image (scaled by the render size): a static point
                // moves by the jitter change, from where this frame drew it to where the previous one did.
                var delta = (X: (Half)((previous.X - jitter.X) / Render), Y: (Half)((previous.Y - jitter.Y) / Render));
                for (var at = 0; at < motion.Length; at += 2)
                {
                    motion[at] = delta.X;
                    motion[at + 1] = delta.Y;
                }

                rig.Upload(sequence.Motion, motion, Render, Render, 2);
            }

            Assert.Equal(MetalSuperResolutionPath.Temporal, sequence.Run(sequence.Frame(jitter, jitteredMotion: feed != MotionFeed.Zero)));
            error = sequence.Error(SuperResolutionScene.Gratings, (0, 0));
            previous = jitter;
        }

        return error;
    }

    [Fact]
    public void JitteredMotionVectorsConvergeAsWellAsZeroMotionOnAStaticScene()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var zero = ConvergeWithMotion(rig, MotionFeed.Zero);
        var corrected = ConvergeWithMotion(rig, MotionFeed.Jittered);
        var uncorrected = ConvergeWithMotion(rig, MotionFeed.JitteredUncorrected);
        output.WriteLine(FormattableString.Invariant($"rms: zero motion={zero:F4} jittered corrected={corrected:F4} jittered uncorrected={uncorrected:F4}"));
        Assert.True(corrected < zero * 1.05, "jittered motion vectors with the correction do not converge as well as zero motion");
        Assert.True(uncorrected > corrected * 1.15, "uncorrected jittered motion vectors are not measurably worse: the correction is not pinned");
    }

    // A scene scrolling by (1.0, 0.5) output pixels a frame, with the right or the negated motion-vector scale.
    private static double Track(SuperResolutionRig rig, float motionScaleSign, int frames = 24)
    {
        using var sequence = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal);
        var velocity = (X: 1.0, Y: 0.5);
        // Motion texture values in UV units of the render image, scaled by the render size (the packet's
        // scale 0 fallback): the render-pixel offset from the current position to the previous one.
        var previousOffset = (X: (Half)(-(velocity.X * Render / Out) / Render), Y: (Half)(-(velocity.Y * Render / Out) / Render));
        var motion = new Half[Render * Render * 2];
        for (var at = 0; at < motion.Length; at += 2)
        {
            motion[at] = previousOffset.X;
            motion[at + 1] = previousOffset.Y;
        }

        rig.Upload(sequence.Motion, motion, Render, Render, 2);
        var error = 0.0;
        for (var frame = 0; frame < frames; frame++)
        {
            var jitter = SuperResolutionScene.Jitter(frame);
            var shift = (velocity.X * frame, velocity.Y * frame);
            sequence.Draw(SuperResolutionScene.Gratings, jitter, shift);
            Assert.Equal(MetalSuperResolutionPath.Temporal, sequence.Run(sequence.Frame(jitter, motionScaleSign * Render)));
            error = sequence.Error(SuperResolutionScene.Gratings, shift);
        }

        return error;
    }

    [Fact]
    public void TheTemporalScalerTracksAMovingSceneOnlyWithTheRightMotionVectorSignAndScale()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var right = Track(rig, 1);
        var negated = Track(rig, -1);
        var unscaled = Track(rig, 1f / Render);
        output.WriteLine(FormattableString.Invariant($"rms: right={right:F4} negated={negated:F4} unscaled={unscaled:F4}"));
        Assert.True(right < negated * 0.85, "negated motion vectors do not ghost measurably more: the motion-vector sign is not pinned");
        Assert.True(right < unscaled * 0.85, "unscaled motion vectors do not ghost measurably more: the motion-vector scale is not pinned");
    }

    [Fact]
    public void TheResetFlagClearsTheHistory()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var cut = SuperResolutionScene.Jitter(24);
        float[] AfterCut(int historyFrames, bool reset, out long resets)
        {
            using var sequence = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal);
            for (var frame = 0; frame < historyFrames; frame++)
            {
                var jitter = SuperResolutionScene.Jitter(frame);
                sequence.Draw(SuperResolutionScene.Gratings, jitter, (0, 0));
                sequence.Run(sequence.Frame(jitter));
            }

            sequence.Draw(SuperResolutionScene.Rings, cut, (0, 0));
            sequence.Run(sequence.Frame(cut, reset: reset));
            resets = sequence.Upscaler.HistoryResets;
            return sequence.Read();
        }

        // A scaler that never saw the first scene is what a cleared history must look like.
        var fresh = AfterCut(0, false, out _);
        var withReset = AfterCut(24, true, out var resetsWith);
        var withoutReset = AfterCut(24, false, out var resetsWithout);
        static double MaxDifference(float[] a, float[] b) => a.Zip(b, (x, y) => (double)Math.Abs(x - y)).Max();
        var resetError = SuperResolutionScene.Error(withReset, Out, Out, SuperResolutionScene.Rings, (0, 0));
        var keptError = SuperResolutionScene.Error(withoutReset, Out, Out, SuperResolutionScene.Rings, (0, 0));
        output.WriteLine(FormattableString.Invariant(
            $"after a cut: reset vs fresh max={MaxDifference(withReset, fresh):F4}, kept history vs fresh max={MaxDifference(withoutReset, fresh):F4}; rms reset={resetError:F4} kept={keptError:F4}"));
        Assert.Equal(2, resetsWith);    // the fresh scaler's first frame and the guest's reset
        Assert.Equal(1, resetsWithout); // the fresh scaler's first frame only
        Assert.True(MaxDifference(withReset, fresh) < 0.01, "a reset frame still carries the previous scene");
        Assert.True(MaxDifference(withoutReset, fresh) > 0.05, "without a reset the history made no difference: the test proves nothing");
        Assert.True(resetError < keptError, "the previous scene shows through more after a reset than without one");
    }

    [Fact]
    public void TheTemporalScalerIsRebuiltOnASizeOrFormatChangeAndStartsWithoutHistory()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        using var sequence = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal);
        sequence.Draw(SuperResolutionScene.Gratings, (0.25f, 0.25f), (0, 0));
        sequence.Run(sequence.Frame((0.25f, 0.25f)));
        sequence.Run(sequence.Frame((-0.25f, 0.25f)));
        Assert.Equal(1, sequence.Upscaler.ScalerBuilds);
        Assert.Equal(1, sequence.Upscaler.HistoryResets);

        // A smaller output context (1.5x) is a new scaler with no history.
        sequence.Run(sequence.Frame((0.25f, -0.25f), outputWidth: 96));
        Assert.Equal(2, sequence.Upscaler.ScalerBuilds);
        Assert.Equal(2, sequence.Upscaler.HistoryResets);

        // An 8-bit colour image takes an 8-bit scaler.
        using var lowPrecision = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal, colorFormat: SuperResolutionRig.Rgba8Unorm);
        rig.Upload(lowPrecision.Color, Enumerable.Repeat((byte)0x80, (int)(Render * Render * 4)).ToArray(), Render, Render, 4);
        var upscaler = sequence.Upscaler;
        var frame = lowPrecision.Frame((0.25f, 0.25f));
        Assert.Equal(MetalSuperResolutionPath.Temporal, rig.Run(upscaler, new MetalSuperResolutionFrame
        {
            ContextId = frame.ContextId, Output = sequence.Output, Color = lowPrecision.Color, Depth = frame.Depth, Motion = frame.Motion,
            Exposure = frame.Exposure, ColorWidth = Render, ColorHeight = Render, MotionWidth = Render, MotionHeight = Render,
            ExposureWidth = 1, ExposureHeight = 1, ColorFormat = SuperResolutionRig.Rgba8Unorm, OutputFormat = SuperResolutionRig.Rgba16Float,
            RenderWidth = Render, RenderHeight = Render, OutputWidth = Out, OutputHeight = Out, JitterX = 0.25f, JitterY = 0.25f,
            MotionScaleX = Render, MotionScaleY = Render, UseExposureTexture = true,
        }));
        Assert.Equal(3, upscaler.ScalerBuilds);
        Assert.Equal(3, upscaler.HistoryResets);
        var written = sequence.Read();
        Assert.InRange(written[(64 * Out + 64) * 4], 0.45f, 0.56f);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheDepthDirectionReachesTheScaler(bool reversed)
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        using var sequence = new Sequence(rig, SuperResolutionBackend.MetalFxTemporal);
        var frame = sequence.Frame((0.25f, 0.25f));
        sequence.Run(new MetalSuperResolutionFrame
        {
            ContextId = 1, Output = frame.Output, Color = frame.Color, Depth = frame.Depth, Motion = frame.Motion, Exposure = frame.Exposure,
            ColorWidth = Render, ColorHeight = Render, MotionWidth = Render, MotionHeight = Render, ExposureWidth = 1, ExposureHeight = 1,
            ColorFormat = SuperResolutionRig.Rgba16Float, OutputFormat = SuperResolutionRig.Rgba16Float, RenderWidth = Render,
            RenderHeight = Render, OutputWidth = Out, OutputHeight = Out, MotionScaleX = Render, MotionScaleY = Render,
            UseExposureTexture = true, DepthReversed = reversed,
        });
        // The scaler is a private class: a getter it does not have would end the test process.
        var scaler = sequence.Upscaler.TemporalScaler;
        var getter = new[] { "isDepthReversed", "depthReversed" }.Select(MetalNative.Selector)
            .FirstOrDefault(name => MetalNative.SendBool(scaler, MetalNative.Selector("respondsToSelector:"), name));
        Assert.True(getter != 0, "This macOS's temporal scaler does not tell its depth direction.");
        Assert.Equal(reversed, MetalNative.SendBool(scaler, getter));
    }

    public enum Case { NoMotionVectors, NoDepth, RenderOffset, ViewSpaceDepth, PassThrough, BasicJittered, BasicStill, SpatialChosen }

    [Theory]
    [InlineData(Case.NoMotionVectors, "Spatial", "NoMotionVectors")]
    [InlineData(Case.NoDepth, "Spatial", "NoDepth")]
    [InlineData(Case.RenderOffset, "Spatial", "RenderOffset")]
    [InlineData(Case.ViewSpaceDepth, "Spatial", "ViewSpaceDepth")]
    [InlineData(Case.PassThrough, "Plain", "PassThrough")]
    [InlineData(Case.BasicJittered, "JitterCompensated", "Configured")]
    [InlineData(Case.BasicStill, "Plain", "ZeroJitter")]
    [InlineData(Case.SpatialChosen, "Spatial", "Configured")]
    public void EachFallbackReasonTakesItsPathCountsItAndWritesTheWholeOutput(
        Case scenario, string expectedName, string reasonName)
    {
        var expected = Enum.Parse<MetalSuperResolutionPath>(expectedName);
        var reason = Enum.Parse<MetalSuperResolutionReason>(reasonName);
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var backend = scenario switch
        {
            Case.BasicJittered or Case.BasicStill => SuperResolutionBackend.Basic,
            Case.SpatialChosen => SuperResolutionBackend.MetalFxSpatial,
            _ => SuperResolutionBackend.MetalFxTemporal,
        };
        // A horizontal gradient: every path must reproduce it, monotonic, over the whole output context.
        const uint context = 120;
        using var sequence = new Sequence(rig, backend);
        rig.UploadGray(sequence.Color, Render, Render, (x, _) => (x + 0.5f) / Render);
        var jitter = scenario == Case.BasicStill ? (0f, 0f) : (0.25f, -0.125f);
        var frame = sequence.Frame(jitter, depth: scenario != Case.NoDepth, motion: scenario != Case.NoMotionVectors,
            renderX: scenario == Case.RenderOffset ? 4u : 0u, outputWidth: context);
        frame = scenario switch
        {
            Case.ViewSpaceDepth => With(frame, viewSpaceDepth: true),
            Case.PassThrough => With(frame, passThrough: true),
            _ => frame,
        };

        Assert.Equal(expected, sequence.Run(frame));
        Assert.Equal(1, sequence.Upscaler.PathCount(expected));
        Assert.Equal(1, sequence.Upscaler.ReasonCount(reason));
        var texels = sequence.Read();
        for (var y = 0; y < Out; y++)
        {
            for (var x = 0; x < Out; x++)
            {
                var red = texels[(y * Out + x) * 4];
                if (x >= context || y >= context)
                {
                    Assert.Equal(Sentinel, red); // outside the context: untouched
                    continue;
                }

                Assert.NotEqual(Sentinel, red);
                Assert.InRange(red, -0.05f, 1.05f);
            }
        }

        // Monotonic along x in the interior (the jitter is a sub-pixel shift, never a reordering).
        var row = 60 * (int)Out;
        for (var x = 8; x < context - 8; x++)
        {
            Assert.True(texels[(row + x + 1) * 4] >= texels[(row + x) * 4] - 0.02f, $"not monotonic at x={x}");
        }

        output.WriteLine($"{scenario}: {sequence.Upscaler.Report()}");
    }

    private static MetalSuperResolutionFrame With(MetalSuperResolutionFrame frame, bool viewSpaceDepth = false, bool passThrough = false) => new()
    {
        ContextId = frame.ContextId, Output = frame.Output, Color = frame.Color, Depth = frame.Depth, Motion = frame.Motion,
        Exposure = frame.Exposure, ColorWidth = frame.ColorWidth, ColorHeight = frame.ColorHeight, MotionWidth = frame.MotionWidth,
        MotionHeight = frame.MotionHeight, ExposureWidth = 1, ExposureHeight = 1, ColorFormat = frame.ColorFormat,
        OutputFormat = frame.OutputFormat, RenderX = frame.RenderX, RenderWidth = frame.RenderWidth, RenderHeight = frame.RenderHeight,
        OutputWidth = frame.OutputWidth, OutputHeight = frame.OutputHeight, JitterX = frame.JitterX, JitterY = frame.JitterY,
        MotionScaleX = frame.MotionScaleX, MotionScaleY = frame.MotionScaleY, UseExposureTexture = true,
        ViewSpaceDepth = viewSpaceDepth, PassThrough = passThrough,
    };

    // Upstream's JitterCompensatedBlitTests on the Metal kernel: the same image, rectangle, jitter and expectations.
    [Fact]
    public void TheJitterCompensatedBlitRemovesTheSubpixelShiftAndClampsToTheRenderRectangle()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var color = rig.Texture(SuperResolutionRig.Rgba16Float, 6, 5);
        var outputTexture = rig.Texture(SuperResolutionRig.Rgba16Float, 6, 4);
        var texels = new Half[6 * 5 * 4];
        for (var y = 0; y < 5; y++)
        {
            for (var x = 0; x < 6; x++)
            {
                texels[(y * 6 + x) * 4] = (Half)(2 * x + 8 * y);
            }
        }

        rig.Upload(color, texels, 6, 5, 4);
        rig.Fill(outputTexture, SuperResolutionRig.Rgba16Float, 6, 4, 0);
        using var upscaler = new MetalSuperResolution(rig.Device, SuperResolutionBackend.Basic);
        Assert.Equal(MetalSuperResolutionPath.JitterCompensated, rig.Run(upscaler, new MetalSuperResolutionFrame
        {
            ContextId = 1, Output = outputTexture, Color = color, ColorWidth = 6, ColorHeight = 5,
            ColorFormat = SuperResolutionRig.Rgba16Float, OutputFormat = SuperResolutionRig.Rgba16Float,
            RenderX = 1, RenderY = 1, RenderWidth = 3, RenderHeight = 2, OutputWidth = 5, OutputHeight = 3,
            JitterX = 0.25f, JitterY = -0.25f,
        }));
        var result = rig.ReadRgba16(outputTexture, 6, 4);
        Assert.InRange(result[(1 * 6 + 2) * 4], 14.45f, 14.55f);
        Assert.InRange(result[0], 10.0f, 10.2f);
        Assert.Equal(0f, result[5 * 4]);
    }

    // Upstream's JitterCompensatedBlitTests.ExpandingKeepsEverySourcePixelSharp on the Metal kernel: a source pixel
    // stays sharp, a seam is shared by the area on each side, and nothing past the source is read.
    [Theory]
    [InlineData(2u, 4u, new[] { 8f, 8f, 16f, 16f })]
    [InlineData(4u, 6u, new[] { 8f, 12f, 16f, 32f, 48f, 64f })]
    public void ExpandingKeepsEverySourcePixelSharp(uint sourceSize, uint outputSize, float[] expected)
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var source = rig.Texture(SuperResolutionRig.Rgba16Float, 8, 8);
        var outputTexture = rig.Texture(SuperResolutionRig.Rgba16Float, outputSize + 1, outputSize + 1);
        rig.UploadGray(source, 8, 8, (x, y) => x < sourceSize && y < sourceSize ? 8 << x : 1000);
        rig.Fill(outputTexture, SuperResolutionRig.Rgba16Float, outputSize + 1, outputSize + 1, Sentinel);
        using var kernels = new MetalSuperResolutionKernels(rig.Device);
        rig.Compute(encoder => kernels.Expand(encoder, source, outputTexture,
            MetalBlitParameters.Expand(sourceSize, sourceSize, outputSize, outputSize)));
        var result = rig.ReadRgba16(outputTexture, outputSize + 1, outputSize + 1);
        for (var y = 0; y <= outputSize; y++)
        {
            for (var x = 0; x <= outputSize; x++)
            {
                Assert.Equal(x < outputSize && y < outputSize ? expected[x] : Sentinel, result[(y * ((int)outputSize + 1) + x) * 4], 0.05f);
            }
        }
    }

    // A PS5-mode plan on every path: a game that keeps full-size images and renders into their corner. MetalFX takes the
    // render rectangle to the plan's output and the expansion fills the game's; the basic path fills it directly.
    [Theory]
    [InlineData("MetalFxTemporal", "Temporal", 64u, 96u)]
    [InlineData("MetalFxTemporal", "Temporal", 96u, 96u)] // DLAA: the scaler's 1x
    [InlineData("MetalFxSpatial", "Spatial", 64u, 96u)]
    [InlineData("Basic", "JitterCompensated", 64u, 96u)]
    public void APlannedRequestFillsTheGamesWholeOutput(string backendName, string expectedName, uint render, uint planned)
    {
        if (!RequireDevice()) return;
        const uint full = 192;
        using var rig = new SuperResolutionRig(Device.Value);
        var color = rig.Texture(SuperResolutionRig.Rgba16Float, full, full);
        var depth = rig.Texture(SuperResolutionRig.R32Float, full, full);
        var motion = rig.Texture(SuperResolutionRig.Rg16Float, full, full);
        var outputTexture = rig.Texture(SuperResolutionRig.Rgba16Float, full, full);
        rig.UploadGray(color, full, full, (x, y) => x < render && y < render ? (x + 0.5f) / render : 1000);
        rig.Fill(depth, SuperResolutionRig.R32Float, full, full, 0.5f);
        rig.Fill(motion, SuperResolutionRig.Rg16Float, full, full, 0);
        rig.Fill(outputTexture, SuperResolutionRig.Rgba16Float, full, full, Sentinel);
        using var upscaler = new MetalSuperResolution(rig.Device, Enum.Parse<SuperResolutionBackend>(backendName));
        var path = Enum.Parse<MetalSuperResolutionPath>(expectedName);
        Assert.Equal(path, rig.Run(upscaler, new MetalSuperResolutionFrame
        {
            ContextId = 1, Output = outputTexture, Color = color, Depth = depth, Motion = motion,
            ColorWidth = full, ColorHeight = full, MotionWidth = full, MotionHeight = full,
            ColorFormat = SuperResolutionRig.Rgba16Float, OutputFormat = SuperResolutionRig.Rgba16Float,
            RenderWidth = render, RenderHeight = render, OutputWidth = full, OutputHeight = full,
            ScaledWidth = planned, ScaledHeight = planned, JitterX = 0.125f, JitterY = -0.125f, MotionScaleX = render, MotionScaleY = render,
        }));
        var texels = rig.ReadRgba16(outputTexture, full, full);
        double worst = 0;
        for (var y = 0; y < full; y++)
        {
            for (var x = 0; x < full; x++)
            {
                var red = texels[(y * full + x) * 4];
                Assert.InRange(red, -0.05f, 1.05f); // written, and nothing from outside the render rectangle
                if (x >= 8 && x < full - 8)
                {
                    worst = Math.Max(worst, Math.Abs(red - (x + 0.5) / full));
                }
            }
        }

        output.WriteLine($"{backendName} {render}->{planned}->{full}: worst gradient error {worst:F4}; {upscaler.Report()}");
        Assert.True(worst < 0.03, $"worst gradient error {worst:F4}");
    }
}
