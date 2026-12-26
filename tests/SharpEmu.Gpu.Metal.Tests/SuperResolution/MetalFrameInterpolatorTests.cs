// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.SuperResolution;

/// <summary>
/// MetalFX frame interpolation on the device, on frames whose halfway picture is known: a pattern (and an object over a
/// still background) that moves by the same distance every frame, with the motion vectors a temporal upscale leaves. They
/// pin what the interpolator takes motion vectors in, against the opposite sign and the other size.
/// </summary>
public sealed class MetalFrameInterpolatorTests(ITestOutputHelper output)
{
    private const uint Input = 128;
    private const uint Out = 256;
    private const int Step = 12; // output pixels per frame

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
    private static readonly MetalInterpolationCamera Camera = new(0.1f, 1000, 60, 1);

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("MetalFX runs on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        Assert.True(MetalFrameInterpolator.Supported(Device.Value), "MetalFX frame interpolation is required on this machine.");
        return true;
    }

    /// <summary>One interpolator, its inputs, and the picture it makes.</summary>
    private sealed class Sequence(SuperResolutionRig rig) : IDisposable
    {
        public MetalFrameInterpolator Interpolator { get; } = new(rig.Device);
        public nint Frame { get; } = rig.Texture(SuperResolutionRig.Rgba16Float, Out, Out);
        public nint Scene { get; } = rig.Texture(SuperResolutionRig.Rgba16Float, Out, Out);
        public nint Depth { get; } = rig.Texture(SuperResolutionRig.R32Float, Input, Input);
        public nint Motion { get; } = rig.Texture(SuperResolutionRig.Rg16Float, Input, Input);
        public nint Generated { get; } = rig.Texture(SuperResolutionRig.Rgba16Float, Out, Out);
        public MetalInterpolationCamera? View { get; init; } = Camera;

        /// <summary>Motion vectors (input pixels to the previous position) and depth, per input pixel.</summary>
        public void Geometry(Func<int, int, (float X, float Y)> motion, Func<int, int, float> depth)
        {
            var vectors = new Half[Input * Input * 2];
            var depths = new float[Input * Input];
            for (var y = 0; y < Input; y++)
            {
                for (var x = 0; x < Input; x++)
                {
                    var at = y * (int)Input + x;
                    var (dx, dy) = motion(x, y);
                    vectors[at * 2] = (Half)dx;
                    vectors[at * 2 + 1] = (Half)dy;
                    depths[at] = depth(x, y);
                }
            }

            rig.Upload(Motion, vectors, Input, Input, 2);
            rig.Upload(Depth, depths, Input, Input, 1);
        }

        public bool Run(out MetalInterpolationRefusal refusal, Vector2? motionScale = null, bool reset = false, bool hud = false,
            uint render = Input)
        {
            using var pool = MetalAutoreleasePool.Enter();
            rig.Fill(Generated, SuperResolutionRig.Rgba16Float, Out, Out, -1);
            var commandBuffer = rig.Queue.NewCommandBuffer();
            var made = Interpolator.Encode(
                commandBuffer,
                new MetalInterpolationFrame(
                    new MetalInterpolationInputs(Depth, Motion, Input, Input, render, render, Out, Out, Vector2.Zero,
                        motionScale ?? Vector2.One, DepthReversed: true, reset),
                    View, Frame, Out, Out, SuperResolutionRig.Rgba16Float, hud ? Scene : 0, 1 / 30f),
                Generated, out refusal);
            commandBuffer.Commit();
            commandBuffer.WaitUntilCompleted();
            Assert.Equal(4UL, (ulong)commandBuffer.Status());
            return made;
        }

        public float[] Read() => rig.ReadRgba16(Generated, Out, Out);

        public void Dispose() => Interpolator.Dispose();
    }

    // Broad waves in both directions and a ring: nothing repeats within the distances tested.
    private static float Pattern(double x, double y) => (float)(0.5 +
        0.2 * Math.Sin(2 * Math.PI * x / 61) + 0.15 * Math.Sin(2 * Math.PI * (y + 0.4 * x) / 47) +
        0.12 * Math.Cos(Math.Sqrt((x - 120) * (x - 120) + (y - 90) * (y - 90)) * 0.35));

    private static double Error(float[] rgba, double shift, int border = 24) =>
        SuperResolutionScene.Error(rgba, Out, Out, Pattern, (shift, shift / 2), border);

    // The pattern moves right by Step and down by half of it per frame; returns the last generated picture's error against
    // the pattern halfway, at the newer frame's place and at the older one's.
    private (double Halfway, double Newer, double Older) Move(SuperResolutionRig rig, Vector2 motionScale, uint render = Input)
    {
        using var sequence = new Sequence(rig);
        // The vectors live in the render rectangle; its pixels are Out / render output pixels wide.
        var perPixel = (float)render / Out;
        sequence.Geometry((_, _) => (-Step * perPixel, -Step / 2f * perPixel), (_, _) => 0.4f);
        const int frames = 5;
        for (var frame = 0; frame < frames; frame++)
        {
            var at = frame * Step;
            rig.UploadGray(sequence.Frame, Out, Out, (x, y) => Pattern(x + 0.5 - at, y + 0.5 - at / 2.0));
            Assert.Equal(frame > 0, sequence.Run(out var refusal, motionScale, render: render));
            Assert.Equal(frame > 0 ? MetalInterpolationRefusal.None : MetalInterpolationRefusal.FirstFrame, refusal);
        }

        var picture = sequence.Read();
        var last = (frames - 1) * Step;
        return (Error(picture, last - Step / 2.0), Error(picture, last), Error(picture, last - Step));
    }

    [Fact]
    public void TheGeneratedFrameIsHalfwayBetweenItsNeighbours()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var right = Move(rig, Vector2.One);
        var negated = Move(rig, -Vector2.One);
        var outputPixels = Move(rig, new Vector2((float)Out / Input));
        output.WriteLine($"input pixels to the previous position: {right}; negated: {negated}; output pixels: {outputPixels}");
        Assert.True(right.Halfway < 0.02, $"not the halfway picture: {right}");
        Assert.True(right.Halfway * 4 < Math.Min(right.Newer, right.Older), $"closer to a neighbour than to the middle: {right}");
        Assert.True(right.Halfway * 2 < negated.Halfway, $"the opposite sign does as well: {negated}");
        Assert.True(right.Halfway * 2 < outputPixels.Halfway, $"vectors in output pixels do as well: {outputPixels}");
    }

    [Fact]
    public void ASmallerRenderRectangleIsStretchedOverTheWholeInput()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var error = Move(rig, Vector2.One, render: 96);
        output.WriteLine($"96 of 128 input pixels rendered: {error}");
        Assert.True(error.Halfway < 0.02 && error.Halfway * 4 < Math.Min(error.Newer, error.Older), $"not the halfway picture: {error}");
    }

    // A bright square moves over a still background; the HUD, a grey bar, stays where it is.
    private float[] MoveSquare(SuperResolutionRig rig, bool hud, out double background) =>
        MoveSquare(rig, hud, out background, Camera);

    // With a pan the background moves too, that many output pixels per frame to the left.
    private float[] MoveSquare(SuperResolutionRig rig, bool hud, out double background, MetalInterpolationCamera? camera, int pan = 0)
    {
        using var sequence = new Sequence(rig) { View = camera };
        const int side = 40, move = 16, frames = 4;
        static float Background(int x, int y) => 0.25f + 0.1f * MathF.Sin(x * 0.12f) * MathF.Cos(y * 0.1f);
        static bool Hud(int x, int y) => y is >= 116 and < 132 && x is >= 40 and < 216;
        for (var frame = 0; frame < frames; frame++)
        {
            var left = 60 + frame * move;
            bool Square(int x, int y) => x >= left && x < left + side && y is >= 104 and < 144;
            var shown = frame * pan;
            float Drawn(int x, int y) => Square(x, y) ? 0.9f : Background(x + shown, y);
            rig.UploadGray(sequence.Scene, Out, Out, Drawn);
            rig.UploadGray(sequence.Frame, Out, Out, (x, y) => hud && Hud(x, y) ? 0.6f : Drawn(x, y));
            sequence.Geometry(
                (x, y) => Square(x * 2, y * 2) ? (-move / 2f, 0) : (pan / 2f, 0),
                (x, y) => Square(x * 2, y * 2) ? 0.5f : 0.05f);
            Assert.Equal(frame > 0, sequence.Run(out _, hud: hud));
        }

        var picture = sequence.Read();
        background = 0;
        for (var y = 20; y < 90; y++)
        {
            for (var x = 20; x < Out - 20; x++)
            {
                background = Math.Max(background, Math.Abs(picture[(y * (int)Out + x) * 4] - Background(x, y)));
            }
        }

        return picture;
    }

    [Fact]
    public void AMovingObjectIsHalfwayAndTheBackgroundStays()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var picture = MoveSquare(rig, hud: false, out var background);
        // The square was at 92 and is at 108: its middle row is bright from 100 to 140.
        float At(int x) => picture[(124 * (int)Out + x) * 4];
        var bright = Enumerable.Range(0, (int)Out).Where(x => At(x) > 0.6f).ToArray();
        output.WriteLine($"bright from {bright.Min()} to {bright.Max()}, worst background error {background:F3}");
        Assert.InRange(bright.Min(), 97, 103);
        Assert.InRange(bright.Max(), 136, 142);
        Assert.True(background < 0.03, $"the still background changed by {background:F3}");
    }

    [Fact]
    public void TheHudStaysInPlaceOverAMovingScene()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        var picture = MoveSquare(rig, hud: true, out var background);
        double worst = 0;
        for (var y = 118; y < 130; y++)
        {
            for (var x = 44; x < 212; x++)
            {
                worst = Math.Max(worst, Math.Abs(picture[(y * (int)Out + x) * 4] - 0.6));
            }
        }

        // Above the bar the square still moves: bright from 100 to 140 there.
        var bright = Enumerable.Range(0, (int)Out).Where(x => picture[(110 * (int)Out + x) * 4] > 0.6f).ToArray();
        output.WriteLine($"worst HUD error {worst:F3}, square from {bright.Min()} to {bright.Max()}, background {background:F3}");
        Assert.True(worst < 0.04, $"the HUD changed by {worst:F3}");
        Assert.InRange(bright.Min(), 97, 103);
        Assert.InRange(bright.Max(), 136, 142);
    }

    [Fact]
    public void ACutAndASkippedFlipShowNothingAndTheNextFrameDoes()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        using var sequence = new Sequence(rig);
        sequence.Geometry((_, _) => (0, 0), (_, _) => 0.4f);
        rig.UploadGray(sequence.Frame, Out, Out, (x, y) => Pattern(x, y));
        Assert.False(sequence.Run(out var refusal));
        Assert.Equal(MetalInterpolationRefusal.FirstFrame, refusal);
        Assert.True(sequence.Run(out _));
        Assert.False(sequence.Run(out refusal, reset: true));
        Assert.Equal(MetalInterpolationRefusal.FirstFrame, refusal);
        // Nothing was written for it.
        Assert.All(sequence.Read(), value => Assert.Equal(-1f, value));
        Assert.True(sequence.Run(out _));
        sequence.Interpolator.Skip();
        Assert.False(sequence.Run(out _));
        Assert.True(sequence.Run(out _));
        Assert.Equal(1, sequence.Interpolator.Builds);
        sequence.Interpolator.ReleaseResources();
        Assert.False(sequence.Interpolator.HoldsResources);
        Assert.False(sequence.Run(out _));
        Assert.Equal(2, sequence.Interpolator.Builds);
    }

    // A request in the MFSR2 form has no camera: MetalFX then keeps its own values.
    [Fact]
    public void TheFrameIsAsGoodWithoutACamera()
    {
        if (!RequireDevice()) return;
        using var rig = new SuperResolutionRig(Device.Value);
        foreach (var (scene, pan, hud) in new[] { ("still background", 0, false), ("moving background", 6, false), ("HUD", 6, true) })
        {
            var reference = MoveSquare(rig, hud, out _, Camera, pan);
            foreach (var (name, camera) in new (string, MetalInterpolationCamera?)[]
            {
                ("the same again", Camera),
                ("none", null),
                ("a telephoto lens far away", new MetalInterpolationCamera(10, 20, 5, 1)),
                ("a wide lens with a far horizon", new MetalInterpolationCamera(0.001f, 1e6f, 150, 3)),
            })
            {
                var picture = MoveSquare(rig, hud, out _, camera, pan);
                double worst = 0, sum = 0;
                for (var at = 0; at < picture.Length; at += 4)
                {
                    var difference = Math.Abs(picture[at] - reference[at]);
                    worst = Math.Max(worst, difference);
                    sum += difference;
                }

                output.WriteLine($"{scene}, {name}: worst difference {worst:F5}, mean {sum / (picture.Length / 4):F6}");
            }
        }
    }

    // ---- no device ----

    [Fact]
    public void TheCameraComesFromAPerspectiveProjection()
    {
        // 16:9, 60 degrees high, reversed depth with an infinite far plane.
        var cotangent = 1 / MathF.Tan(MathF.PI / 6);
        var projection = new Matrix4x4(cotangent * 9 / 16, 0, 0, 0, 0, -cotangent, 0, 0, 0, 0, 0, -1, 0, 0, 0.1f, 0);
        var camera = MetalInterpolationCamera.From(projection, 0.1f, float.PositiveInfinity)!.Value;
        Assert.Equal(60, camera.FieldOfView, 0.01);
        Assert.Equal(16 / 9.0, camera.AspectRatio, 0.001);
        Assert.Equal(0.1f, camera.NearPlane);
        Assert.Equal(1e5, camera.FarPlane, 1.0);

        // Planes given the other way round, and no far plane at all.
        Assert.Equal((0.5f, 800f), Planes(MetalInterpolationCamera.From(projection, 800, 0.5f)));
        Assert.Equal((0.5f, 5e5f), Planes(MetalInterpolationCamera.From(projection, 0.5f, 0)));
        Assert.Null(MetalInterpolationCamera.From(default, 0.1f, 100));
        Assert.Null(MetalInterpolationCamera.From(projection, 0, 0));
        Assert.Null(MetalInterpolationCamera.From(projection, float.NaN, 100));

        // No camera: a W that does not grow with the distance. The transposed matrix is one.
        Assert.Null(MetalInterpolationCamera.From(Matrix4x4.Identity, 0.1f, 100));
        Assert.Null(MetalInterpolationCamera.From(Matrix4x4.CreateOrthographic(16, 9, 0.1f, 100), 0.1f, 100));
        Assert.Equal(60, MetalInterpolationCamera.From(Matrix4x4.Transpose(projection), 0.1f, 100)!.Value.FieldOfView, 0.01);
        Assert.NotNull(MetalInterpolationCamera.From(Matrix4x4.CreatePerspectiveFieldOfView(1, 16 / 9f, 0.1f, 100), 0.1f, 100));

        static (float, float) Planes(MetalInterpolationCamera? camera) => (camera!.Value.NearPlane, camera.Value.FarPlane);
    }

    [Theory]
    [InlineData(30, 60, true)]
    [InlineData(60, 60, false)]   // the display shows no more than the game makes
    [InlineData(60, 120, true)]
    [InlineData(60, 0, false)]    // an unknown display counts as 60 Hz
    [InlineData(8, 120, false)]   // half a frame is too long a wait
    [InlineData(1, 120, false)]   // a pause, not a rate
    public void AFrameIsGeneratedOnlyWhereItCanBeSeen(double gameRate, int displayRate, bool expected)
    {
        var cadence = new MetalInterpolationCadence();
        Assert.False(cadence.Note(0, displayRate));
        var on = false;
        for (var frame = 0; frame < 30; frame++)
        {
            on = cadence.Note(1 / gameRate, displayRate);
        }

        Assert.Equal(expected, on);
    }

    [Fact]
    public void ARateAtTheLimitDoesNotSwitchTheInterpolationBackAndForth()
    {
        // 40 frames per second on 60 Hz is 1.5 refreshes a frame: between the two limits, so it stays as it was.
        var cadence = new MetalInterpolationCadence();
        for (var frame = 0; frame < 40; frame++) Assert.False(cadence.Note(1 / 40.0, 60));
        for (var frame = 0; frame < 40; frame++) cadence.Note(1 / 30.0, 60);
        for (var frame = 0; frame < 40; frame++) Assert.True(cadence.Note(1 / 40.0, 60));
        // One late or early frame changes nothing either; a pause does.
        Assert.True(cadence.Note(1 / 30.0, 60));
        Assert.True(cadence.Note(1 / 60.0, 60));
        Assert.False(cadence.Note(2, 60));
    }

    [Fact]
    public void TheRealFrameFollowsHalfAnIntervalLater()
    {
        const long second = 1_000_000_000;
        Assert.Equal(second / 60, MetalInterpolationCadence.HoldFor(second / 30, second));
        Assert.Equal(0, MetalInterpolationCadence.HoldFor(0, second));
        Assert.Equal(0, MetalInterpolationCadence.HoldFor(-5, second));
        Assert.Equal(0, MetalInterpolationCadence.HoldFor(second, second));
    }

    [Fact]
    public void EveryMissingInputIsNamed()
    {
        var inputs = new MetalInterpolationInputs(1, 2, 128, 72, 128, 72, 256, 144, default, Vector2.One, true, false);
        MetalInterpolationRefusal Ask(bool supported = true, int upscales = 1, bool otherPicture = false, MetalInterpolationInputs? given = null, bool withInputs = true,
            MetalInterpolationCamera? camera = null, bool withCamera = true, uint width = 256, uint height = 144, bool copied = true,
            bool writable = true, bool worthwhile = true) => MetalRenderHost.InterpolationRefusal(
            supported, upscales, otherPicture, withInputs ? given ?? inputs : null, withCamera ? camera ?? Camera : null, width, height, copied, writable, worthwhile);

        Assert.Equal(MetalInterpolationRefusal.None, Ask());
        Assert.Equal(MetalInterpolationRefusal.None, Ask(width: 3840, height: 2160));
        Assert.Equal(MetalInterpolationRefusal.Unsupported, Ask(supported: false));
        Assert.Equal(MetalInterpolationRefusal.NoUpscale, Ask(upscales: 0));
        Assert.Equal(MetalInterpolationRefusal.SeveralUpscales, Ask(upscales: 2));
        Assert.Equal(MetalInterpolationRefusal.OtherPicture, Ask(otherPicture: true));
        Assert.Equal(MetalInterpolationRefusal.NoMotionOrDepth, Ask(withInputs: false));
        Assert.Equal(MetalInterpolationRefusal.NoCamera, Ask(withCamera: false));
        Assert.Equal(MetalInterpolationRefusal.Aspect, Ask(width: 256, height: 192));
        Assert.Equal(MetalInterpolationRefusal.FrameNotCopied, Ask(copied: false));
        Assert.Equal(MetalInterpolationRefusal.Format, Ask(writable: false));
        Assert.Equal(MetalInterpolationRefusal.FrameRate, Ask(worthwhile: false));
    }
}
