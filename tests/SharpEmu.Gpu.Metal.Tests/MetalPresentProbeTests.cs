// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;
using Native = SharpEmu.Gpu.Metal.MetalNative;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// SHARPEMU_PRESENT_PROBE: the switch's values, where a frame lies in the drawable, which pixels the probe samples and
/// how it prints them (no device), and on the device that a probe readback reaches the probe and never a capture request.
/// </summary>
[Collection(MetalSystemUiCollection.Name)]
public sealed class MetalPresentProbeTests(ITestOutputHelper output) : IDisposable
{
    private static readonly Lazy<nint> Device = new(Native.MTLCreateSystemDefaultDevice);

    public void Dispose()
    {
        MetalPresentProbe.ConfigureForTests(null);
        MetalV2Presenter.ResetFramesForTests();
        MetalV2Presenter.ReleaseSystemUiResourcesForTests();
    }

    [Theory]
    [InlineData(null, 0, 0)]
    [InlineData("", 0, 0)]
    [InlineData("0", 0, 0)]
    [InlineData("1", 8, 3)]
    [InlineData("8x3", 8, 3)]
    [InlineData(" 16X9 ", 16, 9)]
    [InlineData("64x1", 64, 1)]
    public void TheSwitchIsOffOnTheDefaultGridOrAGivenGrid(string? value, int columns, int rows)
    {
        var grid = PresentProbeGrid.Parse(value, out var error);
        Assert.Null(error);
        Assert.Equal(columns == 0 ? null : new PresentProbeGrid(columns, rows), grid);
    }

    [Theory]
    [InlineData("yes")]
    [InlineData("8x")]
    [InlineData("0x3")]
    [InlineData("65x1")]
    [InlineData("-1x3")]
    [InlineData("8x3x1")]
    public void AnythingElseIsRefusedLoudly(string value)
    {
        Assert.Null(PresentProbeGrid.Parse(value, out var error));
        Assert.NotNull(error);
        Assert.Contains("SHARPEMU_PRESENT_PROBE", error);
    }

    [Theory]
    // 16:9 frame in a 4:3 drawable: fit letterboxes, cover crops, stretch and fill take the drawable.
    [InlineData(HostScalingMode.Fit, false, 0, 60, 640, 360)]
    [InlineData(HostScalingMode.Cover, false, -106.667, 0, 853.333, 480)]
    [InlineData(HostScalingMode.Stretch, false, 0, 0, 640, 480)]
    [InlineData(HostScalingMode.Fit, true, 0, 0, 640, 480)]
    // Integer: the whole factor 2 of the 320x180 frame, centred.
    [InlineData(HostScalingMode.Integer, false, 0, 60, 640, 360)]
    public void TheViewportIsWhereThePresenterDrawsTheFrame(
        HostScalingMode mode, bool fill, double x, double y, double width, double height)
    {
        var viewport = PresentViewport.For(640, 480, 320, 180, mode, fill);
        Assert.Equal(x, viewport.X, 3);
        Assert.Equal(y, viewport.Y, 3);
        Assert.Equal(width, viewport.Width, 3);
        Assert.Equal(height, viewport.Height, 3);
    }

    [Fact]
    public void IntegerScalingKeepsAWholeFactorAboveOne()
    {
        // 2.67x fits; integer takes 2x of the 240x135 frame: 480x270, centred in 640x480.
        var viewport = PresentViewport.For(640, 480, 240, 135, HostScalingMode.Integer, fill: false);
        Assert.Equal(new PresentViewport(80, 105, 480, 270), viewport);
    }

    [Fact]
    public void TheSamplesAreTheCellCentresOfTheFramesAreaInRgb()
    {
        // 16x8 BGRA image, letterboxed frame area rows 2..5; each pixel encodes its own position.
        var frame = PositionCoded(16, 8);
        var viewport = new PresentViewport(0, 2, 16, 4);
        var sample = PresentProbeSample.Take(frame, sequence: 7, viewport, new PresentProbeGrid(4, 2));
        // Cell centres: x = 2, 6, 10, 14; y = 2 + 1 = 3 and 2 + 3 = 5. R = x, G = y, B = 0xB0.
        Assert.Equal(
            ["0203B0", "0603B0", "0A03B0", "0E03B0", "0205B0", "0605B0", "0A05B0", "0E05B0"],
            sample.Pixels);
        Assert.Equal(
            "[METAL-V2][INFO] present_probe sequence=7 presented=9 grid=4x2 size=16x8 viewport=0,2,16,4 hdr=0 " +
            "pixels=0203B0,0603B0,0A03B0,0E03B0,0205B0,0605B0,0A05B0,0E05B0",
            sample.Format(presented: 9));
    }

    [Fact]
    public void ACellOutsideTheReadBackImageIsNone()
    {
        // A cover-scaled frame wider than the image: its outer cells are cropped away.
        var frame = PositionCoded(16, 8);
        var sample = PresentProbeSample.Take(frame, 1, new PresentViewport(-8, 0, 32, 8), new PresentProbeGrid(4, 1));
        // Centres at x = -4, 4, 12, 20 of a 16-wide image.
        Assert.Equal(["none", "0404B0", "0C04B0", "none"], sample.Pixels);
    }

    [Fact]
    public void TheProbeKeepsTheNewestFrameAndTriesEachFrameOnce()
    {
        MetalPresentProbe.ConfigureForTests(new PresentProbeGrid(1, 1));
        Assert.True(MetalPresentProbe.Wants(1));
        Assert.False(MetalPresentProbe.Wants(0));
        MetalPresentProbe.NoteAttempt(5);
        Assert.False(MetalPresentProbe.Wants(5));
        Assert.True(MetalPresentProbe.Wants(6));
        Assert.Equal("[METAL-V2][WARN] present_probe no guest frame was read back (presented=5).", MetalPresentProbe.Report(5));

        var frame = PositionCoded(4, 4);
        MetalPresentProbe.Offer(frame, 5, new PresentViewport(0, 0, 4, 4));
        MetalPresentProbe.Offer(frame, 3, new PresentViewport(0, 0, 2, 2));
        Assert.Equal(5, MetalPresentProbe.Latest!.Sequence);
        Assert.Equal(["0202B0"], MetalPresentProbe.Latest.Pixels);
        Assert.StartsWith("[METAL-V2][INFO] present_probe sequence=5 presented=6 ", MetalPresentProbe.Report(6));
    }

    [Fact]
    public void OffTheProbeWantsNothingAndReportsNothing()
    {
        MetalPresentProbe.ConfigureForTests(null);
        Assert.False(MetalPresentProbe.Enabled);
        Assert.False(MetalPresentProbe.Wants(1));
        MetalPresentProbe.Offer(PositionCoded(4, 4), 1, new PresentViewport(0, 0, 4, 4));
        Assert.Null(MetalPresentProbe.Latest);
        Assert.Null(MetalPresentProbe.Report(1));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AProbeReadbackReachesTheProbeAndOnlyAskedForCapturesReachTheirCallbacks(bool forRequests)
    {
        if (!RequireDevice()) return;
        const int Width = 64, Height = 36;
        var device = Device.Value;
        // A 128x36 drawable: fit scales the 64x36 frame by 1 (height-bound) and centres it at x = 32.
        MetalV2Presenter.ConfigurePresentForTests(device, 2 * Width, Height, layerHdr: false);
        MetalPresentProbe.ConfigureForTests(new PresentProbeGrid(2, 1));
        var texture = MetalV2Presenter.CreateBgraTexture(device, Width, Height, Mtl.TextureUsageShaderRead, shared: true);
        var queue = Native.Send(device, Native.Selector("newCommandQueue"));
        try
        {
            UploadHalves(texture, Width, Height);
            var calls = 0;
            CapturedFrame? captured = null;
            if (forRequests)
            {
                MetalV2Presenter.RequestFrameCapture(frame =>
                {
                    captured = frame;
                    calls++;
                });
            }
            else
            {
                // A request made while a probe-only readback is in flight must not get it.
                Assert.True(MetalV2Presenter.ReadbackIdleForTests);
            }

            var command = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartProbeReadbackForTests(command, texture, Width, Height, sequence: 42, forRequests);
            Assert.False(MetalV2Presenter.ReadbackIdleForTests);
            Assert.False(MetalPresentProbe.Wants(42));
            Action<CapturedFrame?> late = _ => calls += 100;
            if (!forRequests)
            {
                MetalV2Presenter.RequestFrameCapture(late);
            }

            Native.SendVoid(command, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            var latest = MetalPresentProbe.Latest;
            Assert.NotNull(latest);
            Assert.Equal((42L, 2 * Width, Height), (latest!.Sequence, latest.Width, latest.Height));
            Assert.Equal(new PresentViewport(Width / 2.0, 0, Width, Height), latest.Viewport);
            // Left half red, right half blue, as the frame was uploaded: drawn through the present pipeline 1:1.
            Assert.Equal(["FF0000", "0000FF"], latest.Pixels);
            Assert.Equal(forRequests ? 1 : 0, calls);
            Assert.Equal(forRequests, captured is not null);
            if (!forRequests)
            {
                MetalV2Presenter.CancelFrameCapture(late);
            }

            Assert.Equal(0, MetalFrameReadback.Live);
        }
        finally
        {
            Native.SendVoid(texture, Native.Selector("release"));
            Native.SendVoid(queue, Native.Selector("release"));
        }
    }

    // BGRA: B = 0xB0, G = y, R = x.
    private static CapturedFrame PositionCoded(int width, int height)
    {
        var pixels = new byte[width * height * 4];
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                var offset = (y * width + x) * 4;
                pixels[offset] = 0xB0;
                pixels[offset + 1] = (byte)y;
                pixels[offset + 2] = (byte)x;
                pixels[offset + 3] = 0xFF;
            }
        }

        return new CapturedFrame(pixels, width, height, false);
    }

    private static unsafe void UploadHalves(nint texture, int width, int height)
    {
        var pixels = new byte[width * height * 4];
        for (var i = 0; i < width * height; i++)
        {
            var left = i % width < width / 2;
            pixels[i * 4] = left ? (byte)0 : (byte)0xFF;
            pixels[i * 4 + 2] = left ? (byte)0xFF : (byte)0;
            pixels[i * 4 + 3] = 0xFF;
        }

        fixed (byte* bytes = pixels)
        {
            Native.SendReplaceRegion(texture, Native.Selector("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                new MtlRegion { Width = (nuint)width, Height = (nuint)height, Depth = 1 }, 0, (nint)bytes, (nuint)(width * 4));
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("The probe's readback runs on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }
}
