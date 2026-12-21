// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.Tests.SuperResolution;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The presenter's MetalFX output scaling (<see cref="MetalPresentUpscaler"/>): when it applies and its switch (no
/// device), and on the device that a frame is scaled to its place, reused when presented again, refused loudly for a
/// format MetalFX cannot take, and left alone with the switch off. An opt-in bench
/// (<c>SHARPEMU_PRESENT_UPSCALE_BENCH=1</c>) prints the GPU time per scaled frame.
/// </summary>
public sealed class MetalPresentUpscalerTests(ITestOutputHelper output)
{
    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    [Theory]
    [InlineData(null, null, "Auto")]
    [InlineData("", null, "Auto")]
    [InlineData(" Auto ", null, "Auto")]
    [InlineData("1", null, "Always")]
    [InlineData("0", null, "Never")]
    [InlineData(" 0 ", null, "Never")]
    [InlineData(null, "0", "Never")]
    [InlineData("1", "0", "Never")]
    [InlineData("yes", null, null)]
    public void TheSwitchIsAutoUnlessSet(string? present, string? metalFx, string? mode) =>
        Assert.Equal(mode, MetalPresentUpscaler.ModeBy(present, metalFx)?.ToString());

    [Theory]
    // The default 1080p output in a Retina window keeps the bilinear stretch (no 1.9 ms MetalFX pass, same picture).
    [InlineData(1920u, 1080u, false)]
    // A larger display buffer is never scaled up.
    [InlineData(2560u, 1440u, false)]
    // Frames below 1920x1080 are.
    [InlineData(1280u, 720u, true)]
    [InlineData(960u, 540u, true)]
    [InlineData(1600u, 900u, true)]
    [InlineData(1920u, 800u, true)]
    // Wider than 1920 is not below 1920x1080, whatever its height.
    [InlineData(2048u, 800u, false)]
    public void AutoScalesOnlyFramesBelow1080p(uint frameWidth, uint frameHeight, bool scaled)
    {
        var viewport = PresentViewport.For(3600, 2025, frameWidth, frameHeight, HostScalingMode.Fit, fill: false);
        var auto = MetalPresentUpscaler.TargetSize(viewport, frameWidth, frameHeight, HostScalingMode.Fit, MetalPresentUpscaleMode.Auto);
        Assert.Equal(scaled, auto is not null);
        // 1 scales every frame smaller than its place; 0 none.
        Assert.Equal(frameWidth <= 3600 && frameHeight <= 2025,
            MetalPresentUpscaler.TargetSize(viewport, frameWidth, frameHeight, HostScalingMode.Fit, MetalPresentUpscaleMode.Always) is not null);
        Assert.Null(MetalPresentUpscaler.TargetSize(viewport, frameWidth, frameHeight, HostScalingMode.Fit, MetalPresentUpscaleMode.Never));
    }

    [Theory]
    // 960x540 into a fitted 3600x2025 viewport: scaled to the viewport.
    [InlineData(HostScalingMode.Fit, 3600, 2108, 960, 540, 3600u, 2025u)]
    // 1920x1080 into a 1920x1080 window: 1:1, nothing to scale.
    [InlineData(HostScalingMode.Fit, 1920, 1080, 1920, 1080, 0u, 0u)]
    // A frame larger than its place is shrunk by the present pass, never by MetalFX.
    [InlineData(HostScalingMode.Fit, 1280, 720, 1920, 1080, 0u, 0u)]
    // Stretch that grows one axis and shrinks the other: no upscale on both axes.
    [InlineData(HostScalingMode.Stretch, 2000, 500, 960, 540, 0u, 0u)]
    // Stretch that grows both axes.
    [InlineData(HostScalingMode.Stretch, 2000, 1000, 960, 540, 2000u, 1000u)]
    // Integer scaling asks for whole-pixel blocks.
    [InlineData(HostScalingMode.Integer, 3840, 2160, 960, 540, 0u, 0u)]
    public void AFrameIsScaledOnlyWhenItsPlaceIsLargerOnBothAxes(
        HostScalingMode mode, double drawableWidth, double drawableHeight, uint frameWidth, uint frameHeight,
        uint width, uint height)
    {
        var viewport = PresentViewport.For(drawableWidth, drawableHeight, frameWidth, frameHeight, mode, fill: false);
        var target = MetalPresentUpscaler.TargetSize(viewport, frameWidth, frameHeight, mode);
        Assert.Equal(width == 0 ? null : (width, height), target);
    }

    [Fact]
    public void AViewportBeyondATexturesSizeIsNotScaled()
    {
        var viewport = new PresentViewport(0, 0, 20000, 11250);
        Assert.Null(MetalPresentUpscaler.TargetSize(viewport, 960, 540, HostScalingMode.Cover));
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("MetalFX runs on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        Assert.True(MetalFxNative.SpatialSupported(Device.Value), "MetalFX spatial scaling is required on this machine.");
        return true;
    }

    // A smooth image: MetalFX's reconstruction and a bilinear stretch agree on it within a few percent.
    private static float Smooth(double x, double y) => (float)(0.5 + 0.3 * Math.Sin(x * 0.11) * Math.Cos(y * 0.07));

    [Fact]
    public void AFrameIsScaledToItsPlaceAndReusedWhenPresentedAgain()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new SuperResolutionRig(Device.Value);
        using var upscaler = new MetalPresentUpscaler(Device.Value, MetalPresentUpscaleMode.Always);
        const uint W = 96, H = 54, OutW = 192, OutH = 108;
        var source = rig.Texture(SuperResolutionRig.Rgba16Float, W, H);
        rig.UploadGray(source, W, H, (x, y) => Smooth(x + 0.5, y + 0.5));

        var first = Run(rig, upscaler, source, W, H, sequence: 1, (OutW, OutH));
        Assert.NotEqual(0, first);
        Assert.Equal(1, upscaler.PathCount(MetalPresentUpscalePath.MetalFx));

        var texels = rig.ReadRgba16(first, OutW, OutH);
        double error = 0;
        for (var y = 0; y < OutH; y++)
        {
            for (var x = 0; x < OutW; x++)
            {
                // Output pixel centres in source pixels.
                var expected = Smooth((x + 0.5) * W / OutW, (y + 0.5) * H / OutH);
                var at = (y * (int)OutW + x) * 4;
                error += Math.Abs(texels[at] - expected);
                Assert.Equal(1f, texels[at + 3], 2);
            }
        }

        error /= OutW * OutH;
        output.WriteLine($"mean abs error against the scene at output resolution: {error:F4}");
        Assert.True(error < 0.03, $"MetalFX output is not the frame scaled up: mean error {error:F4}");

        // The same frame presented again (an overlay redraw) is not scaled again.
        var again = Run(rig, upscaler, source, W, H, sequence: 1, (OutW, OutH));
        Assert.Equal(first, again);
        Assert.Equal(1, upscaler.PathCount(MetalPresentUpscalePath.MetalFx));
        Assert.Equal(1, upscaler.PathCount(MetalPresentUpscalePath.Reused));

        // A new frame is.
        Assert.NotEqual(0, Run(rig, upscaler, source, W, H, sequence: 2, (OutW, OutH)));
        Assert.Equal(2, upscaler.PathCount(MetalPresentUpscalePath.MetalFx));
        Assert.Contains("metalfx=2 reused=1 bilinear=0 refused=0 builds=1 96x54->192x108", upscaler.Report());

        // A scale whose command buffer was dropped is not reused.
        upscaler.ForgetLastScale();
        Assert.NotEqual(0, Run(rig, upscaler, source, W, H, sequence: 2, (OutW, OutH)));
        Assert.Contains("metalfx=1 reused=0", upscaler.Report());
    }

    [Fact]
    public void AnIntegerFrameIsRefusedLoudlyAndDrawnAsItIs()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new SuperResolutionRig(Device.Value);
        using var upscaler = new MetalPresentUpscaler(Device.Value, MetalPresentUpscaleMode.Always);
        var source = rig.Texture(MtlFormat.Rgba8Uint, 32, 18);
        var writer = new StringWriter();
        var previous = Console.Error;
        Console.SetError(writer);
        try
        {
            Assert.Equal(0, Run(rig, upscaler, source, 32, 18, sequence: 1, (64, 36), MtlFormat.Rgba8Uint));
            Assert.Equal(0, Run(rig, upscaler, source, 32, 18, sequence: 2, (64, 36), MtlFormat.Rgba8Uint));
        }
        finally
        {
            Console.SetError(previous);
        }

        Assert.Equal(2, upscaler.PathCount(MetalPresentUpscalePath.Refused));
        Assert.Equal(0, upscaler.PathCount(MetalPresentUpscalePath.MetalFx));
        // Logged once per reason, not per frame.
        var log = writer.ToString();
        Assert.Single(log.Split('\n', StringSplitOptions.RemoveEmptyEntries), line => line.Contains("[METAL-PRESENT][WARN]"));
        Assert.Contains("integer format", log);
    }

    [Fact]
    public void WithTheSwitchOffOrNothingToScaleTheFrameIsDrawnAsItIs()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new SuperResolutionRig(Device.Value);
        var source = rig.Texture(SuperResolutionRig.Rgba16Float, 32, 18);
        using (var off = new MetalPresentUpscaler(Device.Value, MetalPresentUpscaleMode.Never))
        {
            Assert.Equal(0, Run(rig, off, source, 32, 18, sequence: 1, (64, 36)));
            Assert.Equal(1, off.PathCount(MetalPresentUpscalePath.Bilinear));
        }

        using var on = new MetalPresentUpscaler(Device.Value, MetalPresentUpscaleMode.Always);
        Assert.Equal(0, Run(rig, on, source, 32, 18, sequence: 1, target: null));
        Assert.Equal(1, on.PathCount(MetalPresentUpscalePath.Bilinear));
        Assert.Equal(0, on.PathCount(MetalPresentUpscalePath.MetalFx));
    }

    /// <summary>
    /// Opt-in (<c>SHARPEMU_PRESENT_UPSCALE_BENCH=1</c>): GPU time of the staging copy plus the MetalFX spatial scale per
    /// frame, for display sizes into a Retina 1920x1080-point window's fitted viewport (3600x2025), and the present
    /// pass's bilinear stretch of the same frame for comparison. With <c>SHARPEMU_PRESENT_UPSCALE_IMAGE=&lt;WxH&gt;:&lt;raw
    /// RGBA8 path&gt;</c> the frame is that image, and the MetalFX and bilinear results are written next to it as raw
    /// RGBA8 (<c>.metalfx-WxH.rgba</c>, <c>.bilinear-WxH.rgba</c>).
    /// </summary>
    [Fact]
    public void Bench()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_PRESENT_UPSCALE_BENCH") != "1" || !RequireDevice())
        {
            return;
        }

        var image = Environment.GetEnvironmentVariable("SHARPEMU_PRESENT_UPSCALE_IMAGE");
        using var rig = new SuperResolutionRig(Device.Value);
        (uint W, uint H)[] sizes = image is { Length: > 0 }
            ? [ParseImage(image).Size]
            : [(960, 540), (1280, 720), (1920, 1080)];
        foreach (var (w, h) in sizes)
        {
            var source = rig.Texture(MtlFormat.Rgba8Unorm, w, h);
            if (image is { Length: > 0 })
            {
                rig.Upload(source, File.ReadAllBytes(ParseImage(image).Path), w, h, 4);
            }
            else
            {
                rig.Upload(source, Enumerable.Range(0, (int)(w * h * 4)).Select(i => (byte)(i * 37 % 251)).ToArray(), w, h, 4);
            }

            foreach (var (outW, outH) in new (uint, uint)[] { (3600, 2025), (1920, 1080) })
            {
                if (outW <= w)
                {
                    continue;
                }

                using var upscaler = new MetalPresentUpscaler(Device.Value, MetalPresentUpscaleMode.Always);
                nint scaled = 0;
                var samples = new List<double>();
                for (var frame = 1; frame <= 24; frame++)
                {
                    using var pool = MetalAutoreleasePool.Enter();
                    var commandBuffer = MetalNative.Send(rig.Queue, MetalNative.Selector("commandBuffer"));
                    scaled = upscaler.Scale(commandBuffer, source, w, h, MtlFormat.Rgba8Unorm, frame, (outW, outH));
                    Assert.NotEqual(0, scaled);
                    samples.Add(Commit(commandBuffer));
                }

                var bilinear = rig.Texture(MtlFormat.Rgba8Unorm, outW, outH);
                var bilinearSamples = new List<double>();
                using var kernels = new MetalSuperResolutionKernels(Device.Value);
                for (var frame = 0; frame < 24; frame++)
                {
                    using var pool = MetalAutoreleasePool.Enter();
                    var commandBuffer = MetalNative.Send(rig.Queue, MetalNative.Selector("commandBuffer"));
                    var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("computeCommandEncoder"));
                    kernels.Blit(encoder, source, bilinear, MetalBlitParameters.For(w, h, 0, 0, w, h, outW, outH, default));
                    MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
                    bilinearSamples.Add(Commit(commandBuffer));
                }

                output.WriteLine(
                    $"{w}x{h} -> {outW}x{outH}: MetalFX (stage + spatial) median {Median(samples):F3} ms, " +
                    $"bilinear stretch median {Median(bilinearSamples):F3} ms");
                if (image is { Length: > 0 })
                {
                    var path = ParseImage(image).Path;
                    File.WriteAllBytes($"{path}.metalfx-{outW}x{outH}.rgba", ReadRgba8(rig, scaled, outW, outH));
                    File.WriteAllBytes($"{path}.bilinear-{outW}x{outH}.rgba", ReadRgba8(rig, bilinear, outW, outH));
                }
            }
        }
    }

    private static ((uint W, uint H) Size, string Path) ParseImage(string value)
    {
        var colon = value.IndexOf(':');
        var size = value[..colon].Split('x');
        return ((uint.Parse(size[0]), uint.Parse(size[1])), value[(colon + 1)..]);
    }

    private static double Median(List<double> samples)
    {
        // The first frames include the scaler's and the kernels' first use.
        var sorted = samples.Skip(4).Order().ToList();
        return sorted[sorted.Count / 2];
    }

    private static double Commit(nint commandBuffer)
    {
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
        Assert.Equal(4UL, (ulong)MetalV2Native.SendValue(commandBuffer, MetalNative.Selector("status")));
        return (MetalNative.SendDouble(commandBuffer, MetalNative.Selector("GPUEndTime")) -
            MetalNative.SendDouble(commandBuffer, MetalNative.Selector("GPUStartTime"))) * 1e3;
    }

    private static unsafe byte[] ReadRgba8(SuperResolutionRig rig, nint texture, uint width, uint height)
    {
        // The scaler's output is private: copy it into a shared texture first.
        var shared = rig.Texture(MtlFormat.Rgba8Unorm, width, height);
        using (var pool = MetalAutoreleasePool.Enter())
        {
            var commandBuffer = MetalNative.Send(rig.Queue, MetalNative.Selector("commandBuffer"));
            var blit = MetalNative.Send(commandBuffer, MetalNative.Selector("blitCommandEncoder"));
            MetalNative.SendVoid(blit, MetalNative.Selector("copyFromTexture:toTexture:"), texture, shared);
            MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
            Commit(commandBuffer);
        }

        var bytes = new byte[width * height * 4];
        fixed (byte* destination = bytes)
        {
            SendGetBytes(
                shared, MetalNative.Selector("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
                (nint)destination, width * 4, new MtlRegion { Width = width, Height = height, Depth = 1 }, 0);
        }

        return bytes;
    }

    [System.Runtime.InteropServices.DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern void SendGetBytes(nint receiver, nint selector, nint bytes, nuint bytesPerRow, MtlRegion region, nuint level);

    private static nint Run(SuperResolutionRig rig, MetalPresentUpscaler upscaler, nint source, uint width, uint height,
        long sequence, (uint, uint)? target, ulong format = MtlFormat.Rgba16Float)
    {
        using var pool = MetalAutoreleasePool.Enter();
        var commandBuffer = MetalNative.Send(rig.Queue, MetalNative.Selector("commandBuffer"));
        var scaled = upscaler.Scale(commandBuffer, source, width, height, format, sequence, target);
        Commit(commandBuffer);
        return scaled;
    }
}
