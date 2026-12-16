// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;
using Native = SharpEmu.Gpu.Metal.MetalNative;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The presenter's system UI on the device: a capture is the presented frame pixel for pixel (SDR, and an HDR frame's PQ
/// codes), it never waits on the GPU, a cancel or the presenter's end leaves no readback and no callback waiting, and a
/// paused presentation keeps its frame while guest flips arrive.
/// </summary>
[Collection(MetalSystemUiCollection.Name)]
public sealed class MetalSystemUiTests(ITestOutputHelper output) : IDisposable
{
    private const int Width = 64;
    private const int Height = 36;
    private static readonly Lazy<nint> Device = new(Native.MTLCreateSystemDefaultDevice);

    public void Dispose()
    {
        MetalV2Presenter.ResetFramesForTests();
        MetalV2Presenter.ReleaseSystemUiResourcesForTests();
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACaptureIsThePresentedFramePixelForPixel(bool hdr)
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        MetalV2Presenter.ConfigurePresentForTests(device, Width, Height, layerHdr: hdr);
        var source = Pattern();
        var texture = Upload(device, source);
        var queue = Native.Send(device, Native.Selector("newCommandQueue"));
        try
        {
            // The frame as the drawable's pass draws it on an SDR layer: the reference for the SDR capture.
            var reference = RenderReference(device, queue, texture, hdr);
            CapturedFrame? captured = null;
            var calls = 0;
            MetalV2Presenter.RequestFrameCapture(frame =>
            {
                captured = frame;
                calls++;
            });
            Assert.True(MetalV2Presenter.CaptureWantedForTests);
            var command = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(command, texture, Width, Height, pqSource: hdr);
            Assert.False(MetalV2Presenter.CaptureWantedForTests);
            Native.SendVoid(command, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            Assert.Equal(1, calls);
            Assert.NotNull(captured);
            Assert.Equal((Width, Height, hdr, 1f), (captured!.Width, captured.Height, captured.IsHdr, captured.SdrWhiteLevel));
            // SDR: what the drawable shows. HDR on the EDR layer: the guest's PQ code values, unconverted.
            Assert.Equal(hdr ? source : reference, captured.Pixels);
            Assert.Equal(0, MetalFrameReadback.Live);
        }
        finally
        {
            Native.SendVoid(texture, Native.Selector("release"));
            Native.SendVoid(queue, Native.Selector("release"));
        }
    }

    [Fact]
    public void AReadbackStartedBeforeACancelDoesNotAnswerALaterRequest()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        MetalV2Presenter.ConfigurePresentForTests(device, Width, Height, layerHdr: false);
        var old = Upload(device, Pattern(seed: 1));
        var current = Upload(device, Pattern(seed: 2));
        var queue = Native.Send(device, Native.Selector("newCommandQueue"));
        try
        {
            Action<CapturedFrame?> first = _ => { };
            MetalV2Presenter.RequestFrameCapture(first);
            var command = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(command, old, Width, Height, pqSource: false);
            MetalV2Presenter.CancelFrameCapture(first);
            var answers = new List<CapturedFrame?>();
            MetalV2Presenter.RequestFrameCapture(answers.Add);
            var stale = MetalV2Presenter.CapturesStale;
            Native.SendVoid(command, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            // Before the fix the frame read back for the cancelled request answered the new one.
            Assert.Empty(answers);
            Assert.Equal(stale + 1, MetalV2Presenter.CapturesStale);

            Assert.True(MetalV2Presenter.CaptureWantedForTests);
            var next = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(next, current, Width, Height, pqSource: false);
            Native.SendVoid(next, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            var frame = Assert.Single(answers);
            Assert.NotNull(frame);
            Assert.Equal(RenderReference(device, queue, current, hdr: false), frame!.Pixels);
        }
        finally
        {
            Native.SendVoid(old, Native.Selector("release"));
            Native.SendVoid(current, Native.Selector("release"));
            Native.SendVoid(queue, Native.Selector("release"));
        }
    }

    [Fact]
    public void ACaptureBeforeAnyPresentedFrameFailsAndAThrowingCallbackLeavesTheOthersAnswered()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        MetalV2Presenter.ConfigurePresentForTests(device, Width, Height, layerHdr: false);
        var queue = Native.Send(device, Native.Selector("newCommandQueue"));
        var texture = Upload(device, Pattern());
        try
        {
            CapturedFrame? answer = new(Array.Empty<byte>(), 0, 0, false);
            var calls = 0;
            MetalV2Presenter.RequestFrameCapture(frame =>
            {
                answer = frame;
                calls++;
            });
            var command = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(command, 0, 0, 0, pqSource: false);
            Native.SendVoid(command, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            // Before the fix: an opaque black frame, delivered as a screenshot.
            Assert.Equal(1, calls);
            Assert.Null(answer);

            var failed = PresenterFrameCapture.CallbacksFailed;
            CapturedFrame? second = null;
            MetalV2Presenter.RequestFrameCapture(_ => throw new InvalidOperationException("the menu failed"));
            MetalV2Presenter.RequestFrameCapture(frame => second = frame);
            var next = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(next, texture, Width, Height, pqSource: false);
            Native.SendVoid(next, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            Assert.NotNull(second);
            Assert.Equal(failed + 1, PresenterFrameCapture.CallbacksFailed);
        }
        finally
        {
            Native.SendVoid(texture, Native.Selector("release"));
            Native.SendVoid(queue, Native.Selector("release"));
        }
    }

    [Fact]
    public void ACancelledCaptureCallsNothingAndThePresentersEndAnswersAWaitingOneWithNoFrame()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        MetalV2Presenter.ConfigurePresentForTests(device, Width, Height, layerHdr: false);
        var texture = Upload(device, Pattern());
        var queue = Native.Send(device, Native.Selector("newCommandQueue"));
        try
        {
            var cancelledCalls = 0;
            Action<CapturedFrame?> cancelled = _ => cancelledCalls++;
            MetalV2Presenter.RequestFrameCapture(cancelled);
            var command = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(command, texture, Width, Height, pqSource: false);
            MetalV2Presenter.CancelFrameCapture(cancelled);
            Native.SendVoid(command, Native.Selector("commit"));
            Assert.True(MetalV2Presenter.DeliverFrameReadbackForTests(TimeSpan.FromSeconds(10)));
            Assert.Equal(0, cancelledCalls);
            Assert.Equal(0, MetalFrameReadback.Live);

            // Disposed mid-capture: the readback is encoded and not committed, so it can never complete by itself.
            CapturedFrame? answer = new(Array.Empty<byte>(), 0, 0, false);
            var calls = 0;
            MetalV2Presenter.RequestFrameCapture(frame =>
            {
                answer = frame;
                calls++;
            });
            var pending = Native.Send(queue, Native.Selector("commandBuffer"));
            MetalV2Presenter.StartFrameReadbackForTests(pending, texture, Width, Height, pqSource: false);
            Assert.True(MetalV2Presenter.ReadbackInFlight);
            MetalV2Presenter.ReleaseSystemUiResourcesForTests();
            Assert.Equal(1, calls);
            Assert.Null(answer);
            Assert.False(MetalV2Presenter.ReadbackInFlight);
            Assert.Equal(0, MetalFrameReadback.Live);
            Native.SendVoid(pending, Native.Selector("commit"));
            Native.SendVoid(pending, Native.Selector("waitUntilCompleted"));
        }
        finally
        {
            Native.SendVoid(texture, Native.Selector("release"));
            Native.SendVoid(queue, Native.Selector("release"));
        }
    }

    [Fact]
    public void WhilePausedAGuestFlipIsNotPresentedAndAfterTheResumeItIs()
    {
        if (!RequireDevice()) return;
        var device = Device.Value;
        MetalV2Presenter.ConfigurePresentForTests(device, Width, Height, layerHdr: false);
        var first = Upload(device, Pattern(1));
        var second = Upload(device, Pattern(2));
        MetalV2Presenter.PublishGuestFrameForTests(first, Width, Height);
        Assert.Equal(first, MetalV2Presenter.PresentedTextureForTests);

        var pausedPixels = Pattern(3);
        MetalV2Presenter.ShowPausedFrame(new PausedFrame(pausedPixels, Width, Height, false));
        Assert.True(MetalV2Presenter.PresentationPaused);
        MetalV2Presenter.PublishGuestFrameForTests(second, Width, Height);
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(first, MetalV2Presenter.PresentedTextureForTests);
        Assert.Equal(1, MetalV2Presenter.PendingFrameCountForTests);

        // What the window shows meanwhile: the paused frame, stretched over the drawable.
        var queue = Native.Send(device, Native.Selector("newCommandQueue"));
        try
        {
            var shown = RenderPaused(device, queue, new PausedFrame(pausedPixels, Width, Height, false));
            Assert.Equal(pausedPixels, shown);
        }
        finally
        {
            Native.SendVoid(queue, Native.Selector("release"));
        }

        MetalV2Presenter.ShowPausedFrame(null);
        Assert.False(MetalV2Presenter.PresentationPaused);
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(second, MetalV2Presenter.PresentedTextureForTests);
        Assert.Equal(0, MetalV2Presenter.PendingFrameCountForTests);
    }

    [Fact]
    public void AFrameThatIsNotBgraIsRefusedAsABlackPause()
    {
        Assert.False(MetalV2Presenter.IsValidPausedFrame(new PausedFrame(new byte[10], 2, 2, false)));
        Assert.True(MetalV2Presenter.IsValidPausedFrame(new PausedFrame(new byte[16], 2, 2, false)));
        MetalV2Presenter.ShowPausedFrame(new PausedFrame(new byte[10], 2, 2, false));
        Assert.True(MetalV2Presenter.PresentationPaused);
        MetalV2Presenter.ShowPausedFrame(null);
    }

    // An opaque gradient: every texel differs, so a misplaced or rescaled pixel shows.
    private static byte[] Pattern(int seed = 0)
    {
        var bytes = new byte[Width * Height * 4];
        for (var y = 0; y < Height; y++)
        {
            for (var x = 0; x < Width; x++)
            {
                var offset = (y * Width + x) * 4;
                bytes[offset] = (byte)(x * 4 + seed);
                bytes[offset + 1] = (byte)(y * 7 + seed * 3);
                bytes[offset + 2] = (byte)(x + y * 3 + seed * 5);
                bytes[offset + 3] = 0xFF;
            }
        }

        return bytes;
    }

    private static unsafe nint Upload(nint device, byte[] pixels)
    {
        var texture = MetalV2Presenter.CreateBgraTexture(device, Width, Height, Mtl.TextureUsageShaderRead, shared: true);
        Assert.NotEqual(0, texture);
        fixed (byte* bytes = pixels)
        {
            Native.SendReplaceRegion(
                texture,
                Native.Selector("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                new MtlRegion { Width = Width, Height = Height, Depth = 1 },
                0,
                (nint)bytes,
                Width * 4);
        }

        return texture;
    }

    private static byte[] RenderReference(nint device, nint queue, nint texture, bool hdr) =>
        Render(device, queue, encoder => MetalV2Presenter.EncodeFrameForTests(encoder, texture, Width, Height, hdr), hdr);

    private static byte[] RenderPaused(nint device, nint queue, PausedFrame paused) =>
        Render(device, queue, encoder => MetalV2Presenter.EncodePausedForTests(encoder, paused), false);

    // Into a BGRA8 target as a drawable of an SDR layer (with the layer in EDR the drawable is float: the reference is then
    // only used for the SDR case).
    private static byte[] Render(nint device, nint queue, Action<nint> draw, bool hdrLayer)
    {
        var target = MetalV2Presenter.CreateBgraTexture(device, Width, Height,
            Mtl.TextureUsageRenderTarget | Mtl.TextureUsageShaderRead, shared: true);
        var command = Native.Send(queue, Native.Selector("commandBuffer"));
        var pass = Native.Send(Native.Class("MTLRenderPassDescriptor"), Native.Selector("renderPassDescriptor"));
        var attachment = Native.SendAtIndex(
            Native.Send(pass, Native.Selector("colorAttachments")), Native.Selector("objectAtIndexedSubscript:"), 0);
        Native.SendVoid(attachment, Native.Selector("setTexture:"), target);
        Native.SendVoidNUInt(attachment, Native.Selector("setLoadAction:"), (nuint)Mtl.LoadActionClear);
        Native.SendVoidNUInt(attachment, Native.Selector("setStoreAction:"), (nuint)Mtl.StoreActionStore);
        var encoder = Native.Send(command, Native.Selector("renderCommandEncoderWithDescriptor:"), pass);
        if (!hdrLayer)
        {
            draw(encoder);
        }

        Native.SendVoid(encoder, Native.Selector("endEncoding"));
        Native.SendVoid(command, Native.Selector("commit"));
        Native.SendVoid(command, Native.Selector("waitUntilCompleted"));
        var pixels = new byte[Width * Height * 4];
        var handle = GCHandle.Alloc(pixels, GCHandleType.Pinned);
        try
        {
            SendGetBytes(target, Native.Selector("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
                handle.AddrOfPinnedObject(), Width * 4, new MtlRegion { Width = Width, Height = Height, Depth = 1 }, 0);
        }
        finally
        {
            handle.Free();
            Native.SendVoid(target, Native.Selector("release"));
        }

        return pixels;
    }

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern void SendGetBytes(nint receiver, nint selector, nint bytes, nuint bytesPerRow, MtlRegion region, nuint level);

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("The presenter's capture and pause run on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }
}

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class MetalSystemUiCollection
{
    public const string Name = "MetalSystemUi";
}
