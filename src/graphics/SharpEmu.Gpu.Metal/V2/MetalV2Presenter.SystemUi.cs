// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

// The system UI's side of the presenter (upstream #1212, VulkanVideoPresenter.Present.Pause.cs): frame capture for the
// pause menu's backdrop and screenshots, the paused frame shown while the menu is open, and the F12 GPU trace.
//
// Capture: the frame is drawn a second time, into a BGRA8 texture of the drawable's size with the SDR present pipelines,
// in the command buffer that presents it, before the overlays (upstream copies its swapchain image before it records its
// overlay layers and performance overlay, so neither is in a screenshot), and blitted into a shared buffer. The window
// thread looks at the command buffer's status on each pass and never waits for it; a pool thread copies the bytes out and
// the window thread hands them to the callbacks. A frame presented as HDR (a PQ flip on the EDR layer) is captured as its
// PQ code values with IsHdr set, the form Screenshots.ToneMapPq reads.
//
// Pause: while a paused frame is set no pending guest frame is promoted (the guest's flips wait, as behind a system
// dialog on hardware, and none is marked presented), the flip pacer sleeps, and the window shows the paused frame
// stretched to the drawable with the system overlay layers and the performance overlay over it, presented again only when
// that picture changes.
internal static partial class MetalV2Presenter
{
    private static readonly object _captureGate = new();
    private static Action<CapturedFrame?>? _captureRequests;
    private static MetalFrameReadback? _readback;
    private static int _readbacksCopying;
    private static readonly ConcurrentQueue<CapturedReadback> _capturedFrames = new();

    // A finished readback: ForRequests when the capture requests waiting at its start asked for it (otherwise only the
    // present probe did), ProbeSequence the guest frame it shows when the probe takes it (0: not for the probe), Viewport
    // where that frame lies in it.
    private readonly record struct CapturedReadback(
        CapturedFrame? Frame, long Epoch, long ProbeSequence, bool ForRequests, PresentViewport Viewport);

    private static long _readbackProbeSequence;
    private static bool _readbackForRequests;
    private static PresentViewport _readbackViewport;

    // Moves when the last waiting request is cancelled and when the presenter's system UI ends: a readback encoded for
    // an earlier epoch (still in flight or being copied) answers nobody, so a request made after a cancel, or a later
    // presenter in the same process, never gets a frame captured before it asked.
    private static long _captureEpoch;
    private static long _readbackEpoch;

    /// <summary>Readbacks dropped because their request was cancelled or their presenter ended first.</summary>
    internal static long CapturesStale;
    private static PausedFrame? _pausedFrame;
    private static PausedFrame? _pausedUploaded;
    private static nint _pausedTexture;
    private static int _pausedPresentedSignature;
    private static bool _pausedShown;
    private static int _gpuCaptureRequested;
    private static nint _gpuCaptureManager;
    private static long _gpuCaptureStopSequence;
    private static long _gpuCaptureDeadline;

    /// <summary>Captures handed to callbacks, captures that failed, paused-frame presents (diagnostics, tests).</summary>
    internal static long CapturesDelivered;
    internal static long CapturesFailed;
    internal static long PausedPresents;
    internal static long GpuCapturesRefused;

    /// <summary>Whether a paused frame stands in for the guest's frames.</summary>
    internal static bool PresentationPaused => Volatile.Read(ref _pausedFrame) is not null;

    /// <summary>The presenter's implementation of the system UI's seam.</summary>
    internal sealed class FrameCaptureService : IPresenterFrameCapture, IPresenterGpuCapture
    {
        internal static readonly FrameCaptureService Instance = new();

        public void RequestFrameCapture(Action<CapturedFrame?> callback) => MetalV2Presenter.RequestFrameCapture(callback);

        public void CancelFrameCapture(Action<CapturedFrame?> callback) => MetalV2Presenter.CancelFrameCapture(callback);

        public void ShowPausedFrame(PausedFrame? frame) => MetalV2Presenter.ShowPausedFrame(frame);

        public void RequestGpuCapture() => Interlocked.Exchange(ref _gpuCaptureRequested, 1);
    }

    internal static void RequestFrameCapture(Action<CapturedFrame?> callback)
    {
        ArgumentNullException.ThrowIfNull(callback);
        lock (_captureGate)
        {
            _captureRequests += callback;
        }
    }

    internal static void CancelFrameCapture(Action<CapturedFrame?> callback)
    {
        lock (_captureGate)
        {
            _captureRequests -= callback;
            if (_captureRequests is null)
            {
                _captureEpoch++;
            }
        }
    }

    internal static void ShowPausedFrame(PausedFrame? frame)
    {
        if (frame is not null && !IsValidPausedFrame(frame))
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] system_ui.paused_frame_refused: {frame.Width}x{frame.Height} with {frame.Pixels.Length} bytes " +
                "is not a BGRA8 frame; the presentation pauses on a black frame.");
            frame = new PausedFrame(new byte[4] { 0, 0, 0, 0xFF }, 1, 1, false);
        }

        _ = Interlocked.Exchange(ref _pausedFrame, frame);

        // The pacer sleeps while paused; on resume it promotes the frames that waited at once. There is no burst: the
        // guest is held by GuestExecutionPause (its clock too) while the menu is open, so only the flips it queued
        // before the pause wait, and the pacer schedules from the present time, not from a missed deadline.
        SignalFlipPacer();
    }

    internal static bool IsValidPausedFrame(PausedFrame frame) =>
        frame.Width is > 0 and <= MaxPausedFrameSide && frame.Height is > 0 and <= MaxPausedFrameSide &&
        frame.Pixels.Length == (long)frame.Width * frame.Height * 4;

    private const int MaxPausedFrameSide = 16384;

    private static bool CaptureWanted()
    {
        lock (_captureGate)
        {
            return _captureRequests is not null && ReadbackIdleLocked();
        }
    }

    // No readback encoded, being copied, or waiting for delivery: one at a time.
    private static bool ReadbackIdle()
    {
        lock (_captureGate)
        {
            return ReadbackIdleLocked();
        }
    }

    private static bool ReadbackIdleLocked() =>
        _readback is null && Volatile.Read(ref _readbacksCopying) == 0 && _capturedFrames.IsEmpty;

    // Window thread: draws the frame being presented into a capture texture in this command buffer, after the pass that
    // draws it into the drawable and before the commit (so it is always committed), and blits it into a shared buffer the window thread collects later.
    // forRequests: the waiting capture requests get it; probeSequence (not 0): the present probe gets it as that guest frame.
    private static void StartFrameReadback(nint commandBuffer, nint texture, uint width, uint height, bool pqSource, bool fill,
        long probeSequence = 0, bool forRequests = true, ulong sourceFormat = 0)
    {
        long epoch;
        lock (_captureGate)
        {
            epoch = _captureEpoch;
        }

        if (probeSequence != 0)
        {
            MetalPresentProbe.NoteAttempt(probeSequence);
        }

        if (texture == 0 || width == 0 || height == 0)
        {
            // Nothing presented yet: a black image is not the screen, so the capture fails.
            NoteReadbackFailed(forRequests, "no guest frame has been presented yet");
            _capturedFrames.Enqueue(new CapturedReadback(null, epoch, probeSequence, forRequests, default));
            return;
        }

        var viewport = PresentViewportFor(width, height, fill);

        var targetWidth = (int)_drawableWidth;
        var targetHeight = (int)_drawableHeight;
        var isHdr = pqSource && _layerHdrActive;
        var readback = MetalFrameReadback.Encode(_device, commandBuffer, targetWidth, targetHeight, isHdr,
            MetalV2HdrOutput.PqReferenceWhiteNits / 80f,
            encoder => EncodePresent(encoder, texture, width, height, pqSource, sdrTarget: true, fill: fill, sourceFormat: sourceFormat),
            out var error);
        if (readback is null)
        {
            NoteReadbackFailed(forRequests, error);
            _capturedFrames.Enqueue(new CapturedReadback(null, epoch, probeSequence, forRequests, viewport));
            return;
        }

        lock (_captureGate)
        {
            _readback = readback;
            _readbackEpoch = epoch;
            _readbackProbeSequence = probeSequence;
            _readbackForRequests = forRequests;
            _readbackViewport = viewport;
        }
    }

    // A readback that could not be encoded: a capture request's counts as a failed capture; the probe's only is reported.
    private static void NoteReadbackFailed(bool forRequests, string error)
    {
        if (forRequests)
        {
            Interlocked.Increment(ref CapturesFailed);
            Console.Error.WriteLine($"[METAL-V2][WARN] system_ui.capture_failed: {error}.");
        }
        else
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] present_probe readback failed: {error}.");
        }
    }

    // Window thread, each pass: a finished readback is copied out on a pool thread; a copied frame goes to the callbacks
    // waiting now, here, on the thread the in-process system menu runs on.
    private static void PollFrameReadback()
    {
        MetalFrameReadback? finished = null;
        var finishedTag = default(CapturedReadback);
        lock (_captureGate)
        {
            if (_readback is { IsComplete: true } readback)
            {
                finished = readback;
                finishedTag = new CapturedReadback(null, _readbackEpoch, _readbackProbeSequence, _readbackForRequests,
                    _readbackViewport);
                _readback = null;
                Interlocked.Increment(ref _readbacksCopying);
            }
        }

        if (finished is not null)
        {
            ThreadPool.QueueUserWorkItem(static state =>
            {
                var (readback, tag) = ((MetalFrameReadback, CapturedReadback))state!;
                CapturedFrame? frame = null;
                try
                {
                    frame = readback.TakeFrame(out var error);
                    if (frame is null)
                    {
                        Console.Error.WriteLine(tag.ForRequests
                            ? $"[METAL-V2][WARN] system_ui.capture_failed: {error}"
                            : $"[METAL-V2][WARN] present_probe readback failed: {error}");
                    }
                }
                finally
                {
                    readback.Dispose();
                    _capturedFrames.Enqueue(tag with { Frame = frame });
                    Interlocked.Decrement(ref _readbacksCopying);
                }
            }, (finished, finishedTag));
        }

        while (_capturedFrames.TryDequeue(out var captured))
        {
            var frame = captured.Frame;
            if (captured.ProbeSequence != 0 && frame is not null)
            {
                MetalPresentProbe.Offer(frame, captured.ProbeSequence, captured.Viewport);
            }

            if (!captured.ForRequests)
            {
                // Read back for the probe only: a request made since did not ask for a frame this old.
                continue;
            }
            Action<CapturedFrame?>? callbacks;
            lock (_captureGate)
            {
                if (captured.Epoch != _captureEpoch)
                {
                    // Captured for a request that was cancelled (or a presenter that ended) before it finished.
                    Interlocked.Increment(ref CapturesStale);
                    continue;
                }

                callbacks = _captureRequests;
                _captureRequests = null;
            }

            if (frame is null)
            {
                Interlocked.Increment(ref CapturesFailed);
            }
            else if (callbacks is not null)
            {
                Interlocked.Increment(ref CapturesDelivered);
            }

            PresenterFrameCapture.InvokeEach(callbacks, frame, "Metal presenter");
        }
    }

    /// <summary>Waits for an encoded readback and delivers it (tests: the window thread does this on its passes).</summary>
    internal static bool DeliverFrameReadbackForTests(TimeSpan timeout) => DeliverFrameReadback(timeout);

    // Window thread, at the presenter's end with the probe on: the readback of the last frame may still be in flight; it
    // gets a second to land, then the probe line is printed (stderr, before the GPU process's exit summary).
    private static void ReportPresentProbe()
    {
        if (!MetalPresentProbe.Enabled)
        {
            return;
        }

        try
        {
            using var pool = MetalAutoreleasePool.Enter();
            if (!DeliverFrameReadback(TimeSpan.FromSeconds(1)))
            {
                Console.Error.WriteLine("[METAL-V2][WARN] present_probe: the last readback did not finish within a second.");
            }
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] present_probe: the last readback failed: {exception.Message}");
        }

        Console.Error.WriteLine(MetalPresentProbe.Report(Volatile.Read(ref _shownGuestFrameSequence)));
    }

    private static bool DeliverFrameReadback(TimeSpan timeout)
    {
        var deadline = Environment.TickCount64 + (long)timeout.TotalMilliseconds;
        while (Environment.TickCount64 < deadline)
        {
            PollFrameReadback();
            lock (_captureGate)
            {
                if (_readback is null && Volatile.Read(ref _readbacksCopying) == 0 && _capturedFrames.IsEmpty)
                {
                    return true;
                }
            }

            Thread.Sleep(2);
        }

        return false;
    }

    // Window thread, while paused: the paused frame, the system layers and the performance overlay.
    private static void PresentPausedFrame(IMetalHostWindow window, PausedFrame paused)
    {
        _pausedShown = true;
        var captureWanted = CaptureWanted();
        var signature = HashCode.Combine(paused, _drawableWidth, _drawableHeight, _layerHdrActive,
            OverlayLayerOutput.Source.SystemVersion, _edrCurrentHeadroom);
        signature = signature == 0 ? 1 : signature;
        if (signature == _pausedPresentedSignature && !captureWanted && !PerfOverlayNeedsPresent())
        {
            Thread.Sleep(ReusedFrameSleepMilliseconds(HostVideoHost.DisplayRefreshRate));
            return;
        }

        if (!EnsurePausedTexture(paused))
        {
            Thread.Sleep(ReusedFrameSleepMilliseconds(HostVideoHost.DisplayRefreshRate));
            return;
        }

        var drawable = MetalNative.Send(_metalLayer, MetalNative.Selector("nextDrawable"));
        if (drawable == 0)
        {
            return;
        }

        var drawableTexture = MetalNative.Send(drawable, MetalNative.Selector("texture"));
        var commandBuffer = MetalNative.Send(_presentQueue, MetalNative.Selector("commandBuffer"));
        MetalMemoryTelemetry.CommandBuffers.Add();
        if (drawableTexture == 0 || commandBuffer == 0)
        {
            return;
        }

        var width = (uint)paused.Width;
        var height = (uint)paused.Height;
        var encoder = MetalNative.Send(
            commandBuffer, MetalNative.Selector("renderCommandEncoderWithDescriptor:"), CreateClearPass(drawableTexture));
        MetalMemoryTelemetry.RenderEncoders.Add();
        if (encoder == 0)
        {
            return;
        }

        EncodePresent(encoder, _pausedTexture, width, height, paused.IsHdr, fill: true);
        EncodeOverlayLayers(encoder, systemOnly: true);
        EncodePerfOverlay(encoder, window.ContentsScale);
        MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
        if (captureWanted)
        {
            // After the drawable's pass, in the same command buffer, which is always committed below.
            StartFrameReadback(commandBuffer, _pausedTexture, width, height, paused.IsHdr, fill: true);
        }

        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("presentDrawable:"), drawable);
        MetalMemoryTelemetry.Commits.Add();
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
        _pausedPresentedSignature = signature;
        Interlocked.Increment(ref PausedPresents);
    }

    // Window thread: leaving the pause, the guest's frame is presented again whatever the cache last saw.
    private static void LeavePausedPresentation()
    {
        if (!_pausedShown)
        {
            return;
        }

        _pausedShown = false;
        _pausedPresentedSignature = 0;
        PresentationCache.Invalidate();
    }

    private static unsafe bool EnsurePausedTexture(PausedFrame paused)
    {
        if (ReferenceEquals(_pausedUploaded, paused) && _pausedTexture != 0)
        {
            return true;
        }

        var texture = CreateBgraTexture(_device, paused.Width, paused.Height, Mtl.TextureUsageShaderRead, shared: true);
        if (texture == 0)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] system_ui.paused_frame_failed: no {paused.Width}x{paused.Height} texture.");
            return false;
        }

        fixed (byte* pixels = paused.Pixels)
        {
            MetalNative.SendReplaceRegion(
                texture,
                MetalNative.Selector("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                new MtlRegion { Width = (nuint)paused.Width, Height = (nuint)paused.Height, Depth = 1 },
                0,
                (nint)pixels,
                (nuint)(paused.Width * 4));
        }

        if (_pausedTexture != 0)
        {
            MetalNative.SendVoid(_pausedTexture, MetalNative.Selector("release"));
        }

        _pausedTexture = texture;
        _pausedUploaded = paused;
        return true;
    }

    internal static nint CreateBgraTexture(nint device, int width, int height, ulong usage, bool shared)
    {
        var descriptor = MetalNative.SendTextureDescriptor(
            MetalNative.Class("MTLTextureDescriptor"),
            MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            (nuint)MtlFormat.Bgra8Unorm,
            (nuint)width,
            (nuint)height,
            mipmapped: false);
        if (descriptor == 0)
        {
            return 0;
        }

        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setUsage:"), (nuint)usage);
        if (!shared)
        {
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setStorageMode:"), Mtl.StorageModePrivate);
        }

        return MetalNative.Send(device, MetalNative.Selector("newTextureWithDescriptor:"), descriptor);
    }

    // Window thread, at the presenter's end (and when a host is disposed mid-capture): every waiting callback is told no
    // frame comes, the readback and the paused texture are released, and the seam no longer names this presenter.
    private static void ReleaseSystemUiResources()
    {
        Action<CapturedFrame?>? callbacks;
        MetalFrameReadback? readback;
        lock (_captureGate)
        {
            callbacks = _captureRequests;
            _captureRequests = null;
            readback = _readback;
            _readback = null;
            _captureEpoch++;
        }

        readback?.Dispose();
        while (_capturedFrames.TryDequeue(out _))
        {
        }

        if (callbacks is not null)
        {
            Interlocked.Increment(ref CapturesFailed);
            Console.Error.WriteLine("[METAL-V2][WARN] system_ui.capture_failed: the presenter closed before the frame was read back.");
            PresenterFrameCapture.InvokeEach(callbacks, null, "Metal presenter");
        }

        if (_pausedTexture != 0)
        {
            MetalNative.SendVoid(_pausedTexture, MetalNative.Selector("release"));
            _pausedTexture = 0;
        }

        _pausedUploaded = null;
        _pausedPresentedSignature = 0;
        _pausedShown = false;
        StopGpuCapture("the presenter closed");
        if (ReferenceEquals(PresenterFrameCapture.Service, FrameCaptureService.Instance))
        {
            PresenterFrameCapture.Service = null;
        }
    }

    /// <summary>Tests: releases what <see cref="ReleaseSystemUiResources"/> releases at the presenter's end.</summary>
    internal static void ReleaseSystemUiResourcesForTests() => ReleaseSystemUiResources();

    /// <summary>Tests: whether a readback is encoded and not yet collected.</summary>
    internal static bool ReadbackInFlight
    {
        get
        {
            lock (_captureGate)
            {
                return _readback is not null || Volatile.Read(ref _readbacksCopying) != 0;
            }
        }
    }

    // ---- test hooks: the presenter's present path without a window ----

    /// <summary>Tests: the device, present pipelines and drawable size the window would give the presenter.</summary>
    internal static void ConfigurePresentForTests(nint device, int drawableWidth, int drawableHeight, bool layerHdr)
    {
        _device = device;
        if (_presentPipeline == 0 && !TryCreatePresentPipeline(device, out _presentPipeline, out var error))
        {
            throw new InvalidOperationException(error);
        }

        if (_presentLinearPipeline == 0 &&
            !TryCreatePresentPipeline(device, out _presentLinearPipeline, out error, fragmentEntry: "present_linear_fs"))
        {
            throw new InvalidOperationException(error);
        }

        if (_hdrPresentPipeline == 0 && !TryCreateHdrPresentPipeline(device, out _hdrPresentPipeline, out error))
        {
            throw new InvalidOperationException(error);
        }

        if (_presentSampler == 0)
        {
            _presentSampler = CreateLinearSampler(device);
        }

        _drawableWidth = drawableWidth;
        _drawableHeight = drawableHeight;
        _layerHdrActive = layerHdr;
    }

    /// <summary>Tests: the drawable's frame pass (as PresentFrame encodes it) into <paramref name="encoder"/>.</summary>
    internal static void EncodeFrameForTests(nint encoder, nint texture, uint width, uint height, bool pqSource, bool fill = false) =>
        EncodePresent(encoder, texture, width, height, pqSource, fill: fill);

    /// <summary>Tests: what PresentFrame encodes for a wanted capture.</summary>
    internal static void StartFrameReadbackForTests(nint commandBuffer, nint texture, uint width, uint height, bool pqSource) =>
        StartFrameReadback(commandBuffer, texture, width, height, pqSource, fill: false);

    /// <summary>Tests: what PresentFrame encodes when the present probe wants guest frame <paramref name="sequence"/>.</summary>
    internal static void StartProbeReadbackForTests(
        nint commandBuffer, nint texture, uint width, uint height, long sequence, bool forRequests) =>
        StartFrameReadback(commandBuffer, texture, width, height, pqSource: false, fill: false, sequence, forRequests);

    internal static bool ReadbackIdleForTests => ReadbackIdle();

    internal static bool CaptureWantedForTests => CaptureWanted();

    /// <summary>Tests: the paused frame's pass (texture upload and stretch) as PresentPausedFrame encodes it.</summary>
    internal static void EncodePausedForTests(nint encoder, PausedFrame paused)
    {
        if (!EnsurePausedTexture(paused))
        {
            throw new InvalidOperationException("The paused frame texture could not be made.");
        }

        EncodePresent(encoder, _pausedTexture, (uint)paused.Width, (uint)paused.Height, paused.IsHdr, fill: true);
    }

    /// <summary>Tests: a guest frame published as the GPU worker publishes one (the presenter takes the reference).</summary>
    internal static void PublishGuestFrameForTests(nint texture, uint width, uint height)
    {
        lock (_frameGate)
        {
            _pendingFrames.Enqueue(new PendingFrame(texture, width, height, 0, 0, false));
            _ = TryPromotePendingLocked();
        }
    }

    internal static void AdoptPendingFrameForTests() => AdoptPendingFrame();

    internal static nint PresentedTextureForTests
    {
        get
        {
            lock (_frameGate)
            {
                return _presentTexture;
            }
        }
    }

    internal static int PendingFrameCountForTests
    {
        get
        {
            lock (_frameGate)
            {
                return _pendingFrames.Count;
            }
        }
    }

    /// <summary>Tests: drops the presented and pending frames (releasing them) and the pause.</summary>
    internal static void ResetFramesForTests()
    {
        Volatile.Write(ref _pausedFrame, null);
        lock (_frameGate)
        {
            while (_pendingFrames.TryDequeue(out var frame))
            {
                MetalNative.SendVoid(frame.Texture, MetalNative.Selector("release"));
            }

            if (_presentTexture != 0)
            {
                MetalNative.SendVoid(_presentTexture, MetalNative.Selector("release"));
                _presentTexture = 0;
            }
        }
    }

    // ---- F12: a Metal GPU trace of the next frames (upstream's RenderDoc capture key) ----

    // Window thread, each non-paused pass, before the frame is encoded.
    private static void UpdateGpuCapture(long presentedSequence)
    {
        if (_gpuCaptureManager != 0)
        {
            if (presentedSequence >= Volatile.Read(ref _gpuCaptureStopSequence) || Environment.TickCount64 >= _gpuCaptureDeadline)
            {
                StopGpuCapture(null);
            }

            return;
        }

        if (Interlocked.Exchange(ref _gpuCaptureRequested, 0) == 0)
        {
            return;
        }

        var manager = MetalNative.Send(MetalNative.Class("MTLCaptureManager"), MetalNative.Selector("sharedCaptureManager"));
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLCaptureDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (manager == 0 || descriptor == 0)
        {
            RefuseGpuCapture("Metal has no capture manager here");
            return;
        }

        try
        {
            const nuint GpuTraceDocument = 2;
            if (!MetalNative.SendBool(manager, MetalNative.Selector("supportsDestination:"), (nint)GpuTraceDocument))
            {
                RefuseGpuCapture("GPU trace documents need MTL_CAPTURE_ENABLED=1 in the environment of the process that " +
                    "presents (the GPU process under the split)");
                return;
            }

            var directory = SharpEmu.Logging.SharpEmuPaths.UserPath("gputrace");
            Directory.CreateDirectory(directory);
            var path = Path.Combine(directory, $"{VideoOutBackendServices.GetApplicationTitleId()}_{DateTime.Now:yyyy-MM-dd_HH-mm-ss}.gputrace");
            var url = MetalNative.Send(MetalNative.Class("NSURL"), MetalNative.Selector("fileURLWithPath:"), MetalNative.NsString(path));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setCaptureObject:"), _device);
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setDestination:"), GpuTraceDocument);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setOutputURL:"), url);
            if (StartCaptureWithDescriptor(manager, MetalNative.Selector("startCaptureWithDescriptor:error:"), descriptor, out var error) == 0)
            {
                RefuseGpuCapture(MetalNative.DescribeError(error));
                return;
            }

            _gpuCaptureManager = manager;
            // The frame being drawn now and the next one, or two seconds when the guest presents nothing.
            Volatile.Write(ref _gpuCaptureStopSequence, presentedSequence + 2);
            _gpuCaptureDeadline = Environment.TickCount64 + 2000;
            Console.Error.WriteLine($"[METAL-V2][INFO] gpu_capture.started path=\"{path}\"");
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            RefuseGpuCapture(exception.Message);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        }
    }

    private static void StopGpuCapture(string? reason)
    {
        if (_gpuCaptureManager == 0)
        {
            return;
        }

        MetalNative.SendVoid(_gpuCaptureManager, MetalNative.Selector("stopCapture"));
        _gpuCaptureManager = 0;
        Console.Error.WriteLine($"[METAL-V2][INFO] gpu_capture.stopped{(reason is null ? string.Empty : $" ({reason})")}");
    }

    private static void RefuseGpuCapture(string reason)
    {
        Interlocked.Increment(ref GpuCapturesRefused);
        Console.Error.WriteLine($"[METAL-V2][WARN] gpu_capture.refused: {reason}.");
    }

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern byte StartCaptureWithDescriptor(nint receiver, nint selector, nint descriptor, out nint error);
}

/// <summary>
/// One presented frame read back: drawn into a BGRA8 texture of the drawable's size, then blitted into a shared buffer in
/// the same command buffer. Retains the command buffer to look at its status later; nothing waits on it.
/// </summary>
internal sealed class MetalFrameReadback : IDisposable
{
    private const nuint CommandBufferCompleted = 4;
    private const nuint CommandBufferError = 5;
    private static long _live;

    private nint _commandBuffer;
    private nint _texture;
    private nint _buffer;

    private MetalFrameReadback(nint commandBuffer, nint texture, nint buffer, int width, int height, bool isHdr, float sdrWhiteLevel)
    {
        _commandBuffer = commandBuffer;
        _texture = texture;
        _buffer = buffer;
        Width = width;
        Height = height;
        IsHdr = isHdr;
        SdrWhiteLevel = sdrWhiteLevel;
        Interlocked.Increment(ref _live);
    }

    /// <summary>Readbacks not yet disposed (tests: none may outlive a cancel or the presenter's end).</summary>
    internal static long Live => Interlocked.Read(ref _live);

    public int Width { get; }

    public int Height { get; }

    public bool IsHdr { get; }

    public float SdrWhiteLevel { get; }

    public bool IsComplete =>
        _commandBuffer == 0 || MetalV2Native.SendValue(_commandBuffer, MetalNative.Selector("status")) >= CommandBufferCompleted;

    /// <summary>
    /// Encodes the readback into <paramref name="commandBuffer"/> (not yet committed): a pass that clears the target to
    /// opaque black and runs <paramref name="drawFrame"/>, then the blit. Null, with the reason, when it cannot.
    /// </summary>
    public static MetalFrameReadback? Encode(nint device, nint commandBuffer, int width, int height, bool isHdr,
        float sdrWhiteLevel, Action<nint> drawFrame, out string error)
    {
        error = string.Empty;
        if (width <= 0 || height <= 0)
        {
            error = $"the drawable has no size ({width}x{height})";
            return null;
        }

        var bytes = (long)width * height * 4;
        var texture = MetalV2Presenter.CreateBgraTexture(device, width, height,
            Mtl.TextureUsageRenderTarget | Mtl.TextureUsageShaderRead, shared: false);
        var buffer = texture == 0
            ? 0
            : MetalNative.SendNewBuffer(device, MetalNative.Selector("newBufferWithLength:options:"), (nuint)bytes, 0);
        if (texture == 0 || buffer == 0)
        {
            if (texture != 0)
            {
                MetalNative.SendVoid(texture, MetalNative.Selector("release"));
            }

            error = $"no {width}x{height} capture texture or {bytes}-byte buffer";
            return null;
        }

        var pass = MetalNative.Send(
            MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("renderPassDescriptor"));
        var attachment = MetalNative.SendAtIndex(
            MetalNative.Send(pass, MetalNative.Selector("colorAttachments")),
            MetalNative.Selector("objectAtIndexedSubscript:"),
            0);
        MetalNative.SendVoid(attachment, MetalNative.Selector("setTexture:"), texture);
        MetalV2Native.SendVoidValue(attachment, MetalNative.Selector("setLoadAction:"), Mtl.LoadActionClear);
        MetalV2Native.SendVoidValue(attachment, MetalNative.Selector("setStoreAction:"), Mtl.StoreActionStore);
        MetalNative.SendVoidClearColor(
            attachment, MetalNative.Selector("setClearColor:"), new MtlClearColor { Red = 0, Green = 0, Blue = 0, Alpha = 1 });
        var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("renderCommandEncoderWithDescriptor:"), pass);
        if (encoder == 0)
        {
            MetalNative.SendVoid(texture, MetalNative.Selector("release"));
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
            error = "no render encoder for the capture";
            return null;
        }

        drawFrame(encoder);
        MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
        var blit = MetalNative.Send(commandBuffer, MetalNative.Selector("blitCommandEncoder"));
        MetalNative.SendCopyTextureToBufferOptions(
            blit,
            MetalNative.Selector(
                "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
                "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:"),
            texture, 0, 0, default,
            new MtlSize { Width = (nuint)width, Height = (nuint)height, Depth = 1 },
            buffer, 0, (nuint)(width * 4), (nuint)bytes, 0);
        MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
        MetalNative.Send(commandBuffer, MetalNative.Selector("retain"));
        return new MetalFrameReadback(commandBuffer, texture, buffer, width, height, isHdr, sdrWhiteLevel);
    }

    /// <summary>The frame once <see cref="IsComplete"/>; alpha forced opaque. Null when the command buffer failed.</summary>
    public CapturedFrame? TakeFrame(out string error)
    {
        error = string.Empty;
        if (_commandBuffer == 0 || _buffer == 0)
        {
            error = "the readback was released";
            return null;
        }

        var status = MetalV2Native.SendValue(_commandBuffer, MetalNative.Selector("status"));
        if (status != CommandBufferCompleted)
        {
            error = status == CommandBufferError
                ? $"the command buffer failed: {MetalNative.DescribeError(MetalNative.Send(_commandBuffer, MetalNative.Selector("error")))}"
                : $"the command buffer has not completed (status {status})";
            return null;
        }

        var pixels = new byte[checked(Width * Height * 4)];
        Marshal.Copy(MetalNative.Send(_buffer, MetalNative.Selector("contents")), pixels, 0, pixels.Length);
        for (var offset = 3; offset < pixels.Length; offset += 4)
        {
            pixels[offset] = 0xFF;
        }

        return new CapturedFrame(pixels, Width, Height, IsHdr, SdrWhiteLevel);
    }

    public void Dispose()
    {
        var commandBuffer = Interlocked.Exchange(ref _commandBuffer, 0);
        if (commandBuffer == 0)
        {
            return;
        }

        // The command buffer keeps what it references alive until it completes: releasing ours never frees memory the
        // GPU still writes.
        MetalNative.SendVoid(_texture, MetalNative.Selector("release"));
        MetalNative.SendVoid(_buffer, MetalNative.Selector("release"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("release"));
        _texture = 0;
        _buffer = 0;
        Interlocked.Decrement(ref _live);
    }
}
