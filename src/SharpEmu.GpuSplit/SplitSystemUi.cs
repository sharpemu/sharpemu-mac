// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;
using SharpEmu.GpuRemote;
using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.SystemUi;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.GpuSplit;

/// <summary>What the guest process's system UI half drives: the menu and screenshots (tests record instead).</summary>
internal interface ISystemUiTarget
{
    void Attach(ISystemMenuHost host);

    void Detach();

    void Poll(long timestamp);

    void ToggleMenu();

    /// <summary>Closes the menu if it is open (its paused frame could not reach the GPU process).</summary>
    void CloseMenu();

    void TakeScreenshot();

    void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight);

    void SetHostDisplayScale(float scale);
}

internal sealed class SystemMenuTarget : ISystemUiTarget
{
    public static readonly SystemMenuTarget Instance = new();

    public void Attach(ISystemMenuHost host) => SystemMenu.AttachWindow(host);

    public void Detach() => SystemMenu.DetachWindow();

    public void Poll(long timestamp) => SystemMenu.Poll(timestamp);

    public void ToggleMenu() => SystemMenu.Toggle();

    public void CloseMenu()
    {
        if (SystemMenu.IsOpen)
        {
            SystemMenu.Toggle();
        }
    }

    public void TakeScreenshot() => Screenshots.Take(ScreenshotTrigger.Keyboard);

    public void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight) =>
        SystemMenu.Pointer(action, x, y, windowWidth, windowHeight);

    public void SetHostDisplayScale(float scale) => OverlayStyle.HostDisplayScale = scale;
}

/// <summary>
/// Process A's half of the system UI (protocol 20). The pause menu, screenshots and their files live here with the
/// guest; the window, the presenter and the keys live in the GPU process. This is the presenter seam here
/// (<see cref="PresenterFrameCapture.Service"/>: captures and the paused frame cross to B) and the window the menu is
/// attached to (fullscreen and the performance overlay are B's). Everything the menu does runs on one thread of its own,
/// as in one process it runs on the window thread: B's key notices, pointer events and captured frames are queued to it.
/// </summary>
internal sealed class SplitSystemUi : IPresenterFrameCapture, ISystemMenuHost, IDisposable
{
    // A → B pieces: under the A → B ring's payload cap, as the overlay layers'.
    internal const int PausedPiece = 256 * 1024;

    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(8);

    private readonly SplitWriter _writer;
    private readonly ISystemUiTarget _target;
    private readonly Action<string> _report;
    private readonly object _gate = new();
    private readonly ConcurrentQueue<Action> _work = new();
    private readonly AutoResetEvent _wake = new(false);
    private Action<CapturedFrame?>? _callbacks;
    private ulong _requestSerial;
    private bool _fullscreen;
    private bool _performanceOverlay;
    private FramePieceMessage _pending;
    private byte[]? _pixels;
    private uint _received;
    private readonly object _sendLock = new();
    private SharpEmu.HLE.Host.HostHelperThread? _thread;
    private volatile bool _started;
    private volatile bool _stopping;
    private int _disposed;

    public SplitSystemUi(SplitWriter writer, ISystemUiTarget target, Action<string> report)
    {
        _writer = writer;
        _target = target;
        _report = report;
    }

    /// <summary>Records sent to B, pieces included (tests).</summary>
    internal long RecordsSent { get; private set; }

    /// <summary>Tests: called on the sender after each paused-frame piece is written, with the pieces written so far.</summary>
    internal Action<int>? AfterPausedPieceForTests { get; set; }

    internal bool Running => _thread is not null && !_stopping;

    /// <summary>Events from B dropped because the session had ended (they would reopen a menu nothing closes).</summary>
    internal long EventsDropped;

    /// <summary>Paused frames that could not be sent to B.</summary>
    internal long PausedFramesFailed;

    /// <summary>The menu's thread has detached the menu and answered the last capture (tests).</summary>
    internal readonly ManualResetEventSlim Finished = new(false);

    /// <summary>Runs after each menu poll on the menu's thread (the session's input half: the menu opening frees the mouse).</summary>
    internal Action? PollHook { get; set; }

    /// <summary>Starts the menu's thread and attaches B's window to the menu; captures go through this from now on.</summary>
    public void Start()
    {
        PresenterFrameCapture.Service = this;
        _started = true;
        _thread = SharpEmu.HLE.Host.HostHelperThread.Start("SharpEmu split system UI", 1024 * 1024, Run);
    }

    private void Run()
    {
        _target.Attach(this);
        var failures = 0;
        while (!_stopping)
        {
            Drain();
            try
            {
                _target.Poll(System.Diagnostics.Stopwatch.GetTimestamp());
                PollHook?.Invoke();
            }
            catch (Exception exception)
            {
                // The menu must not take the guest process down; each failure is counted, the first ones reported.
                if (++failures <= 8)
                {
                    Console.Error.WriteLine($"[GPU-SPLIT][ERROR] The system menu's poll failed ({failures}): {exception}");
                }
            }

            _ = _wake.WaitOne(PollInterval);
        }

        Finish();
    }

    // The menu's thread, once the session ends: every menu call stays on this thread, so nothing races the detach. The
    // capture still waited for is answered with no frame, events not run yet are dropped, then the menu detaches (its
    // guest pause and clock hold end with it). Dispose only signals and waits; a poll stuck past its wait still ends here.
    private void Finish()
    {
        Action<CapturedFrame?>? callbacks;
        lock (_gate)
        {
            callbacks = _callbacks;
            _callbacks = null;
        }

        try
        {
            PresenterFrameCapture.InvokeEach(callbacks, null, "split system UI");
            while (_work.TryDequeue(out _))
            {
                Interlocked.Increment(ref EventsDropped);
            }

            _target.Detach();
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[GPU-SPLIT][ERROR] The system menu's detach failed: {exception}");
        }
        finally
        {
            Finished.Set();
        }
    }

    private void Drain()
    {
        while (_work.TryDequeue(out var work))
        {
            try
            {
                work();
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine($"[GPU-SPLIT][ERROR] A system UI event failed: {exception}");
            }
        }
    }

    // On the menu's thread; at once when it was never started (tests, a session without the globals); dropped once the
    // session ended, since nothing would close a menu opened then.
    private void Dispatch(Action work)
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            if (Interlocked.Increment(ref EventsDropped) <= 4)
            {
                _report("A system UI event arrived after the session ended; it is dropped.");
            }

            return;
        }

        if (!_started)
        {
            work();
            return;
        }

        _work.Enqueue(work);
        _wake.Set();
    }

    // ---- B → A ----

    /// <summary>A system UI notice from B, on the inbound thread.</summary>
    public void TakeNotice(GpuSplitNotice kind, string text)
    {
        switch (kind)
        {
            case GpuSplitNotice.ToggleSystemMenu:
                Dispatch(_target.ToggleMenu);
                break;
            case GpuSplitNotice.TakeScreenshot:
                Dispatch(_target.TakeScreenshot);
                break;
            case GpuSplitNotice.FullscreenState:
                Volatile.Write(ref _fullscreen, text == "1");
                break;
            case GpuSplitNotice.PerformanceOverlayState:
                Volatile.Write(ref _performanceOverlay, text == "1");
                break;
            case GpuSplitNotice.HostDisplayScale:
                if (float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var scale) &&
                    scale > 0 && float.IsFinite(scale))
                {
                    Dispatch(() => _target.SetHostDisplayScale(scale));
                }
                else
                {
                    _report($"The GPU process sent a display scale that is not one: '{text}'.");
                }

                break;
        }
    }

    public static bool IsSystemUiNotice(GpuSplitNotice kind) =>
        kind is >= GpuSplitNotice.ToggleSystemMenu and <= GpuSplitNotice.HostDisplayScale;

    /// <summary>A <see cref="GpuRemoteMessage.SystemMenuPointer"/> record, on the inbound thread.</summary>
    public void TakePointer(ReadOnlySpan<byte> payload)
    {
        var message = GpuSplitWire.Read<SystemMenuPointerMessage>(payload);
        if (message.Action > (uint)SystemMenuPointer.WheelDown)
        {
            _report($"A system menu pointer record names action {message.Action}; it is dropped.");
            return;
        }

        Dispatch(() => _target.Pointer(
            (SystemMenuPointer)message.Action, message.X, message.Y, message.WindowWidth, message.WindowHeight));
    }

    /// <summary>One <see cref="GpuRemoteMessage.CapturedFrame"/> piece, on the inbound thread (pieces arrive back to back).</summary>
    public void TakeCapturedPiece(ReadOnlySpan<byte> payload)
    {
        var header = GpuSplitWire.Read<FramePieceMessage>(payload);
        var piece = payload[Unsafe.SizeOf<FramePieceMessage>()..];
        if (header.TotalBytes == 0)
        {
            _pixels = null;
            Deliver(header.Serial, null);
            return;
        }

        if (!FramePieceMessage.IsValidFrame(header))
        {
            _report($"A captured frame's size {header.Width}x{header.Height} does not match its {header.TotalBytes} bytes; it is dropped.");
            _pixels = null;
            Deliver(header.Serial, null);
            return;
        }

        if (header.Offset == 0)
        {
            _pending = header;
            _pixels = new byte[header.TotalBytes];
            _received = 0;
        }
        else if (_pixels is null || _pending.Serial != header.Serial || _pending.TotalBytes != header.TotalBytes ||
                 _received != header.Offset)
        {
            _report("A captured frame piece arrived out of order; the frame is dropped.");
            _pixels = null;
            Deliver(header.Serial, null);
            return;
        }

        if ((ulong)header.Offset + (ulong)piece.Length > header.TotalBytes)
        {
            throw new InvalidDataException("A captured frame piece reaches past its frame.");
        }

        piece.CopyTo(_pixels!.AsSpan((int)header.Offset));
        _received = header.Offset + (uint)piece.Length;
        if (_received != header.TotalBytes)
        {
            return;
        }

        var frame = new CapturedFrame(_pixels, (int)header.Width, (int)header.Height, header.IsHdr != 0, header.SdrWhiteLevel);
        _pixels = null;
        Deliver(header.Serial, frame);
    }

    // A frame for an older request (cancelled, then asked again) is left: B answers the newer request with a later frame.
    private void Deliver(ulong serial, CapturedFrame? frame)
    {
        Action<CapturedFrame?>? callbacks;
        lock (_gate)
        {
            if (serial != _requestSerial || _callbacks is null)
            {
                return;
            }

            callbacks = _callbacks;
            _callbacks = null;
        }

        Dispatch(() => PresenterFrameCapture.InvokeEach(callbacks, frame, "split system UI"));
    }

    // ---- the presenter seam (A → B) ----

    public void RequestFrameCapture(Action<CapturedFrame?> callback)
    {
        ArgumentNullException.ThrowIfNull(callback);
        ulong serial;
        lock (_gate)
        {
            var first = _callbacks is null;
            _callbacks += callback;
            if (!first)
            {
                return;
            }

            serial = ++_requestSerial;
        }

        if (!SendRequest(GpuSplitSystemUiRequest.CaptureFrame, serial))
        {
            Deliver(serial, null);
        }
    }

    public void CancelFrameCapture(Action<CapturedFrame?> callback)
    {
        bool none;
        lock (_gate)
        {
            if (_callbacks is null)
            {
                return;
            }

            _callbacks -= callback;
            none = _callbacks is null;
        }

        if (none)
        {
            _ = SendRequest(GpuSplitSystemUiRequest.CancelCapture, 0);
        }
    }

    public void ShowPausedFrame(PausedFrame? frame)
    {
        if (frame is null)
        {
            lock (_sendLock)
            {
                _ = SendRequest(GpuSplitSystemUiRequest.ClearPausedFrame, 0);
            }

            return;
        }

        if (frame.Width <= 0 || frame.Height <= 0 || frame.Pixels.Length != (long)frame.Width * frame.Height * 4)
        {
            _report($"A paused frame of {frame.Width}x{frame.Height} with {frame.Pixels.Length} bytes is not BGRA8; it is not sent.");
            return;
        }

        // The frame's pieces follow each other (one paused frame sender at a time, the clear included), but each piece takes
        // the shared outbound lock on its own, so guest GPU traffic and other records pass between them.
        lock (_sendLock)
        {
            for (var offset = 0; offset < frame.Pixels.Length; offset += PausedPiece)
            {
                var length = Math.Min(PausedPiece, frame.Pixels.Length - offset);
                var header = new FramePieceMessage
                {
                    Width = (uint)frame.Width,
                    Height = (uint)frame.Height,
                    IsHdr = frame.IsHdr ? 1u : 0u,
                    TotalBytes = (uint)frame.Pixels.Length,
                    Offset = (uint)offset,
                };
                if (!_writer.Write(GpuRemoteMessage.PausedFrame, in header, frame.Pixels.AsSpan(offset, length)))
                {
                    // B keeps showing the game while the menu here would hold the guest: the menu closes.
                    Interlocked.Increment(ref PausedFramesFailed);
                    _report($"The paused frame could not be sent to the GPU process (piece at {offset}); the system menu closes.");
                    Dispatch(_target.CloseMenu);
                    return;
                }

                RecordsSent++;
                AfterPausedPieceForTests?.Invoke(offset / PausedPiece + 1);
            }
        }
    }

    private bool SendRequest(GpuSplitSystemUiRequest kind, ulong serial)
    {
        var message = new SystemUiRequestMessage { Kind = (uint)kind, Serial = serial };
        if (!_writer.Write(GpuRemoteMessage.SystemUiRequest, in message))
        {
            _report($"The system UI request {kind} could not be sent to the GPU process.");
            return false;
        }

        RecordsSent++;
        return true;
    }

    // ---- the window, in B ----

    public void ToggleFullscreen()
    {
        // Shown at once; B's next state notice confirms it.
        Volatile.Write(ref _fullscreen, !Volatile.Read(ref _fullscreen));
        _ = SendRequest(GpuSplitSystemUiRequest.ToggleFullscreen, 0);
    }

    public bool IsFullscreen => Volatile.Read(ref _fullscreen);

    public void TogglePerformanceOverlay()
    {
        Volatile.Write(ref _performanceOverlay, !Volatile.Read(ref _performanceOverlay));
        _ = SendRequest(GpuSplitSystemUiRequest.TogglePerformanceOverlay, 0);
    }

    public bool PerformanceOverlayEnabled => Volatile.Read(ref _performanceOverlay);

    /// <summary>
    /// The session ended or B was lost: the seam stops naming this first (so the menu's close below sends nothing to a GPU
    /// process that may be gone), the menu's thread ends, the menu detaches (its guest pause and clock hold end with it)
    /// and a capture still waited for is answered with no frame.
    /// </summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        if (ReferenceEquals(PresenterFrameCapture.Service, this))
        {
            PresenterFrameCapture.Service = null;
        }

        _stopping = true;
        _wake.Set();
        var thread = _thread;
        if (!_started || thread is null)
        {
            // Never started: nothing attached, no thread; a waiting capture is answered here.
            Action<CapturedFrame?>? callbacks;
            lock (_gate)
            {
                callbacks = _callbacks;
                _callbacks = null;
            }

            PresenterFrameCapture.InvokeEach(callbacks, null, "split system UI");
            Finished.Set();
            return;
        }

        // The menu's thread finishes (answers, detaches) as its loop ends; on that thread itself, after this returns.
        if (!thread.IsCurrentThread && !thread.Join(TimeSpan.FromSeconds(2)))
        {
            _report("The system menu's thread is still busy after 2 s; it detaches the menu when its current call returns.");
        }
    }
}
