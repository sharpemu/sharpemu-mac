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

/// <summary>
/// Process B's half of the system UI (protocol 20): the window's sink (<see cref="SystemUiWindow.Sink"/>) sends its menu
/// and screenshot keys, pointer events, fullscreen and performance overlay state and display scale to the guest process,
/// where the menu runs; A's requests (capture, paused frame, fullscreen, performance overlay) reach the presenter and the
/// window here. Fullscreen and the overlay are switched on the window thread (AppKit), at its next poll.
/// </summary>
internal sealed class SplitSystemUiWindow : ISystemUiWindowSink
{
    // B → A pieces: under the B → A ring's payload cap (a quarter of its 256 KiB). Each piece takes the shared outbound
    // lock on its own, so protections, replies and the window's records pass between them; only captured frames wait for
    // each other (A assembles one at a time).
    internal const int CapturedPiece = 64 * 1024;

    private readonly SplitWriter _writer;
    private readonly Action<string> _report;
    private readonly Action<CapturedFrame?> _onCaptured;
    private readonly ConcurrentQueue<Action> _windowWork = new();
    private readonly object _gate = new();
    private readonly object _sendLock = new();
    private Action? _toggleFullscreen;
    private Func<bool>? _isFullscreen;
    private int _sentFullscreen = -1;
    private int _sentPerformance = -1;
    private float _sentScale;
    private bool _captureRequested;
    private ulong _requestSerial;
    private volatile bool _paused;
    private FramePieceMessage _pending;
    private byte[]? _pixels;
    private uint _received;

    public SplitSystemUiWindow(SplitWriter writer, Action<string> report)
    {
        _writer = writer;
        _report = report;
        _onCaptured = OnCaptured;
    }

    /// <summary>Records sent to A, pieces included (tests).</summary>
    internal long RecordsSent;

    /// <summary>
    /// Tests: the presenter A's requests reach, instead of <see cref="PresenterFrameCapture"/> (in one test process the
    /// guest side's seam is the same static).
    /// </summary>
    internal IPresenterFrameCapture? PresenterOverride { get; set; }

    private void RequestCapture()
    {
        if (PresenterOverride is { } presenter)
        {
            presenter.RequestFrameCapture(_onCaptured);
        }
        else
        {
            PresenterFrameCapture.RequestFrameCapture(_onCaptured);
        }
    }

    private void CancelCapture()
    {
        if (PresenterOverride is { } presenter)
        {
            presenter.CancelFrameCapture(_onCaptured);
        }
        else
        {
            PresenterFrameCapture.CancelFrameCapture(_onCaptured);
        }
    }

    /// <summary>Whether the presenter here shows A's paused frame (the menu is open in A).</summary>
    public bool IsMenuOpen => _paused;

    public void Attach(Action toggleFullscreen, Func<bool> isFullscreen)
    {
        _toggleFullscreen = toggleFullscreen;
        _isFullscreen = isFullscreen;
        Volatile.Write(ref _sentFullscreen, -1);
        Volatile.Write(ref _sentPerformance, -1);
    }

    public void Detach()
    {
        _toggleFullscreen = null;
        _isFullscreen = null;
    }

    // The window thread, each pass: A's window requests, then the state A shows in the menu, sent when it changed.
    public void Poll(long timestamp)
    {
        while (_windowWork.TryDequeue(out var work))
        {
            work();
        }

        var fullscreen = _isFullscreen?.Invoke() == true ? 1 : 0;
        if (Interlocked.Exchange(ref _sentFullscreen, fullscreen) != fullscreen)
        {
            SendNotice(GpuSplitNotice.FullscreenState, fullscreen == 1 ? "1" : "0");
        }

        var performance = PerfOverlay.Enabled ? 1 : 0;
        if (Interlocked.Exchange(ref _sentPerformance, performance) != performance)
        {
            SendNotice(GpuSplitNotice.PerformanceOverlayState, performance == 1 ? "1" : "0");
        }
    }

    public void ToggleMenu() => SendNotice(GpuSplitNotice.ToggleSystemMenu);

    public void TakeScreenshot(ScreenshotTrigger trigger) => SendNotice(GpuSplitNotice.TakeScreenshot);

    public void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight)
    {
        var message = new SystemMenuPointerMessage
        {
            Action = (uint)action,
            X = x,
            Y = y,
            WindowWidth = windowWidth,
            WindowHeight = windowHeight,
        };
        if (_writer.Write(GpuRemoteMessage.SystemMenuPointer, in message))
        {
            Interlocked.Increment(ref RecordsSent);
        }
    }

    public void SetHostDisplayScale(float scale)
    {
        // Banners painted here (none today) and there follow the window's screen.
        OverlayStyle.HostDisplayScale = scale;
        if (scale != _sentScale)
        {
            _sentScale = scale;
            SendNotice(GpuSplitNotice.HostDisplayScale, scale.ToString("R", CultureInfo.InvariantCulture));
        }
    }

    private void SendNotice(GpuSplitNotice kind, string? text = null)
    {
        var notice = new VideoOutNoticeMessage { Kind = (uint)kind };
        var bytes = System.Text.Encoding.UTF8.GetBytes(text ?? string.Empty);
        notice.TextLength = (uint)bytes.Length;
        if (_writer.Write(GpuRemoteMessage.VideoOutNotice, in notice, bytes))
        {
            Interlocked.Increment(ref RecordsSent);
        }
    }

    // ---- A → B, on the ring thread ----

    public void TakeRequest(in SystemUiRequestMessage message)
    {
        switch ((GpuSplitSystemUiRequest)message.Kind)
        {
            case GpuSplitSystemUiRequest.CaptureFrame:
                lock (_gate)
                {
                    _requestSerial = message.Serial;
                    if (_captureRequested)
                    {
                        return;
                    }

                    _captureRequested = true;
                }

                RequestCapture();
                break;
            case GpuSplitSystemUiRequest.CancelCapture:
                lock (_gate)
                {
                    if (!_captureRequested)
                    {
                        return;
                    }

                    _captureRequested = false;
                }

                CancelCapture();
                break;
            case GpuSplitSystemUiRequest.ClearPausedFrame:
                _pixels = null;
                ShowPaused(null);
                break;
            case GpuSplitSystemUiRequest.ToggleFullscreen:
                _windowWork.Enqueue(() => _toggleFullscreen?.Invoke());
                break;
            case GpuSplitSystemUiRequest.TogglePerformanceOverlay:
                _windowWork.Enqueue(PerfOverlay.Toggle);
                break;
            default:
                _report($"A system UI request names kind {message.Kind}; it is ignored.");
                break;
        }
    }

    /// <summary>One <see cref="GpuRemoteMessage.PausedFrame"/> piece, on the ring thread (pieces arrive back to back).</summary>
    public void TakePausedPiece(ReadOnlySpan<byte> payload)
    {
        var header = GpuSplitWire.Read<FramePieceMessage>(payload);
        var piece = payload[Unsafe.SizeOf<FramePieceMessage>()..];
        if (!FramePieceMessage.IsValidFrame(header))
        {
            _report($"A paused frame's size {header.Width}x{header.Height} does not match its {header.TotalBytes} bytes; it is dropped.");
            _pixels = null;
            return;
        }

        if (header.Offset == 0)
        {
            _pending = header;
            _pixels = new byte[header.TotalBytes];
            _received = 0;
        }
        else if (_pixels is null || _pending.TotalBytes != header.TotalBytes || _received != header.Offset)
        {
            _report("A paused frame piece arrived out of order; the frame is dropped.");
            _pixels = null;
            return;
        }

        if ((ulong)header.Offset + (ulong)piece.Length > header.TotalBytes)
        {
            throw new InvalidDataException("A paused frame piece reaches past its frame.");
        }

        piece.CopyTo(_pixels!.AsSpan((int)header.Offset));
        _received = header.Offset + (uint)piece.Length;
        if (_received != header.TotalBytes)
        {
            return;
        }

        var frame = new PausedFrame(_pixels, (int)header.Width, (int)header.Height, header.IsHdr != 0);
        _pixels = null;
        ShowPaused(frame);
    }

    private void ShowPaused(PausedFrame? frame)
    {
        _paused = frame is not null;
        if (PresenterOverride is { } presenter)
        {
            presenter.ShowPausedFrame(frame);
        }
        else
        {
            PresenterFrameCapture.ShowPausedFrame(frame);
        }
    }

    // The presenter's callback, on the window thread: the frame is sent from a pool thread, so the window thread never
    // waits on the ring.
    private void OnCaptured(CapturedFrame? frame)
    {
        ulong serial;
        lock (_gate)
        {
            _captureRequested = false;
            serial = _requestSerial;
        }

        ThreadPool.QueueUserWorkItem(_ => SendCapturedFrame(frame, serial));
    }

    internal void SendCapturedFrame(CapturedFrame? frame, ulong serial)
    {
        lock (_sendLock)
        {
            if (frame is null || frame.Pixels.Length == 0)
            {
                var none = new FramePieceMessage { Serial = serial };
                if (_writer.Write(GpuRemoteMessage.CapturedFrame, in none))
                {
                    Interlocked.Increment(ref RecordsSent);
                }

                return;
            }

            for (var offset = 0; offset < frame.Pixels.Length; offset += CapturedPiece)
            {
                var length = Math.Min(CapturedPiece, frame.Pixels.Length - offset);
                var header = new FramePieceMessage
                {
                    Width = (uint)frame.Width,
                    Height = (uint)frame.Height,
                    IsHdr = frame.IsHdr ? 1u : 0u,
                    SdrWhiteLevel = frame.SdrWhiteLevel,
                    TotalBytes = (uint)frame.Pixels.Length,
                    Offset = (uint)offset,
                    Serial = serial,
                };
                if (!_writer.Write(GpuRemoteMessage.CapturedFrame, in header, frame.Pixels.AsSpan(offset, length)))
                {
                    _report($"A captured frame could not be sent to the guest process (piece at {offset}); its screenshot fails there.");
                    return;
                }

                Interlocked.Increment(ref RecordsSent);
            }
        }
    }

    /// <summary>The session ended: the presenter shows the guest's frames again and keeps no capture for A.</summary>
    public void Close()
    {
        bool requested;
        lock (_gate)
        {
            requested = _captureRequested;
            _captureRequested = false;
        }

        if (requested)
        {
            CancelCapture();
        }

        if (_paused)
        {
            ShowPaused(null);
        }
    }
}
