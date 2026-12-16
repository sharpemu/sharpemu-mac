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
/// <para>
/// The window thread never writes to the ring: its records are queued and written, in the order they were made, by one
/// sender thread (<see cref="SendWindowRecords"/>), so a full ring (A not reading while the menu is open) or another writer
/// waiting on it never holds the window's event handling.
/// </para>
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
    private readonly object _outGate = new();
    private readonly List<WindowRecord> _outbox = [];
    private Thread? _sender;
    private bool _closed;

    // A record the window made, waiting for the sender: a menu pointer event or a notice.
    private readonly record struct WindowRecord(GpuSplitNotice Kind, string Text, SystemMenuPointerMessage Pointer, bool IsPointer)
    {
        public bool IsPointerMove => IsPointer && Pointer.Action == (uint)SystemMenuPointer.Move;

        // A state A only needs the newest value of.
        public bool IsState => !IsPointer && Kind is GpuSplitNotice.FullscreenState
            or GpuSplitNotice.PerformanceOverlayState or GpuSplitNotice.HostDisplayScale
            or GpuSplitNotice.DisplayRefreshRate;
    }

    public SplitSystemUiWindow(SplitWriter writer, Action<string> report)
    {
        _writer = writer;
        _report = report;
        _onCaptured = OnCaptured;
    }

    /// <summary>Records sent to A, pieces included (tests).</summary>
    internal long RecordsSent;

    /// <summary>Tests: the window's records queued for the sender (a record that replaced a queued one is not counted).</summary>
    internal long WindowRecordsQueued;

    /// <summary>Tests: the window's records the sender has taken from the queue to write.</summary>
    internal long WindowRecordsTaken;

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
        Enqueue(new WindowRecord(default, string.Empty, message, IsPointer: true));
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

    private void SendNotice(GpuSplitNotice kind, string? text = null) =>
        Enqueue(new WindowRecord(kind, text ?? string.Empty, default, IsPointer: false));

    /// <summary>The longest text one notice carries, in UTF-8 bytes.</summary>
    internal const int MaxNoticeTextBytes = 4096;

    /// <summary>
    /// The window's other notices for A (typed text, the display's refresh rate): queued behind the records made before
    /// them and written by the sender, like the menu's own. Typed text is never folded: every piece arrives, in order.
    /// Text past <see cref="MaxNoticeTextBytes"/> is cut at a character boundary.
    /// </summary>
    internal void QueueNotice(GpuSplitNotice kind, string text)
    {
        while (System.Text.Encoding.UTF8.GetByteCount(text) > MaxNoticeTextBytes)
        {
            var cut = text.Length - 1;
            if (cut > 0 && char.IsLowSurrogate(text[cut]) && char.IsHighSurrogate(text[cut - 1]))
            {
                cut--;
            }

            text = text[..cut];
        }

        SendNotice(kind, text);
    }

    /// <summary>
    /// The window thread's side: the record is queued and the sender woken, nothing more. Every key press (menu,
    /// screenshot), click and wheel step is queued once and written once, in order, however long a write before it is
    /// stuck. Only what A needs just the newest of is folded: a pointer move right after a queued move replaces it (a
    /// click or wheel step between two moves keeps both), and a state notice (fullscreen, overlay, display scale) replaces
    /// a queued one of its kind and goes to the end of the queue, after the records made before it.
    /// </summary>
    private void Enqueue(WindowRecord record)
    {
        lock (_outGate)
        {
            if (_closed)
            {
                return;
            }

            if (record.IsPointerMove && _outbox.Count != 0 && _outbox[^1].IsPointerMove)
            {
                _outbox[^1] = record;
                return;
            }

            if (record.IsState)
            {
                var queued = _outbox.FindIndex(other => other.IsState && other.Kind == record.Kind);
                if (queued >= 0)
                {
                    _outbox.RemoveAt(queued);
                    _outbox.Add(record);
                    return;
                }
            }

            _outbox.Add(record);
            Interlocked.Increment(ref WindowRecordsQueued);
            if (_sender is null)
            {
                // Started on first use, so a session without a window starts no thread.
                _sender = new Thread(SendWindowRecords) { IsBackground = true, Name = "SharpEmu GPU split window system UI" };
                _sender.Start();
            }

            Monitor.Pulse(_outGate);
        }
    }

    /// <summary>
    /// The one thread that writes the window's records: the oldest is taken under the lock and written outside it, so
    /// the window thread can queue more while a write waits on the ring. One writer keeps them in the order they were
    /// queued. It ends when the guest process is gone (<see cref="PeerLost"/>); a write in progress finishes first.
    /// </summary>
    private void SendWindowRecords()
    {
        while (true)
        {
            WindowRecord record;
            lock (_outGate)
            {
                while (!_closed && _outbox.Count == 0)
                {
                    Monitor.Wait(_outGate);
                }

                if (_closed)
                {
                    return;
                }

                record = _outbox[0];
                _outbox.RemoveAt(0);
                Interlocked.Increment(ref WindowRecordsTaken);
            }

            bool written;
            if (record.IsPointer)
            {
                var pointer = record.Pointer;
                written = _writer.Write(GpuRemoteMessage.SystemMenuPointer, in pointer);
            }
            else
            {
                var notice = new VideoOutNoticeMessage { Kind = (uint)record.Kind };
                var bytes = System.Text.Encoding.UTF8.GetBytes(record.Text);
                notice.TextLength = (uint)bytes.Length;
                written = _writer.Write(GpuRemoteMessage.VideoOutNotice, in notice, bytes);
            }

            if (written)
            {
                Interlocked.Increment(ref RecordsSent);
            }
        }
    }

    /// <summary>
    /// The guest process is gone: the window's records not written yet are dropped (nothing reads them any more) and the
    /// sender ends. The ring's writer is closed after this.
    /// </summary>
    public void PeerLost()
    {
        lock (_outGate)
        {
            _closed = true;
            _outbox.Clear();
            Monitor.PulseAll(_outGate);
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
