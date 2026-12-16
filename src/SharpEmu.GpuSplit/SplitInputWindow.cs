// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using SharpEmu.GpuRemote;
using SharpEmu.Libs.Pad;

namespace SharpEmu.GpuSplit;

/// <summary>
/// Sums relative mouse motion between records: a high-polling mouse sends 1000+ events a second, the ring gets at most one
/// record per <see cref="MinIntervalTicks"/>. The sum is kept in doubles and what a record's floats could not carry stays
/// for the next one, so the total displacement A sees equals the window's.
/// </summary>
internal sealed class MouseMotionCoalescer(long minIntervalTicks)
{
    private double _x;
    private double _y;
    private long _timestamp;
    private uint _events;
    private long _lastTaken = long.MinValue / 2;

    public long MinIntervalTicks { get; } = minIntervalTicks;

    public bool Pending => _events != 0;

    public void Add(float countsX, float countsY, long timestamp)
    {
        if (!float.IsFinite(countsX) || !float.IsFinite(countsY))
        {
            return;
        }

        _x += countsX;
        _y += countsY;
        _timestamp = Math.Max(_timestamp, timestamp);
        if (_events != uint.MaxValue)
        {
            _events++;
        }
    }

    /// <summary>The sum since the last record, when one is pending and the last record is at least the interval old.</summary>
    public bool TryTake(long now, out MouseMotionMessage message)
    {
        message = default;
        if (_events == 0 || now - _lastTaken < MinIntervalTicks)
        {
            return false;
        }

        var x = (float)Math.Clamp(_x, -MouseMotionMessage.MaxCounts, MouseMotionMessage.MaxCounts);
        var y = (float)Math.Clamp(_y, -MouseMotionMessage.MaxCounts, MouseMotionMessage.MaxCounts);
        message = new MouseMotionMessage
        {
            CountsX = x,
            CountsY = y,
            TimestampNanoseconds = SplitClock.ToNanoseconds(_timestamp),
            EventCount = _events,
        };
        _x -= x;
        _y -= y;
        // What the clamp held back stays pending (as one event) for the next record; nothing is dropped.
        _events = _x != 0 || _y != 0 ? 1u : 0u;
        _lastTaken = now;
        return true;
    }

    /// <summary>The capture ended: motion not sent yet belongs to no capture (A's stick resets as well).</summary>
    public void Clear()
    {
        _x = 0;
        _y = 0;
        _events = 0;
    }
}

/// <summary>Times on the wire: nanoseconds of the host's uptime clock, the clock <c>Stopwatch</c> reads in both processes.</summary>
internal static class SplitClock
{
    public static long ToNanoseconds(long ticks) =>
        Stopwatch.Frequency == 1_000_000_000 ? ticks : (long)((Int128)ticks * 1_000_000_000 / Stopwatch.Frequency);

    public static long FromNanoseconds(long nanoseconds) =>
        Stopwatch.Frequency == 1_000_000_000 ? nanoseconds : (long)((Int128)nanoseconds * Stopwatch.Frequency / 1_000_000_000);
}

/// <summary>
/// Process B's half of immersive keyboard and mouse and the controller settings (protocol 21): the window's
/// <see cref="InputWindow.Sink"/>. The window holds the cursor while A says its game side wants it
/// (<see cref="GpuSplitControl.MouseCapture"/>) and the window has focus; the motion it reads goes to A summed
/// (<see cref="GpuRemoteMessage.MouseMotion"/>), where <see cref="MouseLook"/> is. The controller B reads is announced
/// to A (<see cref="GpuSplitNotice.ActiveController"/>), and settings A's menu changed without a launcher arrive here
/// (<see cref="GpuRemoteMessage.InputSettings"/>).
/// </summary>
internal sealed class SplitInputWindow : IInputWindowSink
{
    /// <summary>At most one motion record per 4 ms (250 a second), the window input poll's period.</summary>
    internal static readonly long MotionIntervalTicks = Stopwatch.Frequency / 250;

    private readonly SplitWriter _writer;
    private readonly Action<string> _report;
    private readonly object _gate = new();
    private readonly MouseMotionCoalescer _motion = new(MotionIntervalTicks);
    private volatile bool _gameWants;
    private Thread? _sender;
    private bool _closed;
    private string? _pendingNotice;
    private MouseMotionMessage _lastMotion;
    private bool _controllerSent;
    private LiveInputSettings.ActiveController? _sentController;
    private string _sentText = string.Empty;

    public SplitInputWindow(SplitWriter writer, Action<string> report)
    {
        _writer = writer;
        _report = report;
    }

    /// <summary>Tests: the clock motion records are rate-limited by.</summary>
    internal Func<long> Clock { get; set; } = Stopwatch.GetTimestamp;

    internal long MotionRecordsSent;
    internal long NoticesSent;
    internal long NoticesQueued;
    internal long SettingsApplied;
    internal long SettingsRejected;
    internal long CaptureRejected;
    internal long CaptureWantedTaken;
    internal long CaptureReleasedTaken;

    // B's MouseLook is not read by anything: the guest process owns the pad. Its settings are applied there.
    public void Attach()
    {
    }

    public bool GameWantsCapture => _gameWants;

    public void SetCaptured(bool captured)
    {
        if (!captured)
        {
            lock (_gate)
            {
                _motion.Clear();
            }
        }
    }

    /// <summary>
    /// Motion from the AppKit thread. It is only summed into the coalescer and the sender thread is woken: this thread
    /// never writes to the ring, so a full ring (A not reading) or another writer of the ring waiting on it never holds the
    /// window's event handling. See <see cref="SendRecords"/> for the order.
    /// </summary>
    public void AddMotion(float countsX, float countsY, long timestamp)
    {
        lock (_gate)
        {
            if (_closed)
            {
                return;
            }

            _motion.Add(countsX, countsY, timestamp);
            WakeSenderLocked();
        }
    }

    // The window thread, each pass: the controller when it changed. Nothing here writes to the ring either; the notice is
    // handed to the sender thread, which also sends the motion the rate limit held back.
    public void Poll(long timestamp)
    {
        var controller = LiveInputSettings.Controller;
        if (_controllerSent && Equals(controller, _sentController))
        {
            return;
        }

        // A change is a change of what A would read: a name that differs only in what the notice cleans away (control
        // characters, the cut at 256 bytes) is the controller already announced.
        var text = FormatController(controller);
        var announced = _controllerSent && string.Equals(text, _sentText, StringComparison.Ordinal);
        _controllerSent = true;
        _sentController = controller;
        _sentText = text;
        if (!announced)
        {
            lock (_gate)
            {
                if (_closed)
                {
                    return;
                }

                // A notice the sender has not written yet is replaced: A only needs the controller B reads now.
                _pendingNotice = text;
                Interlocked.Increment(ref NoticesQueued);
                WakeSenderLocked();
            }
        }
    }

    /// <summary>Tests: the last motion record taken for the ring.</summary>
    internal MouseMotionMessage LastMotion
    {
        get
        {
            lock (_gate)
            {
                return _lastMotion;
            }
        }
    }

    // Under _gate. The sender is started on first use, so a session without a window starts no thread.
    private void WakeSenderLocked()
    {
        if (_sender is null)
        {
            _sender = new Thread(SendRecords) { IsBackground = true, Name = "SharpEmu GPU split window input" };
            _sender.Start();
        }

        Monitor.Pulse(_gate);
    }

    /// <summary><c>guid\tname</c>, empty for none; tabs and line breaks in the name become spaces, the name is cut to 256 bytes.</summary>
    internal static string FormatController(LiveInputSettings.ActiveController? controller)
    {
        if (controller is null || string.IsNullOrEmpty(controller.Guid))
        {
            return string.Empty;
        }

        var name = new StringBuilder(controller.Name.Length);
        foreach (var c in controller.Name)
        {
            name.Append(char.IsControl(c) ? ' ' : c);
        }

        var text = name.ToString();
        while (Encoding.UTF8.GetByteCount(text) > SplitInput.MaxControllerNameBytes)
        {
            text = text[..^1];
        }

        return controller.Guid + "\t" + text;
    }

    /// <summary>
    /// The one thread that writes the window's records (motion and the controller notice). Each motion record is taken
    /// from the coalescer under the lock and written outside it; motion added meanwhile is summed into the coalescer and
    /// taken next. One writer means records reach A in the order they were taken, the order of their event times. A
    /// controller notice not written yet is replaced by a newer one, so the last notice A reads is the newest controller.
    /// Motion held back by the rate limit is taken when its interval has passed, without a window pass to ask for it.
    /// </summary>
    private void SendRecords()
    {
        while (true)
        {
            MouseMotionMessage message;
            bool motion;
            string? notice;
            lock (_gate)
            {
                while (true)
                {
                    if (_closed)
                    {
                        return;
                    }

                    notice = _pendingNotice;
                    _pendingNotice = null;
                    motion = _motion.TryTake(Clock(), out message);
                    if (motion)
                    {
                        _lastMotion = message;
                    }

                    if (motion || notice is not null)
                    {
                        break;
                    }

                    if (_motion.Pending)
                    {
                        // Held back by the rate limit: due within one interval.
                        Monitor.Wait(_gate, MotionInterval);
                    }
                    else
                    {
                        Monitor.Wait(_gate);
                    }
                }
            }

            if (motion && _writer.Write(GpuRemoteMessage.MouseMotion, in message))
            {
                Interlocked.Increment(ref MotionRecordsSent);
            }

            if (notice is not null)
            {
                SendNotice(GpuSplitNotice.ActiveController, notice);
            }
        }
    }

    private static readonly TimeSpan MotionInterval = TimeSpan.FromSeconds((double)MotionIntervalTicks / Stopwatch.Frequency);

    private void SendNotice(GpuSplitNotice kind, string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var notice = new VideoOutNoticeMessage { Kind = (uint)kind, TextLength = (uint)bytes.Length };
        if (_writer.Write(GpuRemoteMessage.VideoOutNotice, in notice, bytes))
        {
            Interlocked.Increment(ref NoticesSent);
        }
    }

    // ---- A → B, on the ring thread ----

    /// <summary>A <see cref="GpuSplitControl.MouseCapture"/> control: width 0 or 1, anything else refused.</summary>
    public void TakeCapture(uint width)
    {
        if (width > 1)
        {
            Interlocked.Increment(ref CaptureRejected);
            _report($"A mouse capture control says {width}, not 0 or 1; it is refused and the cursor is not held.");
            _gameWants = false;
            return;
        }

        _gameWants = width == 1;
        Interlocked.Increment(ref width == 1 ? ref CaptureWantedTaken : ref CaptureReleasedTaken);
    }

    /// <summary>
    /// An <see cref="GpuRemoteMessage.InputSettings"/> record: the length checked against the record and the cap, the bytes
    /// strict UTF-8, the JSON parsed as settings; anything else is refused, counted and reported, and nothing applies.
    /// </summary>
    public void TakeSettings(ReadOnlySpan<byte> payload)
    {
        if (!TryReadSettings(payload, out var settings, out var error))
        {
            Interlocked.Increment(ref SettingsRejected);
            _report($"Input settings from the guest process were refused: {error}.");
            return;
        }

        LiveInputSettings.Apply(settings, sendToLauncher: false);
        Interlocked.Increment(ref SettingsApplied);
    }

    internal static bool TryReadSettings(ReadOnlySpan<byte> payload, out InputSettings settings, out string error)
    {
        settings = new InputSettings();
        var headerSize = Unsafe.SizeOf<InputSettingsMessage>();
        if (payload.Length < headerSize)
        {
            error = $"the record has {payload.Length} bytes, fewer than its {headerSize}-byte header";
            return false;
        }

        var header = GpuSplitWire.Read<InputSettingsMessage>(payload);
        var available = payload.Length - headerSize;
        if (header.Length > InputSettingsMessage.MaxBytes)
        {
            error = $"the record says {header.Length} bytes, more than the {InputSettingsMessage.MaxBytes}-byte cap";
            return false;
        }

        if (header.Length != available)
        {
            error = $"the record says {header.Length} bytes and holds {available}";
            return false;
        }

        string json;
        try
        {
            json = new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(payload[headerSize..]);
        }
        catch (DecoderFallbackException)
        {
            error = "the bytes are not UTF-8";
            return false;
        }

        if (!InputSettings.TryParse(json, out settings, out var reason))
        {
            error = $"the JSON is not input settings ({reason})";
            return false;
        }

        error = string.Empty;
        return true;
    }

    /// <summary>
    /// The guest process is gone: nothing wants the cursor held any more and nothing more is sent. The sender thread ends
    /// (a write in progress finishes first; the ring's writer is closed after this).
    /// </summary>
    public void PeerLost()
    {
        _gameWants = false;
        lock (_gate)
        {
            _closed = true;
            _motion.Clear();
            _pendingNotice = null;
            Monitor.PulseAll(_gate);
        }
    }
}
