// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Text;
using SharpEmu.GpuRemote;
using SharpEmu.Libs.Pad;

namespace SharpEmu.GpuSplit;

/// <summary>
/// Process A's half of immersive keyboard and mouse and the controller settings (protocol 21). <see cref="MouseLook"/>,
/// the system menu and the system dialogs live here with the guest, the window in the GPU process: each poll tells B
/// whether the game side wants the cursor held (<see cref="GpuSplitControl.MouseCapture"/>) and runs upstream's capture
/// rule on this side too, with the focus B reports, so <see cref="MouseLook"/> counts as captured exactly while B holds
/// the cursor. B's motion is added with its own event times; B's controller reaches <see cref="LiveInputSettings"/> for
/// the menu's dead-zone controls; a menu change with no launcher channel goes to B. Every record is checked before use;
/// a bad one is refused, counted and reported.
/// </summary>
internal sealed class SplitInput
{
    /// <summary>The longest controller name B sends, in UTF-8 bytes.</summary>
    internal const int MaxControllerNameBytes = 256;

    /// <summary>The longest controller GUID accepted (GameController and SDL identities are 32 hex digits).</summary>
    internal const int MaxControllerGuidLength = 64;

    /// <summary>B's motion stamped further ahead of this process's clock than this is refused (the clocks are one).</summary>
    private static readonly long MaxFutureTicks = Stopwatch.Frequency;

    private readonly SplitWriter _writer;
    private readonly Action<string> _report;
    private readonly MouseCaptureController _capture;
    private readonly object _gate = new();
    private int _sentWants = -1;
    private int _wants = -1;
    private bool _sending;
    private bool _started;
    private bool _stopped;

    public SplitInput(SplitWriter writer, Action<string> report)
    {
        _writer = writer;
        _report = report;
        // No cursor here: B holds it. This side's capture is what MouseLook reads; B releases the mouse buttons.
        _capture = new MouseCaptureController(() => true, () => { }, MouseLook.SetCaptured, static (_, _) => { });
    }

    internal long MotionTaken;
    internal long MotionRejected;
    internal long ControllerTaken;
    internal long ControllerRejected;
    internal long SettingsSent;
    internal long SettingsRefused;

    /// <summary>Motion and controller records that arrived after <see cref="Stop"/> and were dropped.</summary>
    internal long LateRecords;

    /// <summary>Whether this side counts the mouse as held (tests).</summary>
    internal bool Captured
    {
        get
        {
            lock (_gate)
            {
                return _capture.Captured;
            }
        }
    }

    /// <summary>The session started: the launch's mouse settings apply here, where the guest reads them.</summary>
    public void Start()
    {
        var settings = LiveInputSettings.Current;
        MouseLook.Configure(settings);
        MouseLook.Announce(settings);
        LiveInputSettings.PeerForwarder = SendSettings;
        lock (_gate)
        {
            _started = true;
        }

        Poll();
    }

    /// <summary>
    /// The menu thread's poll (and each input record): the game side's wish to B when it changed, then upstream's rule
    /// with B's focus.
    /// </summary>
    /// <remarks>
    /// The wish is written after <c>_gate</c> is released: a full ring holds its writer for up to
    /// <see cref="SplitWriter.TimeoutNanoseconds"/>, and Stop, the capture state and the other thread's poll must not
    /// wait for that. One caller at a time writes (<c>_sending</c>), taking the newest wish under the lock before each
    /// write; a caller that finds a write in progress leaves its wish to that writer, which sends it next. So a wish taken
    /// for a write reaches B, wishes made while that write waits are superseded by the newest of them (only a change from
    /// the last wish sent is written), and the last one B reads is the newest.
    /// </remarks>
    public void Poll()
    {
        var wants = InputWindow.GameWantsCapture();
        lock (_gate)
        {
            if (!_started || _stopped)
            {
                return;
            }

            _wants = wants ? 1 : 0;
            _capture.Update(wants, HostWindowInput.Focused);
            if (_sending)
            {
                return;
            }

            _sending = true;
        }

        SendWishes();
    }

    private void SendWishes()
    {
        try
        {
            while (true)
            {
                int value;
                lock (_gate)
                {
                    if (_stopped || _sentWants == _wants)
                    {
                        _sending = false;
                        return;
                    }

                    value = _wants;
                    _sentWants = value;
                }

                _ = _writer.Write(GpuRemoteMessage.Control, new ControlMessage
                {
                    Kind = (uint)GpuSplitControl.MouseCapture,
                    Width = (uint)value,
                });
            }
        }
        catch
        {
            lock (_gate)
            {
                _sending = false;
            }

            throw;
        }
    }

    /// <summary>A <see cref="GpuRemoteMessage.MouseMotion"/> record, on the inbound thread.</summary>
    public void TakeMotion(ReadOnlySpan<byte> payload)
    {
        if (!TryReadMotion(payload, Stopwatch.GetTimestamp(), out var countsX, out var countsY, out var timestamp, out var error))
        {
            Interlocked.Increment(ref MotionRejected);
            _report($"Mouse motion from the GPU process was refused: {error}.");
            return;
        }

        // Under the lock Stop takes: once Stop has returned no record reaches MouseLook.
        lock (_gate)
        {
            if (_stopped)
            {
                Interlocked.Increment(ref LateRecords);
                return;
            }

            MouseLook.AddMotion(countsX, countsY, timestamp);
        }

        Interlocked.Increment(ref MotionTaken);
    }

    internal static bool TryReadMotion(
        ReadOnlySpan<byte> payload, long now, out float countsX, out float countsY, out long timestamp, out string error)
    {
        countsX = 0;
        countsY = 0;
        timestamp = 0;
        if (payload.Length != System.Runtime.CompilerServices.Unsafe.SizeOf<MouseMotionMessage>())
        {
            error = $"the record has {payload.Length} bytes, not {System.Runtime.CompilerServices.Unsafe.SizeOf<MouseMotionMessage>()}";
            return false;
        }

        var message = GpuSplitWire.Read<MouseMotionMessage>(payload);
        if (!float.IsFinite(message.CountsX) || !float.IsFinite(message.CountsY) ||
            Math.Abs(message.CountsX) > MouseMotionMessage.MaxCounts || Math.Abs(message.CountsY) > MouseMotionMessage.MaxCounts)
        {
            error = $"its counts ({message.CountsX}, {message.CountsY}) are not finite or exceed {MouseMotionMessage.MaxCounts}";
            return false;
        }

        if (message.EventCount == 0)
        {
            error = "it sums no events";
            return false;
        }

        if (message.TimestampNanoseconds <= 0)
        {
            error = $"its time {message.TimestampNanoseconds} ns is not on the uptime clock";
            return false;
        }

        var ticks = SplitClock.FromNanoseconds(message.TimestampNanoseconds);
        if (ticks - now > MaxFutureTicks)
        {
            error = $"its time is {(ticks - now) / (double)Stopwatch.Frequency:F3} s ahead of this process's clock";
            return false;
        }

        countsX = message.CountsX;
        countsY = message.CountsY;
        // B's events can be a hair ahead of this read of the same clock; MouseStick wants no future.
        timestamp = Math.Min(ticks, now);
        error = string.Empty;
        return true;
    }

    /// <summary>A <see cref="GpuSplitNotice.ActiveController"/> notice: <c>guid\tname</c>, empty for none.</summary>
    public void TakeActiveController(string text)
    {
        if (!TryParseController(text, out var guid, out var name, out var error))
        {
            Interlocked.Increment(ref ControllerRejected);
            _report($"The GPU process's controller notice was refused: {error}.");
            return;
        }

        // A notice after Stop belongs to no session: the controller settings stay as the next session finds them.
        lock (_gate)
        {
            if (_stopped)
            {
                Interlocked.Increment(ref LateRecords);
                return;
            }

            LiveInputSettings.SetActiveController(guid, name);
        }

        Interlocked.Increment(ref ControllerTaken);
    }

    internal static bool TryParseController(string text, out string? guid, out string? name, out string error)
    {
        guid = null;
        name = null;
        if (text.Length == 0)
        {
            error = string.Empty;
            return true;
        }

        var tab = text.IndexOf('\t');
        if (tab <= 0 || text.IndexOf('\t', tab + 1) >= 0)
        {
            error = "it is not one GUID and one name separated by a tab";
            return false;
        }

        var id = text[..tab];
        var label = text[(tab + 1)..];
        if (id.Length > MaxControllerGuidLength || !id.All(c => char.IsAsciiLetterOrDigit(c) || c == '-'))
        {
            error = $"its GUID is not up to {MaxControllerGuidLength} ASCII letters, digits and dashes";
            return false;
        }

        if (Encoding.UTF8.GetByteCount(label) > MaxControllerNameBytes || label.Any(char.IsControl))
        {
            error = $"its name is longer than {MaxControllerNameBytes} bytes or holds control characters";
            return false;
        }

        guid = id;
        name = label;
        error = string.Empty;
        return true;
    }

    /// <summary><see cref="LiveInputSettings.PeerForwarder"/>: a menu change with no launcher channel, to B.</summary>
    internal void SendSettings(InputSettings settings)
    {
        var json = Encoding.UTF8.GetBytes(settings.Serialize());
        if (json.Length > InputSettingsMessage.MaxBytes)
        {
            Interlocked.Increment(ref SettingsRefused);
            _report($"The input settings ({json.Length} bytes) exceed the {InputSettingsMessage.MaxBytes}-byte record; the GPU process keeps its settings.");
            return;
        }

        var header = new InputSettingsMessage { Length = (uint)json.Length };
        if (_writer.Write(GpuRemoteMessage.InputSettings, in header, json))
        {
            Interlocked.Increment(ref SettingsSent);
        }
    }

    /// <summary>The session ended or B is lost: the mouse counts as free and nothing more goes to B.</summary>
    public void Stop()
    {
        lock (_gate)
        {
            _stopped = true;
            _capture.Close();
        }

        if (LiveInputSettings.PeerForwarder == SendSettings)
        {
            LiveInputSettings.PeerForwarder = null;
        }
    }
}
