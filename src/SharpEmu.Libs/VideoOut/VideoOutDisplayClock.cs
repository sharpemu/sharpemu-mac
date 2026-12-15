// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using System.Diagnostics;

namespace SharpEmu.Libs.VideoOut;

// Callers hold the port-state lock when they advance or read the clock.
// A refresh rate below 1000 is in hertz; from 1000 up it is in millihertz, so
// 59940 and 119880 express the 59.94 Hz and 119.88 Hz display modes.
// The process-time counter runs at processFrequency (the libkernel process-time frequency the port passes; the TSC
// frequency when none is given). When a guest process counter is supplied (processTime), vblank process time follows
// that clock through holds; otherwise it follows host time from the anchor, like the TSC.
internal sealed class VideoOutDisplayClock(long openedAt, ulong processCounter, ulong timestampCounter, ulong timestampFrequency,
    Func<ulong>? processTime = null, ulong processFrequency = 0)
{
    private const int FlipModeAsap = 2;
    private const int FlipModeWindow = 3;
    internal const int FlipModeVsyncMultiple = 4;
    private const uint MillihertzThreshold = 1000;

    private readonly ulong _processFrequency = processFrequency != 0 ? processFrequency : timestampFrequency;

    // Vblanks are counted from the anchor: the open, or the last vblank before
    // the refresh rate changed (Rebase, or the next Advance/NextTimestamp at the new rate). Re-anchoring keeps Count
    // monotonic and the next vblank one new interval after the last one; the counters go on from their anchor values.
    private long _anchorTimestamp = openedAt;
    private ulong _anchorCount;
    private uint _anchorRate;
    private ulong _anchorProcessCounter = processCounter;
    private ulong _anchorTimestampCounter = timestampCounter;

    public ulong Count { get; private set; }
    public long LastTimestamp { get; private set; }
    public ulong ProcessCounter { get; private set; }
    public ulong TimestampCounter { get; private set; }
    public ulong ProcessMicroseconds => (ulong)((UInt128)ProcessCounter * 1_000_000 / _processFrequency);

    /// <summary>The origin of the current vblank grid, for flip pacing.</summary>
    public long AnchorTimestamp => _anchorTimestamp;

    public long Anchor => _anchorTimestamp;

    public void Advance(long timestamp, uint refreshRate)
    {
        Reanchor(refreshRate);
        var interval = RefreshInterval(refreshRate);
        for (;;)
        {
            var intervals = (ulong)(Math.Max(0, timestamp - _anchorTimestamp) / interval);
            var count = _anchorCount + intervals;
            if (count <= Count) return;
            var elapsed = (ulong)interval * intervals;
            var boundary = _anchorTimestamp + checked((long)elapsed);
            var elapsedTsc = (ulong)((UInt128)elapsed * timestampFrequency / (ulong)Stopwatch.Frequency);
            var process = _anchorProcessCounter + (ulong)((UInt128)elapsed * _processFrequency / (ulong)Stopwatch.Frequency);
            if (processTime is not null)
            {
                var held = GuestClockHold.HeldStopwatchTicks(boundary, timestamp, out var complete);
                if (!complete)
                {
                    // A suspended polling thread can outlive the history for its original timestamp.
                    timestamp = Stopwatch.GetTimestamp();
                    continue;
                }

                var guest = Math.Max(0, timestamp - boundary - held);
                var since = (ulong)((UInt128)(ulong)guest * _processFrequency / (ulong)Stopwatch.Frequency);
                var now = processTime();
                process = Math.Max(ProcessCounter, now > since ? now - since : 0);
            }

            Count = count;
            LastTimestamp = boundary;
            ProcessCounter = process;
            TimestampCounter = _anchorTimestampCounter + elapsedTsc;
            return;
        }
    }

    public long NextTimestamp(uint refreshRate)
    {
        Reanchor(refreshRate);
        return _anchorTimestamp + checked((long)(Count - _anchorCount + 1) * RefreshInterval(refreshRate));
    }

    // A refresh-rate change: the vblanks up to the timestamp count at the previous rate, and the grid goes on from the
    // last of them.
    public void Rebase(long timestamp, uint previousRefreshRate)
    {
        Advance(timestamp, previousRefreshRate);
        AnchorAtLastVblank();
    }

    private void Reanchor(uint refreshRate)
    {
        if (_anchorRate == refreshRate)
        {
            return;
        }

        if (_anchorRate != 0)
        {
            AnchorAtLastVblank();
        }

        _anchorRate = refreshRate;
    }

    private void AnchorAtLastVblank()
    {
        if (Count == _anchorCount)
        {
            return;
        }

        _anchorTimestamp = LastTimestamp;
        _anchorCount = Count;
        _anchorProcessCounter = ProcessCounter;
        _anchorTimestampCounter = TimestampCounter;
    }

    internal static long RefreshInterval(uint refreshRate) =>
        refreshRate >= MillihertzThreshold
            ? Math.Max(1, (long)((UInt128)(ulong)Stopwatch.Frequency * 1000 / refreshRate))
            : Math.Max(1, Stopwatch.Frequency / Math.Max(1L, refreshRate));

    /// <summary>The refresh rate rounded to whole hertz (59.94 Hz is 60).</summary>
    internal static uint NominalHz(uint refreshRate) =>
        refreshRate >= MillihertzThreshold ? (refreshRate + 500) / 1000 : refreshRate;

    /// <summary>
    /// Parses a refresh rate setting: whole hertz ("60", "120") or a fractional
    /// rate ("59.94", "119.88"), returned in the clock's units.
    /// </summary>
    internal static bool TryParseRefreshRate(string? text, out uint refreshRate)
    {
        refreshRate = 0;
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        if (uint.TryParse(text, out var hertz))
        {
            refreshRate = hertz;
            return hertz is >= 30 and <= 999;
        }

        if (double.TryParse(text, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var fractional) &&
            fractional is >= 30 and < 1000)
        {
            refreshRate = (uint)Math.Round(fractional * 1000);
            return true;
        }

        return false;
    }

    // A frame limit is a floor on the time between two flips, whatever the flip mode asks for.
    internal static long FpsLimitInterval(int fpsLimit) =>
        fpsLimit > 0 ? Math.Max(1, Stopwatch.Frequency / fpsLimit) : 0;

    // Where the next limited interval starts. A flip that slept to its scheduled time counts from that
    // time, not from the later moment the thread woke, so the wake-up latency never accumulates into
    // the frame rate. A flip that ran far past its schedule starts over from now instead of catching up.
    internal static long FlipAnchor(long now, long? scheduled, long minFlipInterval) =>
        minFlipInterval > 0 && scheduled is { } at && at <= now && now - at < minFlipInterval ? at : now;

    internal static long NextFlipTimestamp(long openedAt, long lastPresentedAt, long timestamp,
        uint refreshRate, int flipRate, int flipMode, uint height, int windowTop, int windowBottom, long readyAt,
        long minFlipInterval)
    {
        var next = NextFlipTimestamp(openedAt, lastPresentedAt, timestamp,
            refreshRate, flipRate, flipMode, height, windowTop, windowBottom, readyAt);
        return minFlipInterval > 0 && lastPresentedAt >= 0
            ? Math.Max(next, lastPresentedAt + minFlipInterval)
            : next;
    }

    internal static long NextFlipTimestamp(long openedAt, long lastPresentedAt, long timestamp,
        uint refreshRate, int flipRate, int flipMode, uint height, int windowTop, int windowBottom, long readyAt)
    {
        if (flipMode == FlipModeAsap) return timestamp;
        if (flipMode == FlipModeVsyncMultiple)
        {
            // All flips ready in one interval share its next boundary.
            // Keep readiness fixed so polling cannot move the deadline.
            var refreshInterval = RefreshInterval(refreshRate);
            var readyInterval = Math.Max(0, readyAt - openedAt) / refreshInterval;
            return checked(openedAt + (readyInterval + 1) * refreshInterval);
        }
        if (lastPresentedAt < 0 && flipMode != FlipModeWindow) return timestamp;
        var interval = RefreshInterval(refreshRate);
        var flipInterval = interval * Math.Max(1L, (long)flipRate + 1);
        var previousInterval = Math.Max(0, lastPresentedAt - openedAt) / flipInterval;
        var next = openedAt + (previousInterval + 1) * flipInterval;
        if (flipMode != FlipModeWindow || height == 0) return Math.Max(timestamp, next);

        // Window margins are scanline positions at the top and bottom of the image.
        var topEnd = interval * Math.Clamp((long)windowTop, 0, height) / height;
        var bottomStart = interval * Math.Clamp((long)windowBottom, 0, height) / height;
        if (topEnd == 0 && bottomStart == interval)
            return lastPresentedAt < 0 ? timestamp : Math.Max(timestamp, next);
        var windowLead = interval - bottomStart;
        var previousWindow = lastPresentedAt < 0
            ? -1
            : (Math.Max(0, lastPresentedAt - openedAt) + windowLead) / flipInterval;
        var windowStart = openedAt + (previousWindow + 1) * flipInterval - windowLead;
        if (timestamp < windowStart) return windowStart;
        var phase = Math.Max(0, timestamp - openedAt) % interval;
        return phase <= topEnd || phase >= bottomStart
            ? timestamp
            : timestamp - phase + bottomStart;
    }
}
