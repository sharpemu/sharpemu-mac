// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands;

namespace SharpEmu.Libs.VideoOut;

// Once a frame has taken longer than 250 ms of wall time while the GPU command
// stream is still producing it, the guest clock stands still until that frame's flip (GuestClockHold, as while the stream
// waits for shader programs). A title whose scenes run on the clock (a cutscene's shots, a streamer that advances one stage
// per presented frame, exposure that adapts per frame) then has four frames per guest second as its target: emulation slower than
// that plays its scenes in slow motion instead of skipping the streaming and per-frame work between their shots. Blocking
// audio outputs wait while it holds, as they do for the compile hold. The hold ends as soon as the stream stops producing
// (no queued work, or every queue blocked on a label), so a guest thread that waits on the clock before it submits more
// work cannot stall the frame it would complete. A stream blocked on a label while the GPU still runs work it submitted
// (gpuProducing) is producing as well: that frame waits on the emulated GPU, not on the guest, and the GPU finishes its work
// whatever the guest clock does. Without that, GPU-bound frames ran the clock for every second the stream waited on the
// GPU's labels: under one frame per guest second. So is a stream that is through with its frame while the worker still runs
// what it queued (ForStream).
public sealed class GuestFramePacer : IDisposable
{
    public static double MinGuestFps { get; } =
        Environment.GetEnvironmentVariable("SHARPEMU_MIN_GUEST_FPS") == "0" ? 0 : 4;

    public static long Holds;
    // Counted while a hold lasts, not when it ends: a hold that never ended showed as holds:0,held_ms:0 in every report
    // after the first (ASTRO BOT's first frame, twenty seconds of it).
    public static long HeldTicks;
    // Held time in which only the GPU was producing (the stream blocked on a label).
    public static long GpuHeldTicks;

    private readonly Func<bool> _producing;
    private readonly Func<bool>? _gpuProducing;
    private readonly long _budget;
    private readonly object _gate = new();
    private readonly Thread _thread;
    private long _lastFlip;
    private long _lastPoll;
    private bool _held;
    private bool _gpuOnly;
    private volatile bool _stopping;

    public GuestFramePacer(Func<bool> producing, double minGuestFps, Func<bool>? gpuProducing = null)
    {
        _producing = producing;
        _gpuProducing = gpuProducing;
        _budget = (long)(Stopwatch.Frequency / minGuestFps);
        _lastFlip = Stopwatch.GetTimestamp();
        _lastPoll = _lastFlip;
        _thread = new Thread(SharpEmu.HLE.Host.HostThreadLifetime.Tracked(ThreadName, Run).Invoke) { IsBackground = true, Name = ThreadName };
        _thread.Start();
    }

    /// <summary>
    /// The pacer of a stream whose items a worker runs. The frame is being made while the stream produces it, while guest
    /// work it queued has not run (a worker that waits for a pipeline lets the stream queue the whole frame and go idle), and
    /// while a blocked stream waits for work the GPU has (<paramref name="gpuWorkOutstanding"/>). None of these waits for the
    /// guest clock.
    /// </summary>
    public static GuestFramePacer ForStream(DeferredCommandThread stream, double minGuestFps, Func<bool> gpuWorkOutstanding) =>
        new(() => stream.Producing || stream.GuestWorkQueued, minGuestFps, () => stream.Blocked && gpuWorkOutstanding());

    public bool Holding
    {
        get
        {
            lock (_gate) return _held;
        }
    }

    // The command stream reached a guest flip: the next frame's budget starts now.
    public void OnGuestFlip()
    {
        lock (_gate)
        {
            _lastFlip = Stopwatch.GetTimestamp();
            Release();
        }
    }

    // One check, as the pacer thread runs it every 2 ms.
    internal void Poll()
    {
        lock (_gate)
        {
            if (_stopping) return;
            var now = Stopwatch.GetTimestamp();
            if (_held && _gpuOnly) Interlocked.Add(ref GpuHeldTicks, now - _lastPoll);
            CountHeld(now);
            var producing = _producing();
            _gpuOnly = !producing && _gpuProducing?.Invoke() == true;
            producing |= _gpuOnly;
            if (!_held && producing && now - _lastFlip > _budget)
            {
                _held = true;
                Interlocked.Increment(ref Holds);
                GuestClockHold.Pause();
            }
            else if (_held && !producing)
            {
                Release();
            }
        }
    }

    private void Run()
    {
        while (!_stopping)
        {
            Thread.Sleep(2);
            Poll();
        }
    }

    // The hold's time since the last poll (or the poll that began it).
    private void CountHeld(long now)
    {
        if (_held) Interlocked.Add(ref HeldTicks, now - _lastPoll);
        _lastPoll = now;
    }

    private void Release()
    {
        if (!_held) return;
        CountHeld(Stopwatch.GetTimestamp());
        _held = false;
        GuestClockHold.Resume();
    }

    public static string TakeReport()
    {
        var holds = Interlocked.Exchange(ref Holds, 0);
        var ticks = Interlocked.Exchange(ref HeldTicks, 0);
        var gpuTicks = Interlocked.Exchange(ref GpuHeldTicks, 0);
        return FormattableString.Invariant(
            $"guest_pacer=holds:{holds},held_ms:{ticks * 1000 / Stopwatch.Frequency},gpu_held_ms:{gpuTicks * 1000 / Stopwatch.Frequency}");
    }

    /// <summary>The polling thread's name (and its HostThreadLifetime kind).</summary>
    public const string ThreadName = "SharpEmu guest frame pacer";

    /// <summary>
    /// Ends the polling thread (it polls every 2 ms: a second is a stuck poll, reported and left) and resumes the
    /// clock. Returns whether the thread ended: only then may its owner release what its polls read. Called on the
    /// pacer's own thread (from a poll), it does not wait for itself and answers false.
    /// </summary>
    public bool Stop()
    {
        _stopping = true;
        var ended = SharpEmu.HLE.Host.HostThreadLifetime.JoinOrReport(_thread, TimeSpan.FromSeconds(1));
        lock (_gate) Release();
        return ended;
    }

    public void Dispose() => _ = Stop();
}
