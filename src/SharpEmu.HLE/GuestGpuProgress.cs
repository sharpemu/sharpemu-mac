// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.HLE;

/// <summary>
/// Whether the GPU side (the command stream, the thread that runs what it queues, the shader compiles they need) is
/// getting on with its work: what the guest stall watchdog asks before it calls a silent guest hung. A guest that waits for
/// a frame makes no import call until the frame is done, and while the frame pacer or a compile holds the guest clock
/// (<see cref="GuestClockHold"/>) its other threads' sleeps and audio pushes do not return either, so a first frame that
/// compiles for half a minute silences every guest thread without anything being stuck.
/// </summary>
/// <remarks>
/// <para>Two kinds of evidence count. <see cref="Advance"/> is called for each finished piece of the guest's GPU work: a
/// slice of a command stream that walked packets, a draw, a dispatch, a write. Work the GPU side repeats while nothing
/// moves (re-reading a blocked label, the commits of an idle stream) must not call it, or a stream that waits for ever
/// looks alive. A shader compile (<see cref="BeginCompile"/>) counts while it runs, as the driver does not say how
/// far it is, but not for ever: once nothing has finished for <see cref="GuestGpuProgressState.CompileLimit"/> it is taken
/// for hung. A thread that only waits for another GPU thread is not evidence: the other thread's own work is.</para>
/// </remarks>
public sealed class GuestGpuProgress
{
    public static GuestGpuProgress Shared { get; } = new();

    private readonly object _gate = new();
    private long _work;
    private long _sampledWork;
    private long _lastWork;
    private int _compiles;
    private long _compilingSince;

    /// <summary>
    /// One piece of the guest's GPU work is done. A plain store, as it runs for every draw: of two threads that call it at
    /// once one may lose its count, which <see cref="Sample"/> does not notice, as it only asks whether the count moved.
    /// </summary>
    public void Advance() => Volatile.Write(ref _work, _work + 1);

    /// <summary>
    /// A shader compile, link or translation the guest's GPU work needs runs, or is waited for, until the scope is disposed.
    /// The end is dated as something finished, so a wait that polls opens one scope around all its polls, not one for each:
    /// that would keep a hung compile alive past <see cref="GuestGpuProgressState.CompileLimit"/>.
    /// </summary>
    public CompileScope BeginCompile()
    {
        CompileStarted();
        return new CompileScope(this);
    }

    /// <summary><see cref="BeginCompile"/> for a compile that ends on another thread: paired with <see cref="CompileEnded"/>.</summary>
    public void CompileStarted()
    {
        lock (_gate)
        {
            if (_compiles++ == 0)
            {
                _compilingSince = Stopwatch.GetTimestamp();
            }
        }
    }

    public void CompileEnded()
    {
        lock (_gate)
        {
            _compiles--;
            if (_compiles == 0)
            {
                _compilingSince = 0;
            }

            _lastWork = Stopwatch.GetTimestamp();
        }
    }

    /// <summary>
    /// The GPU side as it is now. Work is dated by the sample that first saw it, so whoever needs the date samples at the
    /// resolution it needs (the watchdog's 200 ms loop).
    /// </summary>
    public GuestGpuProgressState Sample()
    {
        lock (_gate)
        {
            var work = Volatile.Read(ref _work);
            if (work != _sampledWork)
            {
                _sampledWork = work;
                _lastWork = Stopwatch.GetTimestamp();
            }

            return new GuestGpuProgressState(Stopwatch.GetTimestamp(), _lastWork, _compiles, _compilingSince);
        }
    }

    public readonly struct CompileScope : IDisposable
    {
        private readonly GuestGpuProgress? _owner;

        internal CompileScope(GuestGpuProgress owner) => _owner = owner;

        public void Dispose() => _owner?.CompileEnded();
    }
}

/// <summary>
/// The GPU side at one moment (<paramref name="SampledAt"/>): the timestamp its last piece of work was seen done at (0
/// before the first), the compiles running or waited for, and since when there has been at least one (0 with none). All
/// are Stopwatch timestamps.
/// </summary>
public readonly record struct GuestGpuProgressState(long SampledAt, long LastWork, long Compiles, long CompilingSince)
{
    /// <summary>
    /// How long compiles count as progress while neither one of them nor anything else finishes: a compiler service that
    /// hangs, or a compile nobody ended, must not keep a dead run alive. A chosen bound, not a measured one; it leaves one
    /// compile more than twice what a cold prewarm of a game's whole shader cache takes on these machines (up to 114 s).
    /// </summary>
    public static readonly TimeSpan CompileLimit = TimeSpan.FromMinutes(5);

    /// <summary>
    /// When the GPU side last got on with its work; 0 before it ever did. While a compile runs that is the time of the
    /// sample, and at most <see cref="CompileLimit"/> after the
    /// last thing that finished.
    /// </summary>
    public long LastProgress =>
        Compiles <= 0 ? LastWork
        : Math.Min(SampledAt, LastFinish + (long)(CompileLimit.TotalSeconds * Stopwatch.Frequency));

    // What the limit of the running compiles counts from.
    private long LastFinish => Math.Max(CompilingSince, LastWork);

    /// <summary>For a log line: what the GPU side is doing, or how long ago it last did anything.</summary>
    public string Describe(long now)
    {
        if (Compiles <= 0)
            return LastWork == 0 ? "no GPU work done yet" : $"last GPU work done {Seconds(LastWork, now)} s ago";
        var compiles = $"shader compiles running or waited for: {Compiles}, for {Seconds(CompilingSince, now)} s";
        return LastProgress < SampledAt ? $"{compiles}, taken for hung as nothing has finished for {Seconds(LastFinish, now)} s" : compiles;
    }

    private static string Seconds(long since, long now) =>
        (Math.Max(0, now - since) / (double)Stopwatch.Frequency)
            .ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
}
