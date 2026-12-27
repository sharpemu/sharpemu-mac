// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.HLE;

// A console ships its shader pipelines prebuilt; here a frame can wait seconds while the host compiles one or prepares
// its programs, and the guest cannot tell that wait from a hang. A watchdog that sleeps between checks of its game's
// progress counts those seconds and ends the game; one that sees a sleep last far longer than it asked for takes it as a
// stall of the whole system and starts counting again. While the host makes a frame wait (Begin), and for a grace after
// the last such wait ends, a long guest sleep that has run its time does not return (HoldLongSleep): the watchdog sees
// one long sleep instead of many checks. The grace spans the gaps between the waits of one stall (a scene compiles,
// prepares and uploads in turns). Frames the guest completes meanwhile do not end it: a game can present from one thread
// while the loop its watchdog checks waits on the stalled work. A held sleep returns after maxHold all the same, still
// far longer than it asked for, so a thread that paces the game's own loading with long sleeps keeps it going through a
// stall of minutes. Short sleeps, which pace audio and frames, are left alone. A wait counts once it has lasted
// minimumWait: a pipeline the host loads from its cache keeps the frame for a few milliseconds, which a watchdog never
// notices, and holding sleeps for each of the many loads of a scene would slow the game and report compiles that do not
// happen. Waits that follow one another within joinGap count as one, from the start of the first: a frame that prepares
// a thousand programs a few milliseconds each waits as long as one that compiles a pipeline for seconds.
// SHARPEMU_HOLD_SLEEPS_DURING_COMPILES=0 turns this off. When the first sleep starts being held and when the last held
// one returns, a line is written (HostCompileStallLog) so the launcher can show it over the game.
// Under the two-process split the waits happen in the GPU process and the sleeps in the guest process: the GPU process's
// stall writes the state of its waits to a block both processes map (Publisher), and the guest process's stall counts
// that state as its own waits (Remote). Its held and released lines, and IsHolding, are then the guest process's.
// A frame also waits when one GPU thread waits for another (BeginWorkerWait): that holds sleeps just the same, but it is
// not a compile, and the guest stall watchdog must not take it for one (GuestGpuProgress): the thread waited for may be stuck.
public sealed class HostCompileStall(TimeSpan longSleep, TimeSpan grace, bool enabled, Action<bool>? held = null,
    TimeSpan minimumWait = default, TimeSpan joinGap = default, TimeSpan maxHold = default, GuestGpuProgress? progress = null)
{
    public static HostCompileStall Shared { get; } = new(
        TimeSpan.FromMilliseconds(100),
        TimeSpan.FromSeconds(5),
        Environment.GetEnvironmentVariable("SHARPEMU_HOLD_SLEEPS_DURING_COMPILES") != "0",
        static holding => Console.Error.WriteLine(holding ? HostCompileStallLog.HeldLine : HostCompileStallLog.ReleasedLine),
        TimeSpan.FromMilliseconds(50),
        TimeSpan.FromMilliseconds(5),
        TimeSpan.FromSeconds(5),
        GuestGpuProgress.Shared);

    /// <summary>The longest a sleep is held when the stall is made without a maxHold of its own.</summary>
    public static readonly TimeSpan DefaultMaxHold = TimeSpan.FromSeconds(5);

    // Every hold is bounded: a stall made without maxHold (or with a non-positive one) holds at most DefaultMaxHold. An
    // unbounded hold waited forever when the waits it counted could not end (the holding thread itself had one open, or
    // the process that publishes them died with one open).
    private readonly TimeSpan _maxHold = maxHold > TimeSpan.Zero ? maxHold : DefaultMaxHold;

    private readonly object _gate = new();
    // Waits in progress.
    private int _active;
    // Sleeps waiting in HoldLongSleep.
    private int _holding;
    // The Stopwatch timestamp the last wait of at least minimumWait ended at; 0 before the first.
    private long _lastEnd;
    // The Stopwatch timestamps the first of the waits joined into the current one started at, and the last wait ended at.
    private long _joinedStart;
    private long _lastAnyEnd;
    private IHostCompileStallChannel? _publisher;
    private IHostCompileStallChannel? _remote;

    // How often a held sleep looks at the remote state: the peer cannot wake it.
    private static readonly TimeSpan RemotePoll = TimeSpan.FromMilliseconds(4);

    /// <summary>Whether a long guest sleep is being held now (the state the held and released lines report).</summary>
    public bool IsHolding => Volatile.Read(ref _holding) != 0;

    /// <summary>
    /// The GPU process of the split: every change of this stall's waits is written here, for the guest process's
    /// <see cref="Remote"/>. Null stops publishing.
    /// </summary>
    public IHostCompileStallChannel? Publisher
    {
        get => Volatile.Read(ref _publisher);
        set
        {
            lock (_gate)
            {
                _publisher = value;
                PublishLocked();
            }
        }
    }

    /// <summary>
    /// The guest process of the split: the waits another process publishes, which hold long sleeps here as this
    /// process's own waits do. Null counts only this process's waits.
    /// </summary>
    public IHostCompileStallChannel? Remote
    {
        get => Volatile.Read(ref _remote);
        set
        {
            lock (_gate)
            {
                _remote = value;
                Monitor.PulseAll(_gate);
            }
        }
    }

    // Marks a wait for a host compile, or for a program the host prepares, until the scope is disposed. It counts as
    // progress of the GPU side (GuestGpuProgress.BeginCompile: one scope for a wait, not one for each of its polls) with the
    // holds turned off too.
    public Scope Begin() => Begin(progress);

    // Marks a wait of the frame for another GPU thread to catch up. Whether that thread is getting anywhere is for its own
    // work to say.
    public Scope BeginWorkerWait() => Begin(null);

    private Scope Begin(GuestGpuProgress? compile)
    {
        compile?.CompileStarted();
        if (!enabled)
        {
            return new Scope(null, compile);
        }

        var start = Stopwatch.GetTimestamp();
        lock (_gate)
        {
            if (_active++ == 0 && (_lastAnyEnd == 0 || Stopwatch.GetElapsedTime(_lastAnyEnd, start) > joinGap))
            {
                _joinedStart = start;
            }

            PublishLocked();
        }

        return new Scope(this, compile);
    }

    /// <summary>How long the waits in progress now have lasted; zero while there is none.</summary>
    public TimeSpan WaitingFor
    {
        get
        {
            lock (_gate)
            {
                return _active == 0 ? TimeSpan.Zero : Stopwatch.GetElapsedTime(_joinedStart);
            }
        }
    }

    // Whether the host holds frames, or did within the grace. A stall can be many short waits, with moments between them in
    // which none is active; one look at such a moment must not take the stall for over. The other process's waits count as
    // this one's. A wait for another GPU thread (BeginWorkerWait) holds frames too, so a caller must not take the answer
    // for progress of the GPU side: that is GuestGpuProgress's to say.
    public bool HeldFramesRecently(out TimeSpan elapsed)
    {
        lock (_gate)
        {
            if (HeldRecently(_active, _lastEnd))
            {
                elapsed = Stopwatch.GetElapsedTime(_joinedStart);
                return true;
            }

            if (_remote?.Read() is { } state && HeldRecently(state.Active, state.LastEnd))
            {
                elapsed = Stopwatch.GetElapsedTime(state.JoinedStart);
                return true;
            }

            elapsed = default;
            return false;
        }

        bool HeldRecently(long active, long lastEnd) =>
            active > 0 || (lastEnd != 0 && Stopwatch.GetElapsedTime(lastEnd) < grace);
    }

    // Returns once no compile has held a frame for the grace period, or after maxHold (DefaultMaxHold if none). A sleep shorter
    // than longSleep returns at once.
    public void HoldLongSleep(TimeSpan requested)
    {
        if (!enabled || requested < longSleep)
        {
            return;
        }

        var heldSince = Stopwatch.GetTimestamp();
        lock (_gate)
        {
            var holding = false;
            try
            {
                while (true)
                {
                    // A wait that has not lasted minimumWait yet holds nothing until it has.
                    var untilCounted = Timeout.InfiniteTimeSpan;
                    var counted = false;
                    var lastEnd = _lastEnd;
                    if (_active != 0)
                    {
                        var oldest = Stopwatch.GetElapsedTime(_joinedStart);
                        counted = oldest >= minimumWait;
                        untilCounted = counted ? Timeout.InfiniteTimeSpan : minimumWait - oldest;
                    }

                    // The other process's waits count as this one's (both read the same Stopwatch clock).
                    var remote = _remote;
                    if (remote is not null)
                    {
                        var state = remote.Read();
                        if (!counted && state.Active > 0)
                        {
                            var oldest = Stopwatch.GetElapsedTime(state.JoinedStart);
                            counted = oldest >= minimumWait;
                            var left = minimumWait - oldest;
                            untilCounted = counted ? Timeout.InfiniteTimeSpan
                                : untilCounted == Timeout.InfiniteTimeSpan || left < untilCounted ? left : untilCounted;
                        }

                        lastEnd = Math.Max(lastEnd, state.LastEnd);
                    }

                    var remaining = Timeout.InfiniteTimeSpan;
                    if (!counted)
                    {
                        var graceLeft = lastEnd == 0 ? TimeSpan.Zero : grace - Stopwatch.GetElapsedTime(lastEnd);
                        if (graceLeft <= TimeSpan.Zero)
                        {
                            return;
                        }

                        remaining = untilCounted == Timeout.InfiniteTimeSpan || graceLeft < untilCounted ? graceLeft : untilCounted;
                    }

                    var holdLeft = _maxHold - Stopwatch.GetElapsedTime(heldSince);
                    if (holdLeft <= TimeSpan.Zero)
                    {
                        return;
                    }

                    remaining = remaining == Timeout.InfiniteTimeSpan || holdLeft < remaining ? holdLeft : remaining;

                    if (!holding)
                    {
                        holding = true;
                        // Reported under the gate so the held and released lines keep their order.
                        if (_holding++ == 0)
                        {
                            held?.Invoke(true);
                        }
                    }

                    if (remote is not null && (remaining == Timeout.InfiniteTimeSpan || remaining > RemotePoll))
                    {
                        remaining = RemotePoll;
                    }

                    Monitor.Wait(_gate, remaining);
                }
            }
            finally
            {
                if (holding && --_holding == 0)
                {
                    held?.Invoke(false);
                }
            }
        }
    }

    private void End()
    {
        lock (_gate)
        {
            _active--;
            _lastAnyEnd = Stopwatch.GetTimestamp();
            if (Stopwatch.GetElapsedTime(_joinedStart, _lastAnyEnd) >= minimumWait)
            {
                _lastEnd = _lastAnyEnd;
            }

            PublishLocked();
            Monitor.PulseAll(_gate);
        }
    }

    private void PublishLocked() => _publisher?.Publish(new HostCompileStallState(_active, _joinedStart, _lastEnd));

    public readonly struct Scope : IDisposable
    {
        private readonly HostCompileStall? _owner;
        private readonly GuestGpuProgress? _compile;

        internal Scope(HostCompileStall? owner, GuestGpuProgress? compile)
        {
            _owner = owner;
            _compile = compile;
        }

        public void Dispose()
        {
            _owner?.End();
            _compile?.CompileEnded();
        }
    }
}

/// <summary>
/// What <see cref="HostCompileStall"/> carries between processes: the waits in progress, the Stopwatch timestamp the
/// first of the waits joined into the current one started at, and the one the last counted wait ended at (0 before the
/// first).
/// </summary>
public readonly record struct HostCompileStallState(long Active, long JoinedStart, long LastEnd);

/// <summary>Where one process's <see cref="HostCompileStall"/> publishes its waits and another reads them.</summary>
public interface IHostCompileStallChannel
{
    /// <summary>The publishing process, under its stall's lock (one writer).</summary>
    void Publish(in HostCompileStallState state);

    /// <summary>The reading process: a consistent copy of the last state published.</summary>
    HostCompileStallState Read();
}

// The lines HostCompileStall writes when long guest sleeps start and stop being held.
public static class HostCompileStallLog
{
    public const string Marker = "[KERNEL][INFO][COMPILE_HOLD] ";
    public const string HeldLine = Marker + "held: long guest sleeps wait for a host shader compile.";
    public const string ReleasedLine = Marker + "released: long guest sleeps run again.";

    // Whether line is one of those lines, and if so whether sleeps are held from it on.
    public static bool TryParse(string line, out bool held)
    {
        held = line.Contains(HeldLine, StringComparison.Ordinal);
        return held || line.Contains(ReleasedLine, StringComparison.Ordinal);
    }
}
