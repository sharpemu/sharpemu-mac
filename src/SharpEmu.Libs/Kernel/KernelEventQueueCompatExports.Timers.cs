// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Threading;
using System.Diagnostics;
using System.Threading;

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// Schedules a callback at a host <see cref="Stopwatch"/> timestamp. Timer
/// knotes (EVFILT_TIMER, HR timers) only depend on this seam, so tests can
/// replace the guest timer service through
/// <see cref="KernelEventQueueCompatExports.TimerScheduler"/>.
/// </summary>
internal interface IEqueueTimerScheduler
{
    /// <summary>
    /// Runs <paramref name="callback"/> once at or after
    /// <paramref name="dueTimestamp"/>; disposing the result cancels it. Never runs
    /// the callback inline, even for a past deadline: the HR timer re-arm schedules
    /// under _eventQueueGate, which must stay a leaf lock.
    /// </summary>
    IDisposable Schedule(long dueTimestamp, Action<object?> callback, object? state);
}

/// <summary>
/// Timer knotes on the shared guest timer service: one precise min-heap thread
/// serves every deadline, so equeue timers order with the other guest timers.
/// </summary>
internal sealed class GuestTimerServiceEqueueScheduler : IEqueueTimerScheduler
{
    public static GuestTimerServiceEqueueScheduler Instance { get; } = new();

    private sealed class Handle(SharpEmu.Libs.Threading.GuestTimer timer) : IDisposable
    {
        public void Dispose() => GuestTimerService.Shared.Cancel(timer);
    }

    public IDisposable Schedule(long dueTimestamp, Action<object?> callback, object? state) =>
        new Handle(GuestTimerService.Shared.Schedule(dueTimestamp, callback, state));
}

public static partial class KernelEventQueueCompatExports
{
    private const uint NoteSeconds = 0x01;
    private const uint NoteMilliseconds = 0x02;
    private const uint NoteMicroseconds = 0x04;
    private const uint NoteNanoseconds = 0x08;

    private static IEqueueTimerScheduler _timerScheduler = GuestTimerServiceEqueueScheduler.Instance;

    /// <summary>
    /// The scheduler every timer knote arms. Integration point for the guest
    /// timer service; replaced only before guest code runs (tests, startup).
    /// </summary>
    internal static IEqueueTimerScheduler TimerScheduler
    {
        get => Volatile.Read(ref _timerScheduler);
        set => Volatile.Write(ref _timerScheduler, value ?? GuestTimerServiceEqueueScheduler.Instance);
    }

    // One armed expiry of a timer knote. The knote holds the current arm in
    // TimerToken; a firing arm that is no longer current is ignored.
    private sealed class TimerArm : IDisposable
    {
        public required Knote Knote { get; init; }
        public IDisposable? Handle;
        // An HR timer's interval on the guest clock (default for other timers): an expiry a GuestClockHold
        // overlapped waits for the guest time still owed instead of firing at its host deadline.
        public KernelWaitDeadline Deadline { get; init; }
        // In _parkedHrTimers; written under _eventQueueGate.
        public int Parked;
        private int _cancelled;

        public bool Cancelled => Volatile.Read(ref _cancelled) != 0;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _cancelled, 1) == 0)
            {
                Interlocked.Exchange(ref Handle, null)?.Dispose();
                // Full fence above: either this sees Parked or ParkHrTimerLocked sees Cancelled.
                if (Volatile.Read(ref Parked) != 0)
                {
                    UnparkHrTimer(this);
                }
            }
        }
    }

    // HR timer arms whose host deadline passed while the guest clock was held and that still owe guest time: they wait
    // for the outer release (GuestClockHold.Resumed) without occupying a timer thread. The set and its subscription
    // are guarded by _eventQueueGate, a leaf lock: it is taken inside a queue's Gate, never the other way round.
    private static HashSet<TimerArm>? _parkedHrTimers;
    private static int _hrTimerResumePending;

    [SysAbiExport(
        Nid = "R74tt43xP6k",
        ExportName = "sceKernelAddHRTimerEvent",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAddHrTimerEvent(CpuContext ctx)
    {
        var handle = ctx[CpuRegister.Rdi];
        var id = unchecked((int)ctx[CpuRegister.Rsi]);
        var timespecAddress = ctx[CpuRegister.Rdx];
        var userData = ctx[CpuRegister.Rcx];

        if (timespecAddress == 0 ||
            !ctx.TryReadUInt64(timespecAddress, out var secondsBits) ||
            !ctx.TryReadUInt64(timespecAddress + sizeof(ulong), out var nanosecondsBits))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        var seconds = unchecked((long)secondsBits);
        var nanoseconds = unchecked((long)nanosecondsBits);
        if (seconds < 0 || nanoseconds < 0 || nanoseconds >= 1_000_000_000 ||
            seconds > (long.MaxValue - nanoseconds) / 1_000_000_000)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var totalNanoseconds = seconds * 1_000_000_000 + nanoseconds;
        if (!AddTimerKnote(
                handle,
                unchecked((uint)id),
                KernelEventFilterHrTimer,
                userData,
                KernelEventFlagOneShot | KernelEventFlagClear,
                NanosecondsToTicks(totalNanoseconds),
                periodic: false,
                guestDeadline: KernelWaitDeadline.AfterNanoseconds(totalNanoseconds)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        TraceEventQueue(ctx, "add_hrtimer", handle, $"id={id} ns={totalNanoseconds} user_data=0x{userData:X16}");
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "J+LF6LwObXU",
        ExportName = "sceKernelDeleteHRTimerEvent",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDeleteHrTimerEvent(CpuContext ctx)
    {
        var handle = ctx[CpuRegister.Rdi];
        var id = unchecked((int)ctx[CpuRegister.Rsi]);
        var deleted = DeleteRegisteredEvent(handle, unchecked((uint)id), KernelEventFilterHrTimer);
        TraceEventQueue(ctx, "delete_hrtimer", handle, $"id={id}");
        return deleted
            ? (int)OrbisGen2Result.ORBIS_GEN2_OK
            : (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
    }

    /// <summary>
    /// sceKernelAddTimerEvent(eq, id, usec, udata): a periodic EVFILT_TIMER knote.
    /// It is implicitly EV_CLEAR and reports the expirations since the last
    /// delivery in data. Re-adding restarts the period.
    /// </summary>
    [SysAbiExport(
        Nid = "57ZK+ODEXWY",
        ExportName = "sceKernelAddTimerEvent",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAddTimerEvent(CpuContext ctx)
    {
        var handle = ctx[CpuRegister.Rdi];
        var id = unchecked((int)ctx[CpuRegister.Rsi]);
        var microseconds = unchecked((uint)ctx[CpuRegister.Rdx]);
        var userData = ctx[CpuRegister.Rcx];
        if (!AddTimerKnote(
                handle,
                unchecked((uint)id),
                KernelEventFilterTimer,
                userData,
                KernelEventFlagClear,
                NanosecondsToTicks(microseconds * 1000L),
                periodic: true))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        TraceEventQueue(ctx, "add_timer", handle, $"id={id} usec={microseconds} user_data=0x{userData:X16}");
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "YWQFUyXIVdU",
        ExportName = "sceKernelDeleteTimerEvent",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDeleteTimerEvent(CpuContext ctx)
    {
        var handle = ctx[CpuRegister.Rdi];
        var id = unchecked((int)ctx[CpuRegister.Rsi]);
        var deleted = DeleteRegisteredEvent(handle, unchecked((uint)id), KernelEventFilterTimer);
        TraceEventQueue(ctx, "delete_timer", handle, $"id={id}");
        return deleted
            ? (int)OrbisGen2Result.ORBIS_GEN2_OK
            : (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
    }

    private static long NanosecondsToTicks(long nanoseconds)
    {
        if (nanoseconds <= 0)
        {
            return 0;
        }

        var ticks = (Int128)nanoseconds * Stopwatch.Frequency / 1_000_000_000;
        return ticks > long.MaxValue / 4 ? long.MaxValue / 4 : Math.Max(1L, (long)ticks);
    }

    // kevent EVFILT_TIMER data: the period in the unit selected by fflags (ms by default).
    private static long TimerDataToNanoseconds(ulong data, uint fflags)
    {
        var value = (long)Math.Min(data, (ulong)long.MaxValue);
        Int128 nanoseconds = (fflags & (NoteSeconds | NoteMilliseconds | NoteMicroseconds | NoteNanoseconds)) switch
        {
            NoteSeconds => (Int128)value * 1_000_000_000,
            NoteMicroseconds => (Int128)value * 1000,
            NoteNanoseconds => value,
            _ => (Int128)value * 1_000_000,
        };
        return nanoseconds > long.MaxValue ? long.MaxValue : (long)nanoseconds;
    }

    private static bool AddTimerKnote(
        ulong handle,
        ulong ident,
        short filter,
        ulong userData,
        ushort flags,
        long periodTicks,
        bool periodic,
        uint sfflags = 0,
        ulong sdata = 0,
        KernelWaitDeadline guestDeadline = default)
    {
        if (!TryGetLiveEventQueue(handle, out var state))
        {
            return false;
        }

        IDisposable? previous;
        lock (state.Gate)
        {
            if (state.Deleted)
            {
                return false;
            }

            var knote = AttachOrUpdateLocked(state, ident, filter, userData, flags, sfflags, sdata, out var created);
            if (!created && filter == KernelEventFilterHrTimer)
            {
                // Re-arming an HR timer discards an undelivered expiry.
                DeactivateLocked(state, knote);
                ResetPendingLocked(knote);
            }

            previous = knote.TimerToken as IDisposable;
            knote.TimerToken = null;
            knote.TimerPeriodTicks = periodic ? periodTicks : -1;
            ArmTimerLocked(state, knote, System.Diagnostics.Stopwatch.GetTimestamp() + periodTicks, guestDeadline);
        }

        previous?.Dispose();
        Signal(state);
        return true;
    }

    // A periodic knote with a zero period is always expired: it is activated now
    // and again every time a delivery clears it (see OnClearedLocked).
    private static void ArmTimerLocked(Kqueue state, Knote knote, long dueTimestamp, KernelWaitDeadline guestDeadline = default)
    {
        if (knote.TimerPeriodTicks == 0)
        {
            knote.Data = SaturatingIncrement(knote.Data);
            ActivateLocked(state, knote);
            return;
        }

        knote.TimerNextDue = dueTimestamp;
        var arm = new TimerArm { Knote = knote, Deadline = guestDeadline };
        knote.TimerToken = arm;
        ScheduleArm(arm, dueTimestamp);
    }

    // (Re)arms one expiry of `arm`. Safe against a concurrent Dispose: an arm cancelled meanwhile drops the handle.
    private static void ScheduleArm(TimerArm arm, long dueTimestamp)
    {
        var handle = TimerScheduler.Schedule(dueTimestamp, static s => FireTimer((TimerArm)s!), arm);
        Interlocked.Exchange(ref arm.Handle, handle)?.Dispose();
        if (arm.Cancelled)
        {
            Interlocked.Exchange(ref arm.Handle, null)?.Dispose();
        }
    }

    private static long HostDeadlineAfterTicks(long ticks)
    {
        var now = Stopwatch.GetTimestamp();
        return ticks >= long.MaxValue - now ? long.MaxValue : now + Math.Max(0, ticks);
    }

    // Under the arm's queue Gate. Parks an HR timer expiry that still owes guest time while the clock is held.
    private static void ParkHrTimerLocked(TimerArm arm, long generation)
    {
        lock (_eventQueueGate)
        {
            if (_parkedHrTimers is null)
            {
                _parkedHrTimers = [];
                GuestClockHold.Resumed += ResumeHrTimers;
            }

            _parkedHrTimers.Add(arm);
            Interlocked.Exchange(ref arm.Parked, 1);
            if (arm.Cancelled)
            {
                // Deleted while it was being parked: Dispose may have missed Parked.
                RemoveParkedHrTimerLocked(arm);
                return;
            }

            // A release that ran before the subscription (or before Parked was set) is not missed.
            if (generation != GuestClockHold.Generation)
            {
                ResumeHrTimersLocked();
            }
        }
    }

    private static void UnparkHrTimer(TimerArm arm)
    {
        lock (_eventQueueGate)
        {
            RemoveParkedHrTimerLocked(arm);
        }
    }

    private static void RemoveParkedHrTimerLocked(TimerArm arm)
    {
        Volatile.Write(ref arm.Parked, 0);
        if (_parkedHrTimers is { } timers && timers.Remove(arm) && timers.Count == 0)
        {
            _parkedHrTimers = null;
            GuestClockHold.Resumed -= ResumeHrTimers;
        }
    }

    // GuestClockHold.Resumed, on the releasing thread (in the two-process split, the guest process's reader of the GPU
    // process's notices): it must not block, so a busy gate hands the re-arm to the timer service thread, once.
    private static void ResumeHrTimers()
    {
        if (Monitor.TryEnter(_eventQueueGate))
        {
            try
            {
                ResumeHrTimersLocked();
            }
            finally
            {
                Monitor.Exit(_eventQueueGate);
            }

            return;
        }

        if (Interlocked.Exchange(ref _hrTimerResumePending, 1) != 0)
        {
            return;
        }

        _ = GuestTimerService.Shared.Schedule(
            Stopwatch.GetTimestamp(),
            static _ =>
            {
                lock (_eventQueueGate)
                {
                    Interlocked.Exchange(ref _hrTimerResumePending, 0);
                    ResumeHrTimersLocked();
                }
            },
            null);
    }

    // Re-arms parked expiries for the guest time they still owe. If the clock is held again already, only those that
    // owe nothing fire now; the rest stay parked (and subscribed) for the next release.
    private static void ResumeHrTimersLocked()
    {
        if (_parkedHrTimers is not { } timers)
        {
            return;
        }

        if ((GuestClockHold.Generation & 1) != 0)
        {
            timers.RemoveWhere(static arm =>
            {
                if (arm.Deadline.RemainingTicks != 0)
                {
                    return false;
                }

                Volatile.Write(ref arm.Parked, 0);
                ScheduleArm(arm, Stopwatch.GetTimestamp());
                return true;
            });
            if (timers.Count != 0)
            {
                return;
            }
        }

        _parkedHrTimers = null;
        GuestClockHold.Resumed -= ResumeHrTimers;
        foreach (var arm in timers)
        {
            Volatile.Write(ref arm.Parked, 0);
            ScheduleArm(arm, HostDeadlineAfterTicks(arm.Deadline.RemainingTicks));
        }
    }

    internal static object? HrTimerArmForTest(ulong handle, int id)
    {
        if (!TryGetLiveEventQueue(handle, out var state))
        {
            return null;
        }

        lock (state.Gate)
        {
            return state.Knotes.TryGetValue((unchecked((uint)id), KernelEventFilterHrTimer), out var knote)
                ? knote.TimerToken
                : null;
        }
    }

    internal static object? EventQueueGateForTest(ulong handle) =>
        TryGetLiveEventQueue(handle, out var state) ? state.Gate : null;

    private static void FireTimer(TimerArm arm)
    {
        var knote = arm.Knote;
        var state = knote.Owner;
        lock (state.Gate)
        {
            if (arm.Cancelled || knote.Dropped || state.Deleted || !ReferenceEquals(knote.TimerToken, arm))
            {
                return;
            }

            // An HR timer counts guest time: past its host deadline, an interval a GuestClockHold overlapped still
            // owes the guest time left. While the clock is held the expiry parks until the release re-arms it;
            // otherwise it re-arms for what is left. An expiry that owes nothing fires, even while held.
            var generation = GuestClockHold.Generation;
            var owed = arm.Deadline.OverlappedHoldAt(generation) ? arm.Deadline.RemainingTicks : 0;
            if (owed > 0)
            {
                if ((generation & 1) != 0)
                {
                    ParkHrTimerLocked(arm, generation);
                }
                else
                {
                    ScheduleArm(arm, HostDeadlineAfterTicks(owed));
                }

                return;
            }

            knote.TimerToken = null;
            var expirations = 1UL;
            var now = System.Diagnostics.Stopwatch.GetTimestamp();
            if (knote.TimerPeriodTicks > 0 && (knote.Flags & KernelEventFlagOneShot) == 0)
            {
                // Drift-free: the next expiry is a whole number of periods after
                // the previous one; periods missed while the host lagged count.
                var next = knote.TimerNextDue + knote.TimerPeriodTicks;
                if (now >= next)
                {
                    var missed = (now - knote.TimerNextDue) / knote.TimerPeriodTicks;
                    expirations += (ulong)missed;
                    next = knote.TimerNextDue + ((missed + 1) * knote.TimerPeriodTicks);
                }

                ArmTimerLocked(state, knote, next);
            }

            knote.Data = knote.Filter == KernelEventFilterHrTimer
                ? 1
                : SaturatingAdd(knote.Data, expirations);
            ActivateLocked(state, knote);
        }

        Signal(state, _logEqueue ? $"source=timer ident=0x{knote.Ident:X16} filter={knote.Filter}" : null);
    }

    private static ulong SaturatingAdd(ulong left, ulong right) =>
        left > ulong.MaxValue - right ? ulong.MaxValue : left + right;

    private static ulong SaturatingIncrement(ulong value) => SaturatingAdd(value, 1);

    // Called after an EV_CLEAR delivery reset the knote.
    private static void OnClearedLocked(Kqueue state, Knote knote)
    {
        if (knote.Filter == KernelEventFilterUser)
        {
            // filt_usertouch(EVENT_PROCESS) with EV_CLEAR forgets fflags and data.
            knote.SFflags = 0;
            knote.SData = 0;
            return;
        }

        if (knote.Filter == KernelEventFilterTimer && knote.TimerPeriodTicks == 0 && !knote.Disabled)
        {
            knote.Data = 1;
            knote.Triggered = true;
            if (!knote.Queued)
            {
                state.Active.AddLast(knote);
                knote.Queued = true;
            }
        }
    }
}
