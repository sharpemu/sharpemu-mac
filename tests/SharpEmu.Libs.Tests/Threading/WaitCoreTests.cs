// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.CompilerServices;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Threading;
using Xunit;

namespace SharpEmu.Libs.Tests.Threading;

public sealed class WaitCoreTests
{
    [Fact]
    public void TimerServiceFiresInDeadlineOrderAndNotBeforeTheDeadline()
    {
        using var service = new GuestTimerService("test-timer-order");
        var fired = new List<(int Index, long At)>();
        using var done = new CountdownEvent(3);
        // The gaps leave room for the scheduling loop to be descheduled or JIT-compiled on a
        // loaded runner: a deadline passed before its timer is armed fires out of order by design.
        var start = Stopwatch.GetTimestamp();
        var deadlines = new[]
        {
            start + HostPreciseClock.MicrosecondsToTicks(300_000),
            start + HostPreciseClock.MicrosecondsToTicks(100_000),
            start + HostPreciseClock.MicrosecondsToTicks(200_000),
        };
        for (var i = 0; i < deadlines.Length; i++)
        {
            var index = i;
            service.Schedule(deadlines[i], _ =>
            {
                lock (fired)
                {
                    fired.Add((index, Stopwatch.GetTimestamp()));
                }

                done.Signal();
            }, null);
        }

        Assert.True(done.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(new[] { 1, 2, 0 }, fired.Select(item => item.Index));
        foreach (var (index, at) in fired)
        {
            Assert.True(at >= deadlines[index], $"timer {index} fired early");
        }
    }

    [Fact]
    public void TimerServiceCancelPreventsTheCallbackAndRescheduleMovesIt()
    {
        using var service = new GuestTimerService("test-timer-cancel");
        // The test's thread can be off the CPU for longer than the deadline, and then the timer fires first and is no
        // longer there to cancel: that says nothing about Cancel, so the next one gets more time.
        var canceledRan = new StrongBox<int>();
        GuestTimer canceled;
        var microseconds = 5_000;
        do
        {
            var ran = canceledRan = new StrongBox<int>();
            canceled = service.ScheduleAfterMicroseconds(microseconds, _ => Interlocked.Increment(ref ran.Value), null);
            microseconds *= 2;
        }
        while (!service.Cancel(canceled) && microseconds < 5_000_000);

        Assert.True(microseconds < 5_000_000, "no timer was canceled before it fired");
        Assert.False(service.Cancel(canceled));

        using var moved = new ManualResetEventSlim();
        var timer = service.ScheduleAfterMicroseconds(10_000_000, _ => moved.Set(), null);
        // Callbacks run in deadline order, so once the later one has run the canceled one had its turn.
        Assert.True(service.Reschedule(timer,
            Math.Max(HostPreciseClock.DeadlineAfterMicroseconds(1_000), canceled.DeadlineTimestamp + 1)));
        Assert.True(moved.Wait(TimeSpan.FromSeconds(9)), "the moved timer kept its first deadline");
        Assert.Equal(0, Volatile.Read(ref canceledRan.Value));
        Assert.Equal(0, service.PendingCount);
    }

    [Fact]
    public void TimerServiceIsPreciseForShortDeadlines()
    {
        // The service's contract is to add no polling quantum to the host's precise wait: its thread sleeps until
        // the earliest deadline (PreciseSignal: kqueue + mach_wait_until) and is woken at once by an earlier
        // timer. How late the host itself wakes a sleeping thread is not the service's to promise: a loaded or
        // virtualized runner (CI) has been seen to wake every precise wait ~2 ms late. So each sample is paired
        // with a reference that does exactly what the service thread does without the service: a thread of the
        // same class, parked in PreciseSignal.WaitUntil, woken by a signal, then waiting for a 500 µs deadline.
        // The old 1 ms polling added a uniform 0-1000 µs to every wait, ~500 µs to the median, so a median
        // excess under 300 µs over the reference rules it out whatever the host's own wake-up latency is.
        using var service = new GuestTimerService("test-timer-precision");
        using var reference = new ReferencePreciseWaiter();
        const int Samples = 21;

        (double Service, double Reference) MedianLatenessMicroseconds()
        {
            var serviceLateness = new List<double>(Samples);
            var referenceLateness = new List<double>(Samples);
            for (var i = 0; i < Samples; i++)
            {
                using var fired = new ManualResetEventSlim();
                var deadline = HostPreciseClock.DeadlineAfterMicroseconds(500);
                long firedAt = 0;
                service.Schedule(deadline, _ =>
                {
                    firedAt = Stopwatch.GetTimestamp();
                    fired.Set();
                }, null);
                Assert.True(fired.Wait(TimeSpan.FromSeconds(10)));
                Assert.True(firedAt >= deadline);
                serviceLateness.Add(HostPreciseClock.TicksToMicroseconds(firedAt - deadline));
                referenceLateness.Add(reference.MeasureLatenessMicroseconds(500));
            }

            serviceLateness.Sort();
            referenceLateness.Sort();
            return (serviceLateness[Samples / 2], referenceLateness[Samples / 2]);
        }

        // A round in which the timer thread was preempted more than the reference (every core busy) can still
        // exceed the bound; polling would exceed it in every round, so the best of a few rounds has to meet it.
        var rounds = new List<(double Service, double Reference)>();
        var bestExcess = double.MaxValue;
        for (var round = 0; round < 5 && bestExcess >= 300; round++)
        {
            var medians = MedianLatenessMicroseconds();
            rounds.Add(medians);
            bestExcess = Math.Min(bestExcess, medians.Service - medians.Reference);
        }

        Assert.True(
            bestExcess < 300,
            "median lateness over the reference precise wait, service/reference µs per round: " +
            string.Join(", ", rounds.Select(medians => $"{medians.Service}/{medians.Reference}")));
    }

    // What GuestTimerService's thread does for one timer, without the service: parked in a PreciseSignal wait,
    // woken by a signal carrying the deadline, then a precise wait until it.
    private sealed class ReferencePreciseWaiter : IDisposable
    {
        private readonly HostPreciseClock.PreciseSignal _signal = new();
        private readonly ManualResetEventSlim _fired = new();
        private readonly HostQosThread? _qosThread;
        private readonly Thread? _managedThread;
        private long _deadline = long.MaxValue;
        private long _firedAt;
        private volatile bool _stopping;

        public ReferencePreciseWaiter()
        {
            _qosThread = HostQosThread.TryStart("test-timer-reference", HostThreadQos.UserInteractive, 256 * 1024, Run, out _);
            if (_qosThread is null)
            {
                _managedThread = new Thread(Run, 256 * 1024)
                {
                    IsBackground = true,
                    Name = "test-timer-reference",
                    Priority = ThreadPriority.Highest,
                };
                _managedThread.Start();
            }
        }

        public double MeasureLatenessMicroseconds(long microseconds)
        {
            _fired.Reset();
            var deadline = HostPreciseClock.DeadlineAfterMicroseconds(microseconds);
            Volatile.Write(ref _deadline, deadline);
            _signal.Signal();
            Assert.True(_fired.Wait(TimeSpan.FromSeconds(10)));
            var firedAt = Volatile.Read(ref _firedAt);
            Assert.True(firedAt >= deadline);
            return HostPreciseClock.TicksToMicroseconds(firedAt - deadline);
        }

        private void Run()
        {
            while (!_stopping)
            {
                _ = _signal.WaitUntil(long.MaxValue);
                var deadline = Interlocked.Exchange(ref _deadline, long.MaxValue);
                if (_stopping || deadline == long.MaxValue)
                {
                    continue;
                }

                while (_signal.WaitUntil(deadline))
                {
                }

                Volatile.Write(ref _firedAt, Stopwatch.GetTimestamp());
                _fired.Set();
            }
        }

        public void Dispose()
        {
            _stopping = true;
            _signal.Signal();
            _ = _qosThread?.Join(5_000);
            _managedThread?.Join(5_000);
            _signal.Dispose();
            _fired.Dispose();
        }
    }

    [Fact]
    public void FifoQueueCompletesInArrivalOrderAndPriorityQueueByPriority()
    {
        var fifo = new WaitQueue();
        var a = new GuestWaiter(cooperative: false, 0, priority: 5);
        var b = new GuestWaiter(cooperative: false, 0, priority: 1);
        var c = new GuestWaiter(cooperative: false, 0, priority: 3);
        lock (fifo.Gate)
        {
            fifo.EnqueueLocked(a);
            fifo.EnqueueLocked(b);
            fifo.EnqueueLocked(c);
            Assert.Same(a, fifo.SatisfyFirstLocked());
            Assert.Same(b, fifo.SatisfyFirstLocked());
            Assert.Same(c, fifo.SatisfyFirstLocked());
            Assert.Null(fifo.SatisfyFirstLocked());
        }

        var prio = new WaitQueue(WaitQueueOrder.Priority);
        var d = new GuestWaiter(cooperative: false, 0, priority: 5);
        var e = new GuestWaiter(cooperative: false, 0, priority: 1);
        var f = new GuestWaiter(cooperative: false, 0, priority: 1);
        lock (prio.Gate)
        {
            prio.EnqueueLocked(d);
            prio.EnqueueLocked(e);
            prio.EnqueueLocked(f);
            Assert.Same(e, prio.SatisfyFirstLocked());
            Assert.Same(f, prio.SatisfyFirstLocked());
            Assert.Same(d, prio.SatisfyFirstLocked());
        }
    }

    [Fact]
    public void HostWaiterTimesOutAtItsDeadlineAndReportsNoRemainingTime()
    {
        var queue = new WaitQueue();
        var waiter = new GuestWaiter(cooperative: false, 0);
        var started = Stopwatch.GetTimestamp();
        lock (queue.Gate)
        {
            queue.EnqueueLocked(waiter);
            waiter.ArmDeadlineLocked(HostPreciseClock.DeadlineAfterMicroseconds(5_000));
        }

        Assert.Equal(GuestWaitStatus.TimedOut, waiter.WaitOnHost(null));
        Assert.True(Stopwatch.GetElapsedTime(started) >= TimeSpan.FromMilliseconds(5));
        Assert.Equal(0, waiter.RemainingMicroseconds);
        Assert.Equal(0, queue.Count);
    }

    [Fact]
    public void CompletingAWaiterReportsRemainingTimeAndCancelsItsTimer()
    {
        var queue = new WaitQueue();
        var waiter = new GuestWaiter(cooperative: false, 0);
        lock (queue.Gate)
        {
            queue.EnqueueLocked(waiter);
            waiter.ArmDeadlineLocked(HostPreciseClock.DeadlineAfterMicroseconds(10_000_000));
        }

        var batch = default(WakeBatch);
        lock (queue.Gate)
        {
            Assert.Equal(1, queue.CompleteAllLocked(GuestWaitStatus.Canceled, ref batch));
        }

        batch.WakeAll();
        Assert.Equal(GuestWaitStatus.Canceled, waiter.WaitOnHost(null));
        Assert.InRange(waiter.RemainingMicroseconds, 9_000_000, 10_000_000);
        Assert.False(waiter.TryCompleteLocked(GuestWaitStatus.Satisfied));
    }

    [Fact]
    public void ErrnoAdapterMapsBothConventions()
    {
        Assert.Equal(0, GuestErrno.ToSce(0));
        Assert.Equal(unchecked((int)0x80020055), GuestErrno.ToSce(GuestErrno.ECANCELED));
        Assert.Equal(unchecked((int)0x8002000D), GuestErrno.ToSce(GuestErrno.EACCES));
        Assert.Equal(unchecked((int)0x8002003C), GuestErrno.ToSce(GuestErrno.ETIMEDOUT));
        Assert.Equal(unchecked((int)0x80020001), GuestErrno.ToSce(GuestErrno.EPERM));
        Assert.Equal(unchecked((int)0x80020054), GuestErrno.ToSce(GuestErrno.EOVERFLOW));
        foreach (var errno in new[] { GuestErrno.EPERM, GuestErrno.EDEADLK, GuestErrno.EBUSY, GuestErrno.EAGAIN, GuestErrno.ETIMEDOUT, GuestErrno.ECANCELED, GuestErrno.EACCES, GuestErrno.EOVERFLOW })
        {
            Assert.Equal(errno, GuestErrno.FromSce(GuestErrno.ToSce(errno)));
        }
    }
}
