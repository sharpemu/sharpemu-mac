// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

public sealed class GuestTimerThreadTests
{
    private static readonly TimeSpan Wait = TimeSpan.FromSeconds(5);

    [Fact]
    public void TimersFireInDeadlineOrder()
    {
        // The delays are relative to each Schedule call: the order is only defined when the three calls span less
        // than the 10 ms between deadlines. A starved runner (load average ~200 on 10 cores) once spent over 20 ms
        // between them and the 30 ms timer was really due first; such a trial is retried.
        for (var attempt = 0; attempt < 5; attempt++)
        {
            var thread = new GuestTimerThread("test timers");
            var order = new ConcurrentQueue<int>();
            using var done = new CountdownEvent(3);
            var start = System.Diagnostics.Stopwatch.GetTimestamp();
            thread.Schedule(30_000_000, () => { order.Enqueue(3); done.Signal(); });
            thread.Schedule(10_000_000, () => { order.Enqueue(1); done.Signal(); });
            thread.Schedule(20_000_000, () => { order.Enqueue(2); done.Signal(); });
            var span = System.Diagnostics.Stopwatch.GetElapsedTime(start);
            Assert.True(done.Wait(Wait));
            if (span >= TimeSpan.FromMilliseconds(10)) continue;
            Assert.Equal([1, 2, 3], order.ToArray());
            return;
        }

        Assert.Fail("Could not schedule the three timers within 10 ms.");
    }

    [Fact]
    public void CancelledTimerNeverFires()
    {
        // The timer thread is held in a callback while the timer is armed and cancelled, so a test thread that stalls past
        // the deadline between the two calls cannot let it fire before it is cancelled. The marker is due after it.
        var thread = new GuestTimerThread("test timers");
        using var held = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        thread.Schedule(0, () =>
        {
            held.Set();
            release.Wait();
        });
        Assert.True(held.Wait(Wait));
        var fired = 0;
        using var marker = new ManualResetEventSlim();
        var timer = thread.Schedule(20_000_000, () => Interlocked.Increment(ref fired));
        timer.Cancel();
        Assert.False(timer.Change(0));
        thread.Schedule(60_000_000, marker.Set);
        release.Set();
        Assert.True(marker.Wait(Wait));
        Assert.Equal(0, Volatile.Read(ref fired));
    }

    [Fact]
    public void ChangeEarlierFiresOnceAtTheNewDeadline()
    {
        var thread = new GuestTimerThread("test timers");
        var fired = 0;
        using var signal = new ManualResetEventSlim();
        var timer = thread.Schedule(10_000_000_000, () => { Interlocked.Increment(ref fired); signal.Set(); });
        timer.Change(5_000_000);
        Assert.True(signal.Wait(Wait));
        Thread.Sleep(30);
        Assert.Equal(1, Volatile.Read(ref fired));
    }

    [Fact]
    public void ChangeLaterSkipsTheOldDeadline()
    {
        // The timer thread is held in a callback while the timer is armed and moved later, so a test thread that stalls
        // past the old deadline between the two calls cannot let it fire first: when the thread is released, the old
        // deadline is due and must be skipped. Timers on one thread fire in deadline order, so the marker, due after the
        // new deadline, shows that no second firing is still to come.
        var thread = new GuestTimerThread("test timers");
        using var held = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        thread.Schedule(0, () =>
        {
            held.Set();
            release.Wait();
        });
        Assert.True(held.Wait(Wait));
        long firedAt = 0;
        var fired = 0;
        var timer = thread.Schedule(5_000_000, () =>
        {
            Volatile.Write(ref firedAt, System.Diagnostics.Stopwatch.GetTimestamp());
            Interlocked.Increment(ref fired);
        });
        var before = System.Diagnostics.Stopwatch.GetTimestamp();
        Assert.True(timer.Change(80_000_000));
        using var marker = new ManualResetEventSlim();
        thread.Schedule(120_000_000, marker.Set);
        release.Set();

        Assert.True(marker.Wait(Wait));
        Assert.Equal(1, Volatile.Read(ref fired));
        Assert.True(System.Diagnostics.Stopwatch.GetElapsedTime(before, Volatile.Read(ref firedAt)) >= TimeSpan.FromMilliseconds(80));
    }

    [Fact]
    public void DisarmedTimerCanBeArmedAgainAndFiredTimerCanBeRearmed()
    {
        var thread = new GuestTimerThread("test timers");
        var fired = 0;
        using var second = new CountdownEvent(2);
        var timer = thread.Create(() => { Interlocked.Increment(ref fired); second.Signal(); });
        timer.Change(10_000_000);
        timer.Change(-1);
        Thread.Sleep(40);
        Assert.Equal(0, Volatile.Read(ref fired));
        timer.Change(1_000_000);
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref fired) == 1, Wait));
        timer.Change(1_000_000);
        Assert.True(second.Wait(Wait));
    }

    [Fact]
    public void PostRunsOnTheTimerThread()
    {
        var thread = new GuestTimerThread("test timer thread");
        string? name = null;
        using var signal = new ManualResetEventSlim();
        thread.Post(() => { name = Thread.CurrentThread.Name; signal.Set(); });
        Assert.True(signal.Wait(Wait));
        Assert.Equal("test timer thread", name);
    }

    [Fact]
    public void ManyCancelledTimersDoNotDelayALiveOne()
    {
        var thread = new GuestTimerThread("test timers");
        for (var i = 0; i < 5000; i++)
            thread.Schedule(60_000_000_000, static () => { }).Cancel();
        using var signal = new ManualResetEventSlim();
        thread.Schedule(1_000_000, signal.Set);
        Assert.True(signal.Wait(Wait));
    }

    [Fact]
    public void CancelAndWaitWaitsForARunningCallback()
    {
        var thread = new GuestTimerThread("test timers");
        using var entered = new ManualResetEventSlim();
        var finished = 0;
        var timer = thread.Schedule(0, () =>
        {
            entered.Set();
            Thread.Sleep(100);
            Volatile.Write(ref finished, 1);
        });
        Assert.True(entered.Wait(Wait));
        timer.CancelAndWait();
        Assert.Equal(1, Volatile.Read(ref finished));
    }
    [Fact]
    public void LongTimeoutDoesNotWrapIntoThePast()
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        Assert.True(GuestTimerThread.DeadlineAfter(3_600_000_000_000) > now);
        Assert.True(GuestTimerThread.DeadlineAfter(long.MaxValue) > GuestTimerThread.DeadlineAfter(3_600_000_000_000));

        var thread = new GuestTimerThread("test timers");
        var fired = 0;
        using var marker = new ManualResetEventSlim();
        var timer = thread.Schedule(3_600_000_000_000, () => Interlocked.Increment(ref fired));
        thread.Schedule(50_000_000, marker.Set);
        Assert.True(marker.Wait(Wait));
        Assert.Equal(0, Volatile.Read(ref fired));
        timer.Cancel();
    }

    [Fact]
    public void ZeroTimeoutFiresAtOnce()
    {
        var thread = new GuestTimerThread("test timers");
        using var marker = new ManualResetEventSlim();
        thread.Schedule(0, marker.Set);
        Assert.True(marker.Wait(Wait));
    }
    // Short timers spin to their deadline and long ones sleep; neither may fire before its deadline.
    [Theory]
    [InlineData(500_000L)]
    [InlineData(15_000_000L)]
    public void ATimerNeverFiresBeforeItsDeadline(long nanoseconds)
    {
        var thread = new GuestTimerThread("test timers");
        using var fired = new ManualResetEventSlim();
        long firedAt = 0;
        var armedAt = System.Diagnostics.Stopwatch.GetTimestamp();
        thread.Schedule(nanoseconds, () => { firedAt = System.Diagnostics.Stopwatch.GetTimestamp(); fired.Set(); });
        Assert.True(fired.Wait(Wait));
        var elapsed = (firedAt - armedAt) * 1_000_000_000.0 / System.Diagnostics.Stopwatch.Frequency;
        Assert.True(elapsed >= nanoseconds, $"fired after {elapsed} ns");
    }
}
