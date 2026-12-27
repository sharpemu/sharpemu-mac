// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

// A long guest sleep does not return while the host compiles a pipeline a frame waits for, nor within the grace after;
// short sleeps, sleeps with no stall, and a disabled gate return at once.
public sealed class HostCompileStallTests
{
    private static readonly TimeSpan LongSleep = TimeSpan.FromMilliseconds(100);
    private static readonly TimeSpan Grace = TimeSpan.FromMilliseconds(200);
    private static readonly TimeSpan Quick = TimeSpan.FromMilliseconds(50);
    private static readonly TimeSpan MinimumWait = TimeSpan.FromMilliseconds(100);
    private static readonly TimeSpan JoinGap = TimeSpan.FromMilliseconds(50);
    // "At once", and how long a test waits for another thread: far above what a loaded machine delays a thread by (the
    // CI runner overshot 50 and 100 ms margins) and far below the hold a failing case shows (DefaultMaxHold, or a grace
    // the test makes longer than this). No test asserts on a margin a late thread can cross.
    private static readonly TimeSpan Prompt = TimeSpan.FromSeconds(1);
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(5);
    // Longer than any scheduling delay a test tolerates, so a hold that ran to it is told from a late return.
    private static readonly TimeSpan MissedEndHold = TimeSpan.FromSeconds(30);

    [Fact]
    public void ALongSleepWithNoStallReturnsAtOnce()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true);
        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < Prompt);
    }

    [Fact]
    public void AShortSleepDuringAStallReturnsAtOnce()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true);
        using var compile = stall.Begin();
        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromMilliseconds(10))) < Prompt);
    }

    [Fact]
    public void ADisabledGateDoesNotHoldALongSleep()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: false);
        using var compile = stall.Begin();
        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < Prompt);
    }

    [Fact]
    public void WaitingForIsTheTimeOfTheWaitsInProgress()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, joinGap: Prompt);
        Assert.Equal(TimeSpan.Zero, stall.WaitingFor);
        using (stall.Begin())
        {
            Thread.Sleep(Quick);
            Assert.True(stall.WaitingFor >= Quick);
        }

        // Within the grace a sleep is still held, but no frame waits.
        Assert.Equal(TimeSpan.Zero, stall.WaitingFor);
        using (stall.Begin())
        {
            // A wait that follows at once belongs to the same stall.
            Assert.True(stall.WaitingFor >= Quick);
        }
    }

    // The guest stall watchdog counts a compile as the GPU side working (GuestGpuProgress), whether or not it holds sleeps.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWaitForACompileCountsAsGpuProgress(bool enabled)
    {
        var progress = new GuestGpuProgress();
        var stall = new HostCompileStall(LongSleep, Grace, enabled, progress: progress);
        using (stall.Begin())
        {
            Assert.Equal(1, progress.Sample().Compiles);
        }

        Assert.Equal(0, progress.Sample().Compiles);
        Assert.NotEqual(0, progress.Sample().LastWork);
    }

    // A thread that waits for the GPU worker holds sleeps as a compile does, but says nothing about the worker, which may
    // be stuck: counted as progress it would keep the watchdog from ever ending a hung run.
    [Fact]
    public void AWaitForTheWorkerHoldsSleepsAndIsNoProgress()
    {
        var progress = new GuestGpuProgress();
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, progress: progress);
        var wait = stall.BeginWorkerWait();
        var (sleeper, _) = StartSleeper(stall);

        Assert.True(SpinWait.SpinUntil(() => stall.IsHolding, Patience));
        Assert.Equal(default, progress.Sample() with { SampledAt = 0 });
        wait.Dispose();
        Assert.Equal(default, progress.Sample() with { SampledAt = 0 });
        Assert.True(sleeper.Join(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public void AnActiveWaitHoldsFramesFromItsStart()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true);
        Assert.False(stall.HeldFramesRecently(out _));

        using var compile = stall.Begin();
        Thread.Sleep(20);
        Assert.True(stall.HeldFramesRecently(out var elapsed));
        Assert.True(elapsed >= TimeSpan.FromMilliseconds(10), $"elapsed {elapsed.TotalMilliseconds} ms");
    }

    [Fact]
    public void FramesCountAsHeldThroughTheGapsOfAStall()
    {
        // The grace of the first is one no late thread outlasts, that of the second one a short sleep does.
        var stall = new HostCompileStall(LongSleep, MissedEndHold, enabled: true);
        Assert.False(stall.HeldFramesRecently(out _));

        stall.Begin().Dispose();
        Assert.True(stall.HeldFramesRecently(out _));

        var over = new HostCompileStall(LongSleep, Grace, enabled: true);
        over.Begin().Dispose();
        Thread.Sleep(Grace + TimeSpan.FromMilliseconds(50));
        Assert.False(over.HeldFramesRecently(out _));
    }

    // Under the two-process split the frames wait in the GPU process, and the guest process asks.
    [Fact]
    public void FramesTheOtherProcessHoldsCountAsHeld()
    {
        var channel = new FakeChannel();
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true) { Remote = channel };
        Assert.False(stall.HeldFramesRecently(out _));

        var gpuProcess = new HostCompileStall(LongSleep, Grace, enabled: true) { Publisher = channel };
        using var wait = gpuProcess.BeginWorkerWait();
        Thread.Sleep(20);
        Assert.True(stall.HeldFramesRecently(out var elapsed));
        Assert.True(elapsed >= TimeSpan.FromMilliseconds(10), $"elapsed {elapsed.TotalMilliseconds} ms");
    }

    [Fact]
    public void ADisabledGateHoldsNoFrames()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: false);
        using var compile = stall.Begin();
        Assert.False(stall.HeldFramesRecently(out _));
    }

    [Fact]
    public void ALongSleepReturnsOnlyAfterTheStallAndItsGrace()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true);
        var compile = stall.Begin();
        var (sleeper, returned) = StartSleeper(stall);

        Thread.Sleep(200);
        Assert.True(sleeper.IsAlive);
        var ended = Stopwatch.GetTimestamp();
        compile.Dispose();

        Assert.True(sleeper.Join(TimeSpan.FromSeconds(5)));
        var held = Stopwatch.GetElapsedTime(ended, returned());
        Assert.True(held >= Grace - TimeSpan.FromMilliseconds(10), $"returned {held.TotalMilliseconds} ms after the stall");
    }

    [Fact]
    public void OverlappingStallsHoldUntilTheLastEnds()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true);
        var first = stall.Begin();
        var second = stall.Begin();
        var (sleeper, _) = StartSleeper(stall);

        first.Dispose();
        Thread.Sleep(Grace + Quick);
        Assert.True(sleeper.IsAlive);
        second.Dispose();
        Assert.True(sleeper.Join(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public void HeldSleepsAreReportedOnceWhenTheFirstIsHeldAndTheLastReturns()
    {
        var reports = new List<bool>();
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, held => reports.Add(held));
        stall.HoldLongSleep(TimeSpan.FromSeconds(1));
        Assert.Empty(reports);

        var compile = stall.Begin();
        var (first, _) = StartSleeper(stall);
        var (second, _) = StartSleeper(stall);
        // One sleep is held before the stall ends; the other joins it, or arrives after the grace and is not held.
        Assert.True(SpinWait.SpinUntil(() => stall.IsHolding, Patience));
        compile.Dispose();
        Assert.True(first.Join(TimeSpan.FromSeconds(5)));
        Assert.True(second.Join(TimeSpan.FromSeconds(5)));

        Assert.Equal([true, false], reports);
    }

    [Theory]
    [InlineData(HostCompileStallLog.HeldLine, true)]
    [InlineData("[12:00:00] " + HostCompileStallLog.ReleasedLine, false)]
    public void TheLauncherReadsTheHeldState(string line, bool held)
    {
        Assert.True(HostCompileStallLog.TryParse(line, out var parsed));
        Assert.Equal(held, parsed);
        Assert.False(HostCompileStallLog.TryParse("[KERNEL][INFO] something else", out _));
    }

    // The split: the waits are another process's (Remote). A long sleep is held while the remote has a counted wait,
    // returns promptly once it ended and its grace ran out, and a short sleep is never held; the held lines are this
    // process's.
    [Fact]
    public void ALongSleepIsHeldWhileTheRemoteWaitsAndReturnsWhenItEnds()
    {
        var reports = new List<bool>();
        var remote = new FakeChannel();
        // A max hold no scheduling delay reaches: a sleep that missed the end returns only after it (or the join gives up).
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, held => reports.Add(held), MinimumWait, maxHold: MissedEndHold) { Remote = remote };
        remote.Publish(new HostCompileStallState(1, Stopwatch.GetTimestamp(), 0));
        // A wait counts once it lasted the minimum.
        Thread.Sleep(MinimumWait + TimeSpan.FromMilliseconds(30));

        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromMilliseconds(10))) < Prompt);
        var (sleeper, returned) = StartSleeper(stall);
        Assert.True(SpinWait.SpinUntil(() => stall.IsHolding, Patience));
        Thread.Sleep(TimeSpan.FromMilliseconds(250));
        Assert.Equal(0, returned());
        Assert.True(stall.IsHolding);

        var pausedBefore = GC.GetTotalPauseDuration();
        var ended = Stopwatch.GetTimestamp();
        remote.Publish(new HostCompileStallState(0, 0, ended));
        var published = Stopwatch.GetElapsedTime(ended);
        Assert.True(sleeper.Join(MissedEndHold + Patience));
        var held = Stopwatch.GetElapsedTime(ended, returned());
        // Not before the grace, and because of the end, not the max hold. The held sleep reads the remote every 4 ms and
        // returns at the first read past LastEnd + grace, so anything beyond that is the sleeper (or this thread, before
        // it published) not running: a full Libs run once kept it 2.4 s, so the upper bound is the max hold's, not a
        // scheduling margin.
        Assert.True(held >= Grace - TimeSpan.FromMilliseconds(20) && held < MissedEndHold - Patience,
            $"held {held.TotalMilliseconds:F0} ms after the end (grace {Grace.TotalMilliseconds:F0} ms, max hold " +
            $"{MissedEndHold.TotalSeconds:F0} s); published {published.TotalMilliseconds:F0} ms after the end; GC pauses " +
            $"meanwhile {(GC.GetTotalPauseDuration() - pausedBefore).TotalMilliseconds:F0} ms");
        Assert.False(stall.IsHolding);
        Assert.Equal([true, false], reports);
    }

    [Fact]
    public void ARemoteThatNeverWaitedHoldsNothing()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait) { Remote = new FakeChannel() };
        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < Prompt);
    }

    // The publishing side writes every change of its waits, under its lock, in order.
    [Fact]
    public void ThePublisherSeesEveryWaitBeginAndEnd()
    {
        var channel = new FakeChannel();
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: TimeSpan.Zero) { Publisher = channel };
        Assert.Equal(0, channel.Read().Active);
        using (stall.Begin())
        {
            Assert.Equal(1, channel.Read().Active);
            Assert.NotEqual(0, channel.Read().JoinedStart);
        }

        Assert.Equal(0, channel.Read().Active);
        Assert.NotEqual(0, channel.Read().LastEnd);
    }

    private sealed class FakeChannel : IHostCompileStallChannel
    {
        private HostCompileStallState _state;
        private readonly object _gate = new();

        public void Publish(in HostCompileStallState state)
        {
            lock (_gate) _state = state;
        }

        public HostCompileStallState Read()
        {
            lock (_gate) return _state;
        }
    }

    // A thread in a one-second sleep, started once it is about to sleep, and when its sleep returned.
    private static (Thread Sleeper, Func<long> Returned) StartSleeper(HostCompileStall stall)
    {
        var started = new ManualResetEventSlim();
        long returned = 0;
        var sleeper = new Thread(() =>
        {
            started.Set();
            stall.HoldLongSleep(TimeSpan.FromSeconds(1));
            Volatile.Write(ref returned, Stopwatch.GetTimestamp());
        }) { IsBackground = true };
        sleeper.Start();
        Assert.True(started.Wait(TimeSpan.FromSeconds(5)));
        return (sleeper, () => Volatile.Read(ref returned));
    }

    // A pipeline loaded from the host's cache keeps its frame for milliseconds: neither the wait nor the grace after it
    // holds a sleep.
    [Fact]
    public void AWaitShorterThanTheMinimumHoldsNothing()
    {
        // A minimum the wait cannot reach by being scheduled late, and a grace longer than "at once", so a sleep held by
        // either is told from one that returned.
        var reports = new List<bool>();
        var stall = new HostCompileStall(LongSleep, Patience, enabled: true, held => reports.Add(held), Patience);
        using (stall.Begin())
        {
            Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < Prompt);
        }

        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < Prompt);
        Assert.Empty(reports);
    }

    [Fact]
    public void AWaitHoldsSleepsOnceItHasLastedTheMinimum()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait);
        var compile = stall.Begin();
        Thread.Sleep(MinimumWait + Quick);
        var (sleeper, returned) = StartSleeper(stall);

        Thread.Sleep(Quick);
        Assert.True(sleeper.IsAlive);
        var ended = Stopwatch.GetTimestamp();
        compile.Dispose();

        Assert.True(sleeper.Join(TimeSpan.FromSeconds(5)));
        var held = Stopwatch.GetElapsedTime(ended, returned());
        Assert.True(held >= Grace - TimeSpan.FromMilliseconds(10), $"returned {held.TotalMilliseconds} ms after the stall");
    }

    // A frame that prepares many programs waits a few milliseconds for each, one after another: together they hold sleeps
    // once they have lasted the minimum.
    [Fact]
    public void WaitsThatFollowOneAnotherHoldSleepsTogether()
    {
        // The join gap is one no late thread crosses, and the waits before the last are too short to count or to leave a
        // grace behind: only their start, a minimum ago, can make the sleep wait. (A 50 ms gap and a 10 ms look at the
        // sleeper were margins a loaded run crossed.)
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait, joinGap: Patience);
        stall.Begin().Dispose();
        Thread.Sleep(MinimumWait / 2);
        stall.Begin().Dispose();
        Thread.Sleep(MinimumWait / 2 + Quick / 2);

        // Alone this wait has not lasted the minimum yet.
        var compile = stall.Begin();
        var (sleeper, _) = StartSleeper(stall);

        Assert.True(SpinWait.SpinUntil(() => stall.IsHolding, Patience));
        compile.Dispose();
        Assert.True(sleeper.Join(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public void WaitsFartherApartThanTheJoinGapHoldNothing()
    {
        // Two waits with no sleep inside them, a whole minimum apart: joined they would have lasted the minimum and the
        // sleep would be held for DefaultMaxHold, apart neither has lasted any time. Every sleep here may overshoot
        // without changing the outcome. (Sleeps inside the waits, 75 ms and then 25 ms against a 100 ms minimum,
        // overshot on a loaded run and on the CI runner, and the second wait then counted on its own.)
        var minimumWait = TimeSpan.FromSeconds(1);
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: minimumWait, joinGap: JoinGap);
        stall.Begin().Dispose();

        Thread.Sleep(minimumWait + JoinGap);
        using (stall.Begin())
        {
            Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < minimumWait);
        }
    }

    // WaitsFartherApartThanTheJoinGapHoldNothing hung a loaded full run for 12 minutes: when its 75 ms sleep inside the
    // second wait overshot the 100 ms minimum, the wait counted while the test thread itself held it open, and with no
    // maxHold the sleep waited for an end that only it could bring. A hold is bounded however it is built: a stall made
    // without maxHold uses DefaultMaxHold.
    [Fact]
    public void AHoldInsideACountedWaitThatNeverEndsIsStillBounded()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait);
        using (stall.Begin())
        {
            Thread.Sleep(MinimumWait + Quick);
            var held = Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1)));
            // Bounded is the point: a loaded run may wake seconds late, and the fault this is for never woke.
            Assert.InRange(held, HostCompileStall.DefaultMaxHold - Quick, HostCompileStall.DefaultMaxHold + TimeSpan.FromMinutes(1));
        }
    }

    // The GPU process died (or hung) with a wait open: the remote state says a compile runs forever. Each held sleep still
    // returns after maxHold.
    [Fact]
    public void ARemoteWaitThatNeverEndsIsBoundedByTheLongestHold()
    {
        var maxHold = TimeSpan.FromMilliseconds(150);
        var remote = new FakeChannel();
        remote.Publish(new HostCompileStallState(1, Stopwatch.GetTimestamp() - Stopwatch.Frequency, 0));
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait, maxHold: maxHold) { Remote = remote };
        // Bounded is the point: a loaded run may wake late, so the upper bound is generous.
        Assert.InRange(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))), maxHold - TimeSpan.FromMilliseconds(5), maxHold + TimeSpan.FromSeconds(1));
    }

    // A stall of minutes still lets each held sleep return after maxHold, so the guest's own long sleepers move on.
    [Fact]
    public void AHeldSleepReturnsAfterTheLongestHoldEvenDuringAStall()
    {
        var maxHold = TimeSpan.FromMilliseconds(150);
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true, maxHold: maxHold);
        using var compile = stall.Begin();
        // Measured by the sleeping thread itself: held for the longest hold, and no longer than a late wake explains.
        // (A look at the sleeper 50 ms in found it gone when the looking thread woke 150 ms late.)
        Assert.InRange(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))), maxHold - TimeSpan.FromMilliseconds(5), maxHold + Prompt);
    }

    [Fact]
    public void ALongSleepThatEndsAfterTheGraceReturnsAtOnce()
    {
        var stall = new HostCompileStall(LongSleep, Grace, enabled: true);
        stall.Begin().Dispose();
        Thread.Sleep(Grace + Quick);
        Assert.True(Elapsed(() => stall.HoldLongSleep(TimeSpan.FromSeconds(1))) < Prompt);
    }

    private static TimeSpan Elapsed(Action action)
    {
        var start = Stopwatch.GetTimestamp();
        action();
        return Stopwatch.GetElapsedTime(start);
    }
}
