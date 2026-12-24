// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Gpu.Vulkan.Scheduling;
using SharpEmu.HLE;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.GpuCommands;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.Libs.Tests.VideoOut;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// SHARPEMU_MIN_GUEST_FPS: the guest clock holds once a frame overruns its budget while the command stream produces it, and
// the hold ends at the frame's flip or as soon as the stream stops producing.
[Collection("GuestClockHold")]
public sealed class GuestFramePacerTests
{
    private static void WaitFor(Func<bool> condition)
    {
        var deadline = Environment.TickCount64 + 20_000;
        while (!condition() && Environment.TickCount64 < deadline) Thread.Sleep(2);
    }

    [Fact]
    public void RejectedDisplaySlotDoesNotStartAnotherPacingBudget()
    {
        using var fatal = new SharpEmu.Libs.Tests.Gpu.Scheduling.FatalScope();
        using var harness = new DeferredSignalHarness();
        using var pacer = new GuestFramePacer(() => true, minGuestFps: 4);
        harness.Set("_framePacer", pacer);
        WaitFor(() => pacer.Holding);
        Assert.True(pacer.Holding);
        Assert.Throws<SharpEmu.Libs.Tests.Gpu.Scheduling.SchedulerFatalException>(
            () => ((ICommandStreamHost)harness.Presenter).PrepareCpuFlip(0, int.MaxValue, 0));
        Assert.True(pacer.Holding);
    }

    [Fact]
    public void AFrameThatOverrunsItsBudgetHoldsTheClockUntilItsFlip()
    {
        var producing = true;
        using var pacer = new GuestFramePacer(() => Volatile.Read(ref producing), minGuestFps: 50);
        // A 20 ms budget: still producing after it, the clock holds.
        WaitFor(() => pacer.Holding);
        Assert.True(pacer.Holding);
        Assert.True(GuestClockHold.Paused);
        var held = GuestClockHold.GuestStopwatchTicks();
        Thread.Sleep(30);
        Assert.Equal(held, GuestClockHold.GuestStopwatchTicks());

        pacer.OnGuestFlip();
        Assert.False(pacer.Holding);
        Assert.False(GuestClockHold.Paused);
        Volatile.Write(ref producing, false);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(-2)]
    public void NoBufferFlipReleasesAnOverBudgetFrame(int index)
    {
        using var harness = new DeferredSignalHarness();
        using var pacer = new GuestFramePacer(() => true, minGuestFps: 4);
        harness.Set("_framePacer", pacer);
        WaitFor(() => pacer.Holding);
        Assert.True(pacer.Holding);
        ((ICommandStreamHost)harness.Presenter).PrepareCpuFlip(0, index, 0);
        pacer.Poll();
        Assert.False(pacer.Holding);
    }

    // SHARPEMU_PAUSE_ON_COMPILE=0 turns off the compile holds alone: an overrunning frame still holds the clock.
    [Fact]
    public void ThePacerHoldsTheClockWithCompileHoldsOff()
    {
        var compileHolds = GuestClockHold.CompileHolds;
        GuestClockHold.CompileHolds = false;
        try
        {
            using (GuestClockHold.Scope.Begin())
            {
                Assert.False(GuestClockHold.Paused);
            }

            var producing = true;
            using var pacer = new GuestFramePacer(() => Volatile.Read(ref producing), minGuestFps: 50);
            WaitFor(() => pacer.Holding);
            Assert.True(GuestClockHold.Paused);
            var held = GuestClockHold.GuestStopwatchTicks();
            Thread.Sleep(30);
            Assert.Equal(held, GuestClockHold.GuestStopwatchTicks());

            pacer.OnGuestFlip();
            Assert.False(GuestClockHold.Paused);
            Volatile.Write(ref producing, false);
        }
        finally
        {
            GuestClockHold.CompileHolds = compileHolds;
        }
    }

    [Fact]
    public void TheHoldEndsWhenTheStreamStopsProducing()
    {
        var producing = true;
        using var pacer = new GuestFramePacer(() => Volatile.Read(ref producing), minGuestFps: 50);
        WaitFor(() => pacer.Holding);
        Assert.True(pacer.Holding);

        // Waiting for the guest's next submission (or blocked on a label): the guest must be free to run on its clock.
        Volatile.Write(ref producing, false);
        WaitFor(() => !pacer.Holding);
        Assert.False(pacer.Holding);
        Assert.False(GuestClockHold.Paused);
    }

    // A stream blocked on a label while the GPU still runs its work: the frame waits on the emulated GPU, so the clock holds
    // until that work completes, and the report counts the time.
    [Fact]
    public void AStreamBlockedOnTheGpuHoldsTheClockUntilTheGpuFinishes()
    {
        var gpuBusy = true;
        _ = GuestFramePacer.TakeReport();
        using var pacer = new GuestFramePacer(() => false, minGuestFps: 50, gpuProducing: () => Volatile.Read(ref gpuBusy));
        WaitFor(() => pacer.Holding);
        Assert.True(pacer.Holding);
        Assert.True(GuestClockHold.Paused);
        Thread.Sleep(40);
        Assert.True(pacer.Holding);

        Volatile.Write(ref gpuBusy, false);
        WaitFor(() => !pacer.Holding);
        Assert.False(pacer.Holding);
        Assert.False(GuestClockHold.Paused);
        var report = GuestFramePacer.TakeReport();
        var gpuHeld = System.Text.RegularExpressions.Regex.Match(report, @"gpu_held_ms:(\d+)");
        Assert.True(gpuHeld.Success, report);
        Assert.True(int.Parse(gpuHeld.Groups[1].Value) >= 30, report);
    }

    // ASTRO BOT's first frame held the clock for twenty seconds and every report after the one the hold began in said
    // holds:0,held_ms:0: the held time was only counted when the hold ended.
    [Fact]
    public void AHoldThatHasNotEndedIsInEveryReport()
    {
        using var pacer = new GuestFramePacer(() => true, minGuestFps: 50);
        WaitFor(() => pacer.Holding);
        Assert.True(pacer.Holding);
        _ = GuestFramePacer.TakeReport();
        for (var report = 0; report < 2; report++)
        {
            Thread.Sleep(60);
            pacer.Poll();
            var text = GuestFramePacer.TakeReport();
            var held = System.Text.RegularExpressions.Regex.Match(text, @",held_ms:(\d+)");
            Assert.True(held.Success, text);
            Assert.True(int.Parse(held.Groups[1].Value) >= 50, text);
        }

        Assert.True(pacer.Holding);
    }

    private sealed record Draw(Action Run) : AgcExports.DeferredWork;

    // A worker that waits for a pipeline inside a draw lets the stream queue the whole frame (BeginDeepQueue). The stream is
    // through with it and idle, and the frame has not been drawn: the clock went on for as long as the wait and the rest of
    // the frame took, where a stream stopped at its usual queue depth had held it.
    [Fact]
    public void AFrameTheWorkerHasNotRunHoldsTheClockAlthoughTheStreamIsIdle()
    {
        const int draws = 200; // more than the usual depth: only the deep queue takes them all
        var host = new RecordingCommandStreamHost();
        using var pipeline = new ManualResetEventSlim();
        using var waiting = new ManualResetEventSlim();
        using var lastDraw = new ManualResetEventSlim();
        DeferredCommandThread stream = null!;
        stream = new DeferredCommandThread(new CommandStreamQueue(host), host.Memory, work => ((Draw)work).Run(), null, () => { });
        var ran = 0;
        stream.EnqueueDeferred(new Draw(() =>
        {
            stream.BeginDeepQueue();
            waiting.Set();
            pipeline.Wait();
            stream.EndDeepQueue();
        }), isDraw: true);
        var worker = new Thread(() =>
        {
            while (Volatile.Read(ref ran) <= draws)
            {
                if (stream.RunBatch(long.MaxValue, 64, () => { }) is var batch and not 0)
                {
                    Volatile.Write(ref ran, ran + batch);
                }
                else
                {
                    Thread.Sleep(1);
                }
            }
        }) { IsBackground = true };
        worker.Start();
        using var pacer = GuestFramePacer.ForStream(stream, minGuestFps: 50, () => false);
        try
        {
            Assert.True(waiting.Wait(TimeSpan.FromSeconds(20)));
            for (var draw = 1; draw < draws; draw++)
            {
                stream.EnqueueDeferred(new Draw(() => { }), isDraw: true);
            }

            stream.EnqueueDeferred(new Draw(() => lastDraw.Wait()), isDraw: true);
            Assert.Equal(DeferredCommandThread.ProducerIdleState, stream.ProducerState);
            Assert.False(stream.Producing);

            // The worker waits for the pipeline.
            WaitFor(() => pacer.Holding);
            Assert.True(pacer.Holding);
            Assert.True(GuestClockHold.Paused);

            // The wait is over, and the rest of the frame still runs.
            pipeline.Set();
            WaitFor(() => Volatile.Read(ref ran) >= draws);
            Thread.Sleep(30);
            Assert.True(pacer.Holding);

            // Everything has run: the guest is free to run on its clock, whatever it waits for before it submits more.
            lastDraw.Set();
            WaitFor(() => !pacer.Holding);
            Assert.False(pacer.Holding);
            Assert.False(GuestClockHold.Paused);
        }
        finally
        {
            pipeline.Set();
            lastDraw.Set();
            Assert.True(worker.Join(TimeSpan.FromSeconds(20)));
        }
    }

    // A stream blocked on a label the guest writes after a wait on its clock posts host calls for as long as it is blocked:
    // they are no frame, and the clock must run or the label never comes.
    [Fact]
    public void QueuedHostCallsHoldNothing()
    {
        var host = new RecordingCommandStreamHost();
        var stream = new DeferredCommandThread(new CommandStreamQueue(host), host.Memory, _ => { }, null, () => { });
        using var pacer = GuestFramePacer.ForStream(stream, minGuestFps: 50, () => false);
        stream.Post(() => { });
        Assert.True(stream.HasWork);
        Assert.False(stream.GuestWorkQueued);
        Thread.Sleep(60);
        pacer.Poll();
        Assert.False(pacer.Holding);

        // A label write behind it is guest work, until it ran.
        stream.PostLabel(() => { }, 0x1000, 8);
        Assert.True(stream.GuestWorkQueued);
        pacer.Poll();
        Assert.True(pacer.Holding);
        Assert.Equal(2, stream.RunBatch(long.MaxValue, 64, () => { }));
        Assert.False(stream.GuestWorkQueued);
        pacer.Poll();
        Assert.False(pacer.Holding);
    }

    // A worker that failed runs nothing more: what stays queued ends with the run and holds no clock until then.
    [Fact]
    public void AFailedWorkersQueueHoldsNothing()
    {
        var host = new RecordingCommandStreamHost();
        var stream = new DeferredCommandThread(new CommandStreamQueue(host), host.Memory, _ => { }, null, () => { });
        stream.PostRange(() => throw new InvalidOperationException("the fill failed"), 0x1000, 8);
        stream.PostRange(() => { }, 0x2000, 8);
        Assert.True(stream.GuestWorkQueued);
        Assert.Throws<InvalidOperationException>(() => stream.RunBatch(long.MaxValue, 64, () => { }));
        Assert.True(stream.HasWork);
        Assert.False(stream.GuestWorkQueued);
    }

    private static readonly Func<TickTimeline, bool> GpuWorkOutstanding = PresenterUnderTest.PresenterType
        .GetMethod("GpuWorkOutstanding", BindingFlags.NonPublic | BindingFlags.Static)!.CreateDelegate<Func<TickTimeline, bool>>();

    [Fact]
    public void ABlockedStreamHoldsOnlyForSubmittedTicks()
    {
        using var harness = new DeferredSignalHarness();
        var scheduler = harness.Scheduler;
        var first = scheduler.FlushDeferred([]);
        using var pacer = new GuestFramePacer(() => false, minGuestFps: 4, () => GpuWorkOutstanding(scheduler.Timeline));

        Thread.Sleep(300);
        pacer.Poll();
        Assert.Empty(harness.Device.Submits);
        Assert.False(pacer.Holding);

        scheduler.SubmitDeferred();
        pacer.Poll();
        Assert.True(pacer.Holding);

        scheduler.FlushDeferred([]);
        harness.Device.Complete(first);
        pacer.Poll();
        Assert.False(pacer.Holding);

        var folded = scheduler.Flush();
        pacer.Poll();
        Assert.True(pacer.Holding);
        harness.Device.Complete(folded);
        pacer.Poll();
        Assert.False(pacer.Holding);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARejectedSubmissionLeavesTheGpuIdle(bool deferred)
    {
        using var fatal = new FatalScope();
        using var harness = new DeferredSignalHarness();
        var scheduler = harness.Scheduler;
        harness.Device.FailSubmit = true;
        try
        {
            if (deferred)
            {
                scheduler.FlushDeferred([]);
                var failure = Assert.Throws<SchedulerFatalException>(scheduler.SubmitDeferred);
                Assert.False(GpuWorkOutstanding(scheduler.Timeline));
                Assert.Equal(failure.Message, Assert.Throws<SchedulerFatalException>(scheduler.Shutdown).Message);
            }
            else
            {
                Assert.Throws<SchedulerFatalException>(() => scheduler.Submit());
            }
            Assert.False(GpuWorkOutstanding(scheduler.Timeline));
        }
        finally
        {
            harness.Device.FailSubmit = false;
        }
    }

    // With the GPU idle, a blocked stream lets the guest run on its clock as before.
    [Fact]
    public void ABlockedStreamWithAnIdleGpuNeverHoldsTheClock()
    {
        using var pacer = new GuestFramePacer(() => false, minGuestFps: 50, gpuProducing: () => false);
        Thread.Sleep(60);
        Assert.False(pacer.Holding);
        Assert.False(GuestClockHold.Paused);
    }

    // Its owner releases what the polls read once Stop answers true, and a poll that calls it is still reading.
    [Fact]
    public void StoppedFromItsOwnPollItHasNotEnded()
    {
        GuestFramePacer? pacer = null;
        bool? ended = null;
        pacer = new GuestFramePacer(() =>
        {
            if (Volatile.Read(ref pacer) is { } self && ended is null)
            {
                ended = self.Stop();
            }

            return false;
        }, minGuestFps: 50);
        WaitFor(() => ended is not null);
        Assert.False(ended);
        Assert.True(pacer.Stop());
    }

    [Fact]
    public void AnIdleStreamNeverHoldsTheClock()
    {
        using var pacer = new GuestFramePacer(() => false, minGuestFps: 50);
        Thread.Sleep(60);
        Assert.False(pacer.Holding);
        Assert.False(GuestClockHold.Paused);
    }
}
