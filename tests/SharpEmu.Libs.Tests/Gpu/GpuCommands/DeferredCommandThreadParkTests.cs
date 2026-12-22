// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Tests.Shared;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

public sealed class DeferredCommandThreadParkTests
{
    // A producer posts one item at a time and waits until the consumer has run it; the consumer parks between items
    // with a 250 ms timeout. A lost wake-up leaves an item queued while the consumer, its only runner, sleeps out its
    // timeout. It shows as two things in one round: a timeout that found work, and an item that ran long after Post had
    // returned. Either alone also comes from a descheduled thread under a loaded test run: a producer stopped inside Post,
    // between counting its item and the wake, gives the first (seen once in a full run beside three builds), a consumer
    // that is not scheduled the second. Without the fence in ParkConsumer this lost wake-ups on an arm64 host. The rounds
    // stop at a count or a time budget, whichever comes first, to keep the test short, but not before MinRounds: on a CI
    // machine whose cores all run other tests a round takes about 8 ms, and the budget alone ended after 664 and 749 rounds.
    [Fact]
    public void TheConsumerParkNeverSleepsThroughAQueuedItem()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        using var wake = new AutoResetEvent(false);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => wake.Set(), false);
        const int MinRounds = 1_000;
        const int MaxRounds = 200_000;
        const int ParkMilliseconds = 250;
        var budget = 6 * Stopwatch.Frequency;
        var limit = 60 * Stopwatch.Frequency;
        var ran = 0;
        var ranAt = 0L;
        var stop = 0;
        var consumer = new Thread(() =>
        {
            while (Volatile.Read(ref stop) == 0)
            {
                GcSafePoint.Poll();
                if (producer.RunBatch(long.MaxValue, 64, () => { }) == 0)
                {
                    _ = producer.ParkConsumer(wake, ParkMilliseconds);
                }
            }
        }) { IsBackground = true };
        consumer.Start();
        var worst = 0L;
        var (parks, timeoutsWithWork, lost, slowestPost) = (0L, 0L, 0L, 0L);
        var rounds = 0;
        var begun = Stopwatch.GetTimestamp();
        try
        {
            for (; rounds < MaxRounds && Stopwatch.GetTimestamp() - begun < (rounds < MinRounds ? limit : budget); rounds++)
            {
                var started = Stopwatch.GetTimestamp();
                producer.Post(() =>
                {
                    Volatile.Write(ref ranAt, Stopwatch.GetTimestamp());
                    Interlocked.Increment(ref ran);
                });
                var posted = Stopwatch.GetTimestamp();
                var spinner = new SpinWait();
                while (Volatile.Read(ref ran) <= rounds)
                {
                    GcSafePoint.Poll();
                    spinner.SpinOnce(sleep1Threshold: -1);
                }

                worst = Math.Max(worst, Stopwatch.GetTimestamp() - started);
                slowestPost = Math.Max(slowestPost, posted - started);
                var counters = producer.TakeParkCounters();
                parks += counters.Parks;
                timeoutsWithWork += counters.TimeoutsWithWork;
                if (counters.TimeoutsWithWork != 0 && Volatile.Read(ref ranAt) - posted > ParkMilliseconds / 2 * Stopwatch.Frequency / 1000)
                {
                    lost++;
                }
            }
        }
        finally
        {
            Volatile.Write(ref stop, 1);
            wake.Set();
            Assert.True(consumer.Join(5000));
        }

        var worstMs = worst * 1000.0 / Stopwatch.Frequency;
        var postMs = slowestPost * 1000.0 / Stopwatch.Frequency;
        Assert.True(lost == 0,
            $"{lost} wake-ups lost over {rounds} rounds ({parks} parks, {timeoutsWithWork} timed out with an item queued, worst round trip {worstMs:F1} ms, slowest post {postMs:F1} ms, {System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture})");
        Assert.True(parks > 0);
        Assert.True(rounds >= MinRounds, $"only {rounds} rounds ran");
    }

    [Fact]
    public void AParkWithWorkQueuedReturnsAtOnceAndAnIdleOneTimesOut()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        using var wake = new AutoResetEvent(false);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);

        Assert.False(producer.ParkConsumer(wake, 1));
        producer.Post(() => { });
        Assert.True(producer.ParkConsumer(wake, 5000));
        Assert.Equal(1, producer.RunBatch(long.MaxValue, 64, () => { }));
        wake.Set();
        Assert.True(producer.ParkConsumer(wake, 5000));

        var (parks, timeoutsWithWork) = producer.TakeParkCounters();
        Assert.Equal(3L, parks);
        Assert.Equal(0L, timeoutsWithWork);
        Assert.Equal((0L, 0L), producer.TakeParkCounters());
    }
}
