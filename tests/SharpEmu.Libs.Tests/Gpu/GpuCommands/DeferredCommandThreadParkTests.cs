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
    // timeout: it always shows as a timeout that found work (a wall-clock bound would also trip on a descheduled thread
    // under a loaded test run, so the round trip is only reported). Without the fence in ParkConsumer this lost wake-ups on
    // an arm64 host; the rounds stop at a count or a time budget, whichever comes first, to keep the test short.
    [Fact]
    public void TheConsumerParkNeverSleepsThroughAQueuedItem()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        using var wake = new AutoResetEvent(false);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => wake.Set(), false);
        const int MaxRounds = 200_000;
        var budget = 6 * Stopwatch.Frequency;
        var ran = 0;
        var stop = 0;
        var consumer = new Thread(() =>
        {
            while (Volatile.Read(ref stop) == 0)
            {
                GcSafePoint.Poll();
                if (producer.RunBatch(long.MaxValue, 64, () => { }) == 0)
                {
                    _ = producer.ParkConsumer(wake, 250);
                }
            }
        }) { IsBackground = true };
        consumer.Start();
        var worst = 0L;
        var rounds = 0;
        var begun = Stopwatch.GetTimestamp();
        try
        {
            for (; rounds < MaxRounds && Stopwatch.GetTimestamp() - begun < budget; rounds++)
            {
                var started = Stopwatch.GetTimestamp();
                producer.Post(() => Interlocked.Increment(ref ran));
                var spinner = new SpinWait();
                while (Volatile.Read(ref ran) <= rounds)
                {
                    GcSafePoint.Poll();
                    spinner.SpinOnce(sleep1Threshold: -1);
                }

                worst = Math.Max(worst, Stopwatch.GetTimestamp() - started);
            }
        }
        finally
        {
            Volatile.Write(ref stop, 1);
            wake.Set();
            Assert.True(consumer.Join(5000));
        }

        var (parks, timeoutsWithWork) = producer.TakeParkCounters();
        var worstMs = worst * 1000.0 / Stopwatch.Frequency;
        Assert.True(timeoutsWithWork == 0,
            $"{timeoutsWithWork} parks timed out with an item queued over {rounds} rounds ({parks} parks, worst round trip {worstMs:F1} ms, {System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture})");
        Assert.True(parks > 0);
        Assert.True(rounds > 1000, $"only {rounds} rounds ran");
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
