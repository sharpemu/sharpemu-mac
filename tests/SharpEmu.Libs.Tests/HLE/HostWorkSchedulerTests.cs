// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

[Collection(HostProcessSchedulingTests.Role)]
public sealed class HostWorkSchedulerTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(30);

    [Fact]
    public void AJobRunsAboveTheThreadPoolsPriority()
    {
        if (!OperatingSystem.IsMacOS() || !HostHelperThread.QosEnabled)
        {
            return;
        }

        var (job, pool) = HostProcessSchedulingTests.WithRole(static () => (
                PriorityOf(HostWorkScheduler.Shared.Run(HostProcessScheduling.CurrentBasePriority)),
                PriorityOf(Task.Run(HostProcessScheduling.CurrentBasePriority))),
            static measured => measured.Item1 > measured.Item2);
        Assert.True(job > pool, $"job {job}, pool {pool}");
    }

    [Fact]
    public void AJobGetsAThreadWhileOthersBlock()
    {
        var scheduler = new HostWorkScheduler("work-test blocked", 4);
        using var release = new ManualResetEventSlim();
        var blocked = Enumerable.Range(0, 3).Select(_ => scheduler.Run(release.Wait)).ToArray();
        var started = false;
        try
        {
            // WaitAny never runs the job on this thread, as the shader cache's wait does not.
            started = Task.WaitAny([scheduler.Run(() => { })], Limit) == 0;
        }
        finally
        {
            release.Set();
        }

        Assert.True(started);
        Assert.True(Task.WaitAll(blocked, Limit));
    }

    [Fact]
    public void ABurstRunsEveryJobOnceWithinTheLimit()
    {
        const int maximum = 3;
        var scheduler = new HostWorkScheduler("work-test burst", maximum);
        var running = 0;
        var most = 0;
        var ran = new int[500];
        var jobs = Enumerable.Range(0, ran.Length).Select(index => scheduler.Run(() =>
        {
            var now = Interlocked.Increment(ref running);
            InterlockedMax(ref most, now);
            Interlocked.Increment(ref ran[index]);
            Thread.SpinWait(200);
            Interlocked.Decrement(ref running);
        })).ToArray();

        // Not WaitAll, which would run queued jobs on this thread as well.
        Assert.True(SpinWait.SpinUntil(() => Array.TrueForAll(jobs, job => job.IsCompleted), Limit));
        Assert.All(ran, count => Assert.Equal(1, count));
        Assert.InRange(most, 1, maximum);
        Assert.InRange(scheduler.ThreadCount, 1, maximum);
    }

    [Fact]
    public void LoopsInsideJobsFinishWithEveryThreadTaken()
    {
        const int maximum = 2;
        var scheduler = new HostWorkScheduler("work-test nested", maximum);
        using var together = new Barrier(maximum);
        var sum = 0;
        var jobs = Enumerable.Range(0, maximum).Select(_ => scheduler.Run(() =>
        {
            together.SignalAndWait(Limit);
            Parallel.For(0, 1_000, new ParallelOptions { MaxDegreeOfParallelism = 8, TaskScheduler = scheduler },
                _ => Interlocked.Increment(ref sum));
        })).ToArray();

        Assert.True(SpinWait.SpinUntil(() => Array.TrueForAll(jobs, job => job.IsCompleted), Limit));
        Assert.Equal(maximum * 1_000, sum);
    }

    [Fact]
    public void AThreadWithoutWorkEndsAndALaterJobStartsAnother()
    {
        const string name = "work-test idle";
        var scheduler = new HostWorkScheduler(name, 4, idleLimit: TimeSpan.FromMilliseconds(20));
        for (var round = 0; round < 3; round++)
        {
            Assert.Equal(0, Task.WaitAny([scheduler.Run(() => { })], Limit));
            Assert.True(SpinWait.SpinUntil(() => scheduler.ThreadCount == 0 && HostThreadLifetime.Live(name) == 0, Limit));
        }
    }

    [Fact]
    public async Task AJobsExceptionComesOutOfItsTaskAndTheThreadGoesOn()
    {
        var scheduler = new HostWorkScheduler("work-test failing", 1);
        var failure = await Assert.ThrowsAsync<InvalidOperationException>(() => scheduler.Run(() => throw new InvalidOperationException("job")));
        Assert.Equal("job", failure.Message);
        Assert.Equal(7, await scheduler.Run(() => 7));
    }

    // WaitAny leaves the job to the thread it was queued for.
    private static int PriorityOf(Task<int> measurement)
    {
        Assert.Equal(0, Task.WaitAny([measurement], Limit));
        return measurement.Result;
    }

    private static void InterlockedMax(ref int target, int value)
    {
        for (var seen = Volatile.Read(ref target); value > seen;)
        {
            var previous = Interlocked.CompareExchange(ref target, value, seen);
            if (previous == seen)
            {
                return;
            }

            seen = previous;
        }
    }
}
