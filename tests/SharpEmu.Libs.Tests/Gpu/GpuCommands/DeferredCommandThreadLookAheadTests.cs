// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

// DeferredCommandThread.VisitQueuedWork: the consumer, inside an item, looks over the draws and dispatches behind it. The items run
// afterwards exactly as they would have.
[Collection(CommandStreamQueueStateCollection.Name)]
public sealed class DeferredCommandThreadLookAheadTests
{
    private sealed record Draw(int Index) : AgcExports.DeferredWork;

    private static readonly Action Nothing = static () => { };
    private static readonly Func<bool> Never = static () => false;

    private static DeferredCommandThread NewThread(Action<AgcExports.DeferredWork> draw)
    {
        var host = new RecordingCommandStreamHost();
        return new(new CommandStreamQueue(host), host.Memory, draw, null, Nothing, recycleAsyncItems: true);
    }

    // Everything queued, and what running it queues. An item the queue lost leaves HasWork true for ever: it fails here.
    private static void RunDry(DeferredCommandThread thread)
    {
        while (thread.HasWork)
        {
            Assert.True(thread.RunBatch(long.MaxValue, int.MaxValue, Nothing) > 0, "The queue counts work it does not have.");
        }
    }

    [Fact]
    public void ALookSeesEveryQueuedDrawAndDispatchWithItsDistanceAndLeavesTheOrderAlone()
    {
        var ran = new List<int>();
        var seen = new List<(int Index, int Distance)>();
        DeferredCommandThread thread = null!;
        thread = NewThread(work =>
        {
            var index = ((Draw)work).Index;
            ran.Add(index);
            if (index == 0)
            {
                // What the producer queued while the batch runs is seen too.
                thread.EnqueueDeferred(new Draw(4), isDraw: true);
                thread.Post(() => ran.Add(5));
                thread.VisitQueuedWork((queued, distance) => { seen.Add((((Draw)queued).Index, distance)); return true; }, Never);
                thread.EnqueueDeferred(new Draw(6), isDraw: true);
            }
        });
        thread.EnqueueDeferred(new Draw(0), isDraw: true);
        thread.EnqueueDeferred(new Draw(1), isDraw: true);
        thread.Post(() => ran.Add(2));
        thread.EnqueueDeferredDispatch(new Draw(3), hasJob: false);

        RunDry(thread);

        Assert.Equal([(1, 1), (3, 3), (4, 4)], seen);
        Assert.Equal(Enumerable.Range(0, 7), ran);
    }

    [Fact]
    public void ADrawIsAskedForUntilItsVisitorIsDoneWithItAndAReusedItemIsAskedForAgain()
    {
        var asked = new List<int>();
        DeferredCommandThread thread = null!;
        thread = NewThread(work =>
        {
            if (((Draw)work).Index % 10 != 0)
            {
                return;
            }

            for (var look = 0; look < 3; look++)
            {
                // The first draw behind is done at once, the second only at the second look.
                thread.VisitQueuedWork((queued, _) =>
                {
                    var index = ((Draw)queued).Index;
                    asked.Add(index);
                    return index % 10 == 1 || look == 1;
                }, Never);
            }
        });

        for (var round = 0; round < 3; round++)
        {
            asked.Clear();
            for (var index = 0; index < 3; index++)
            {
                thread.EnqueueDeferred(new Draw((round * 10) + index), isDraw: true);
            }

            Assert.Equal(3, thread.RunBatch(long.MaxValue, 64, Nothing));
            // The items of the later rounds are the recycled ones of the first.
            Assert.Equal([(round * 10) + 1, (round * 10) + 2, (round * 10) + 2], asked);
        }
    }

    [Fact]
    public void ALookEndsWhenToldToAndTheNextOneGoesOnWhereItStopped()
    {
        var seen = new List<int>();
        DeferredCommandThread thread = null!;
        thread = NewThread(work =>
        {
            if (((Draw)work).Index == 0)
            {
                var budget = 2;
                thread.VisitQueuedWork(Visit, () => budget-- == 0);
                Assert.Equal([1, 2], seen);
                thread.VisitQueuedWork(Visit, Never);
            }

            bool Visit(AgcExports.DeferredWork queued, int distance)
            {
                seen.Add(((Draw)queued).Index);
                return true;
            }
        });
        for (var index = 0; index < 5; index++)
        {
            thread.EnqueueDeferred(new Draw(index), isDraw: true);
        }

        Assert.Equal(5, thread.RunBatch(long.MaxValue, 64, Nothing));
        Assert.Equal([1, 2, 3, 4], seen);
    }

    // A long wait far into a long batch: the slots of the items already run are dropped, the rest keeps its order.
    [Fact]
    public void ALookDeepInALongQueueDropsTheRunSlotsAndLosesNothing()
    {
        const int count = 5000;
        var ran = new List<int>();
        var seen = 0;
        DeferredCommandThread thread = null!;
        thread = NewThread(work =>
        {
            var index = ((Draw)work).Index;
            ran.Add(index);
            // One at a time from inside the items: the queue's bound never holds this single-threaded producer.
            if (index + 1 < count)
            {
                thread.EnqueueDeferred(new Draw(index + 1), isDraw: true);
            }

            thread.VisitQueuedWork((queued, distance) =>
            {
                Assert.Equal(1, distance);
                Assert.Equal(index + 1, ((Draw)queued).Index);
                seen++;
                return true;
            }, Never);
        });
        thread.EnqueueDeferred(new Draw(0), isDraw: true);

        RunDry(thread);

        Assert.Equal(Enumerable.Range(0, count), ran);
        Assert.Equal(count - 1, seen);
    }

    // The producer runs on past its usual bound while the consumer waits, and not one item further once the wait is over.
    [Fact]
    public void TheQueueIsDeeperOnlyWhileTheConsumerWaits()
    {
        const int usual = 64;
        const int total = DeferredCommandThread.DeepOutstanding + 500;
        var queued = 0;
        int before = 0, during = 0;
        using var began = new ManualResetEventSlim();
        DeferredCommandThread thread = null!;
        thread = NewThread(work =>
        {
            if (((Draw)work).Index != 0)
            {
                return;
            }

            before = Settled(() => Volatile.Read(ref queued), usual);
            thread.BeginDeepQueue();
            during = Settled(() => Volatile.Read(ref queued), DeferredCommandThread.DeepOutstanding);
            thread.EndDeepQueue();
        });
        var producer = new Thread(() =>
        {
            for (var index = 0; index < total; index++)
            {
                thread.EnqueueDeferred(new Draw(index), isDraw: true);
                Volatile.Write(ref queued, index + 1);
                began.Set();
            }
        }) { IsBackground = true };
        producer.Start();
        Assert.True(began.Wait(TimeSpan.FromSeconds(30)));

        Assert.Equal(1, thread.RunBatch(long.MaxValue, 1, Nothing));
        Assert.Equal(usual, before);
        Assert.Equal(DeferredCommandThread.DeepOutstanding, during);

        // The queue is run down to half its usual depth before the producer goes on, and is never deeper than that again.
        var ran = 1;
        var clock = System.Diagnostics.Stopwatch.StartNew();
        while (producer.IsAlive || thread.HasWork)
        {
            // An item can run before the producer has counted it.
            Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref queued) >= ran, TimeSpan.FromSeconds(30)));
            var most = Volatile.Read(ref queued);
            Assert.True(most == during || (ran > during - (usual / 2) && most - ran <= usual), $"queued={most} ran={ran}");
            ran += thread.RunBatch(long.MaxValue, 1, Nothing);
            Assert.True(clock.Elapsed < TimeSpan.FromSeconds(60), $"queued={most} ran={ran}");
        }

        Assert.Equal(total, Volatile.Read(ref queued));

        // The count once it reached the expected value and stays there, or what it is after a while.
        static int Settled(Func<int> count, int expected)
        {
            SpinWait.SpinUntil(() => count() >= expected, TimeSpan.FromSeconds(10));
            Thread.Sleep(50);
            return count();
        }
    }

    [Fact]
    public void OnlyTheConsumerInsideAnItemMayLook()
    {
        DeferredCommandThread thread = null!;
        bool inside = false, elsewhere = true;
        thread = NewThread(_ =>
        {
            inside = thread.CanVisitQueuedWork;
            // A thread of its own: a waited-for task may run on this one.
            var other = new Thread(() => elsewhere = thread.CanVisitQueuedWork);
            other.Start();
            other.Join();
        });
        Assert.False(thread.CanVisitQueuedWork);
        Assert.Throws<InvalidOperationException>(() => thread.VisitQueuedWork((_, _) => true, Never));
        thread.EnqueueDeferred(new Draw(0), isDraw: true);
        Assert.Equal(1, thread.RunBatch(long.MaxValue, 64, Nothing));

        Assert.True(inside);
        Assert.False(elsewhere);
        Assert.False(thread.CanVisitQueuedWork);
    }
}
