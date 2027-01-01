// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

public sealed class DeferredCommandThreadTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ProducerIdentityAndOrderedConsumerWorkSurviveThreadSelection(bool useHostQos)
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, useHostQos);
        using var entered = new ManualResetEventSlim();
        using var completed = new ManualResetEventSlim();
        bool producerIdentity = false, consumerIdentity = true;
        var values = new List<int>();
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            producerIdentity = producer.IsProducerThread;
            producer.Post(() => values.Add(1));
            entered.Set();
            producer.Run(() => { consumerIdentity = producer.IsProducerThread; values.Add(2); });
            completed.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.False(producer.IsProducerThread);
            Assert.True(entered.Wait(TimeSpan.FromSeconds(10)));
            Assert.True(producer.IsAlive);
            Assert.Throws<ThreadStateException>(producer.Start);
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return completed.IsSet;
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
            Assert.True(producerIdentity);
            Assert.False(consumerIdentity);
            Assert.Equal(new[] { 1, 2 }, values);
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }
        Assert.False(producer.IsAlive);
    }

    private sealed record Draw(Action Run, bool Storeless) : AgcExports.DeferredWork
    {
        public override bool StoresNoGuestMemory => Storeless;
    }

    // The producer waits for the last item that may store anywhere and goes on while the draws after it, which store nothing,
    // still wait: none of them has run when it returns, and nothing was queued for the wait.
    [Fact]
    public void WaitingForTheLastStoreRunsTheItemsUpToItAndLeavesTheRestQueued()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        DeferredCommandThread producer = null!;
        var ran = new List<int>();
        using var before = new ManualResetEventSlim();
        using var resumed = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        List<int>? atReturn = null;
        var waited = (First: false, Again: true, Behind: -1L);
        producer = new DeferredCommandThread(queue, host.Memory, work => ((Draw)work).Run(), null, () => { }, false);
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            producer.EnqueueDeferred(new Draw(() => ran.Add(1), Storeless: true), isDraw: true);
            producer.Post(() => ran.Add(2));
            // The draw behind the last store holds the consumer until the producer has gone on.
            producer.EnqueueDeferred(new Draw(() => { release.Wait(TimeSpan.FromSeconds(10)); ran.Add(3); }, Storeless: true), isDraw: true);
            producer.EnqueueDeferred(new Draw(() => ran.Add(4), Storeless: true), isDraw: true);
            before.Set();
            var position = producer.StorePosition;
            waited.First = producer.WaitForPosition(position);
            atReturn = [.. ran];
            waited.Behind = producer.Queued(position).Behind;
            waited.Again = producer.WaitForPosition(position);
            release.Set();
            resumed.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(before.Wait(TimeSpan.FromSeconds(10)));
            // The producer is asleep by now, not spinning: the item that reaches the position has to wake it.
            Thread.Sleep(60);
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return resumed.IsSet;
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
            Assert.Equal([1, 2], atReturn);
            Assert.Equal((true, false, 2L), waited);
            Assert.True(SpinWait.SpinUntil(() => { producer.RunBatch(long.MaxValue, 64, () => { }); return ran.Count == 4; }, TimeSpan.FromSeconds(10)));
            Assert.Equal([1, 2, 3, 4], ran);
        }
        finally
        {
            release.Set();
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }
    }

    // What moves the store position: everything that may write where it does not say. What names its range does not, and is
    // found by the range instead, a label and a store included, until it has run.
    [Fact]
    public void AnItemThatDoesNotSayWhereItStoresMovesTheStorePositionAndANamedOneIsFoundByItsRange()
    {
        const ulong At = RecordingCommandStreamHost.MemoryBase + 0x2_0000;
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        DeferredCommandThread producer = null!;
        var moved = new List<(string Item, DeferredCommandThread.StoreSource Source)>();
        var held = new List<(string Item, bool Over, bool Beside)>();
        using var done = new ManualResetEventSlim();
        // Holds the first item, so that none has run while the ranges of the queued ones are asked for.
        using var asked = new ManualResetEventSlim();
        producer = new DeferredCommandThread(queue, host.Memory, work => ((Draw)work).Run(), null, () => { }, false);
        void Queue(string name, Action enqueue)
        {
            var position = producer.StorePosition;
            enqueue();
            moved.Add((name, producer.StorePosition == position ? DeferredCommandThread.StoreSource.None : producer.LastStoreSource));
        }

        void Named(string name, ulong address, Action<ulong> enqueue)
        {
            Queue(name, () => enqueue(address));
            // A range of several pages, as a long called buffer has.
            held.Add((name, producer.HoldsNamedStore(address - 0x2004, 0x2008), producer.HoldsNamedStore(address + 8, 0x40)));
        }

        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            Queue("storeless draw", () => producer.EnqueueDeferred(new Draw(() => asked.Wait(TimeSpan.FromSeconds(10)), Storeless: true), isDraw: true));
            Queue("draw", () => producer.EnqueueDeferred(new Draw(() => { }, Storeless: false), isDraw: true));
            Queue("dispatch", () => producer.EnqueueDeferredDispatch(new Draw(() => { }, Storeless: false), hasJob: false));
            Queue("call", () => producer.Post(() => { }));
            Queue("ordering", () => producer.PostOrdering(() => { }));
            Queue("range without a size", () => producer.PostRange(() => { }, At, 0));
            Named("copy", At, address => producer.PostRange(() => { }, address, 8, ungated: true));
            Named("fill", At + 0x10000, address => producer.PostFill(() => { }, address, 8, 0));
            Named("label", At + 0x20000, address => producer.PostLabel(() => { }, address, 8));
            Named("write", At + 0x30000, address => producer.PostWrite(() => { }, address, new byte[8]));
            Named("store", At + 0x40000, address => producer.PostOwnedWrite(address, new byte[8]));
            asked.Set();
            producer.RunQueued();
            held.Add(("after", producer.HoldsNamedStore(At - 0x1000, 0x50000), false));
            done.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() => { producer.RunBatch(long.MaxValue, 64, () => { }); return done.IsSet; }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }

        const DeferredCommandThread.StoreSource None = DeferredCommandThread.StoreSource.None;
        Assert.Equal(
            [("storeless draw", None), ("draw", DeferredCommandThread.StoreSource.Draw), ("dispatch", DeferredCommandThread.StoreSource.Dispatch),
                ("call", DeferredCommandThread.StoreSource.Call), ("ordering", None), ("range without a size", DeferredCommandThread.StoreSource.Call),
                ("copy", None), ("fill", None), ("label", None), ("write", None), ("store", None)], moved);
        Assert.Equal([("copy", true, false), ("fill", true, false), ("label", true, false), ("write", true, false), ("store", true, false), ("after", false, false)], held);
    }

    // An item before the position fails: the producer stops waiting and throws, instead of waiting for ever.
    [Fact]
    public void AFailureBeforeThePositionEndsTheWait()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        DeferredCommandThread producer = null!;
        using var done = new ManualResetEventSlim();
        using var queued = new ManualResetEventSlim();
        Exception? thrown = null;
        producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            producer.Post(() => throw new InvalidDataException("the item fails"));
            producer.Post(() => { });
            var position = producer.StorePosition;
            queued.Set();
            try { producer.WaitForPosition(position); }
            catch (Exception exception) { thrown = exception; }
            done.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(queued.Wait(TimeSpan.FromSeconds(10)));
            Assert.Throws<InvalidDataException>(() => producer.RunBatch(long.MaxValue, 64, () => { }));
            Assert.True(done.Wait(TimeSpan.FromSeconds(10)));
            Assert.IsType<InvalidDataException>(thrown?.InnerException);
        }
        finally
        {
            try { producer.Stop(() => { }); } catch (InvalidOperationException) { }
        }
    }

    // A render host stops its command thread when it is disposed, whether or not its worker ever started it: Stop on a
    // producer never started runs the consumer's items once and returns at once, and Stop twice is harmless.
    [Fact]
    public void StopOnAProducerNeverStartedRunsTheItemsOnceAndReturns()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        var runs = 0;
        var started = System.Diagnostics.Stopwatch.StartNew();

        producer.Stop(() => runs++);
        producer.Stop(() => runs++);

        Assert.Equal(2, runs);
        Assert.False(producer.IsAlive);
        Assert.True(started.Elapsed < TimeSpan.FromSeconds(1), $"Stop took {started.Elapsed.TotalMilliseconds:F0} ms.");
    }

    // A render host releases what the producer uses once Stop returns: an item that fails while it stops the producer
    // must not end the wait early. The failure is thrown once the producer has ended.
    [Fact]
    public void StopWaitsForTheProducerEvenWhenAnItemFails()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var entered = new ManualResetEventSlim();
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            entered.Set();
            // The producer waits for the consumer to run this: it cannot end before it has.
            producer.Run(() => { });
        }, () => { }));
        producer.Start();
        Assert.True(entered.Wait(TimeSpan.FromSeconds(10)));
        var calls = 0;

        var thrown = Assert.Throws<InvalidOperationException>(() => producer.Stop(() =>
        {
            if (calls++ == 0) throw new InvalidOperationException("the first batch failed");
            producer.RunBatch(long.MaxValue, 64, () => { });
        }));

        Assert.Equal("the first batch failed", thrown.Message);
        Assert.False(producer.IsAlive);
    }

    // Stop called on the command thread itself (from an item it interprets) neither waits for itself (the whole 5 s
    // bound) nor runs the consumer's items: it answers false at once, since the thread has not ended, and the thread
    // leaves at its next look at the stop flag once the call has returned.
    [Fact]
    public void StopOnTheCommandThreadItselfReturnsAtOnceAndTheThreadThenEnds()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var done = new ManualResetEventSlim();
        bool? ended = null;
        var itemRuns = 0;
        var took = TimeSpan.MaxValue;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            var started = System.Diagnostics.Stopwatch.GetTimestamp();
            ended = producer.Stop(() => itemRuns++);
            took = System.Diagnostics.Stopwatch.GetElapsedTime(started);
            done.Set();
        }, () => { }));
        producer.Start();

        Assert.True(done.Wait(TimeSpan.FromSeconds(20)), "Stop on the command thread never returned");
        Assert.False(ended);
        Assert.Equal(0, itemRuns);
        Assert.True(took < TimeSpan.FromSeconds(1), $"Stop on the command thread took {took.TotalMilliseconds:F0} ms");
        Assert.True(SpinWait.SpinUntil(() => !producer.IsAlive, TimeSpan.FromSeconds(10)), "The command thread did not end");
    }

    // The guest frame pacer reads these (GuestFramePacer, Metal): interpreting and waiting on the consumer produce the
    // frame; a stream with nothing queued does not, nor a stopped one.
    [Fact]
    public void TheProducerSaysWhetherItIsProducingAFrame()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var completed = new ManualResetEventSlim();
        bool interpreting = false, waitingOnConsumer = false;
        var stateInRun = -1;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            interpreting = producer.Producing && !producer.Blocked;
            producer.Run(() =>
            {
                stateInRun = producer.ProducerState;
                waitingOnConsumer = producer.Producing;
            });
            completed.Set();
        }, () => { }));
        Assert.False(producer.Producing);
        producer.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return completed.IsSet;
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
            Assert.True(interpreting);
            Assert.Equal(DeferredCommandThread.ProducerRunWait, stateInRun);
            Assert.True(waitingOnConsumer);
            Assert.True(SpinWait.SpinUntil(() => !producer.Producing, TimeSpan.FromSeconds(10)), "an empty stream stops producing");
            Assert.False(producer.Blocked);
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }

        Assert.Equal(DeferredCommandThread.ProducerIdleState, producer.ProducerState);
        Assert.False(producer.Producing);
    }

    // The host sends what it holds to the GPU when the stream has nothing runnable (ProducerIdle; the Metal host's
    // RequestIdleCommit), whether every queue is empty or all wait: what the stream posted before that, labels a guest thread
    // may wait for included, comes first. Upstream marks the last label of a burst at the same places (MarkBurstEnds).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStreamWithNothingRunnableAsksForACommitBehindWhatItPosted(bool blocked)
    {
        const ulong stream = StreamRunner.CommandAddress;
        const ulong label = StreamRunner.LabelAddress;
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        var items = new List<string>();
        var states = new System.Collections.Concurrent.ConcurrentQueue<int>();
        producer.ProducerIdle = () =>
        {
            states.Enqueue(producer.ProducerState);
            producer.Post(() => items.Add("commit"));
        };
        Assert.True(queue.TryEnqueueControlBarrier(() => producer.Post(() => items.Add("label")), () => { }));
        if (blocked)
        {
            host.WriteDword(label, 0);
            var words = StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 0x13u, StreamRunner.Low(label), StreamRunner.High(label), 1, 0xFFFF_FFFFu, 0);
            host.WriteWords(stream, words);
            queue.EnqueueGraphics(stream, (uint)words.Length, 1, null);
        }

        var wanted = blocked ? DeferredCommandThread.ProducerBlockedState : DeferredCommandThread.ProducerIdleState;
        producer.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return items.Contains("commit") && states.Contains(wanted);
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }

        Assert.Equal("label", items[0]);
        Assert.Contains("commit", items);
    }

    // A read the stopping GPU host refused on the render thread (UnlandedReadException) reaches the command thread as a
    // refusal, from a synchronous callback (WaitFor) and from posted work (ThrowIfFailed): never inside an
    // InvalidOperationException, which the shader cache's filters take for a rejected shader or plan and go on from
    // (ShaderProgramCache: the draw skipped, or links per record), so the slice would not end at the stop. Any other
    // failure keeps the InvalidOperationException it had.
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void ARefusedReadReachesTheCommandThreadAsARefusalNotAsAnInvalidOperation(bool synchronous, bool refusal)
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var completed = new ManualResetEventSlim();
        Exception thrown = refusal
            ? new SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException("refused")
            : new InvalidOperationException("the work failed");
        Exception? seen = null;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            try
            {
                if (synchronous)
                {
                    producer.Run(() => throw thrown);
                }
                else
                {
                    producer.Post(() => throw thrown);
                    // Returns once the posted work has run and failed (or throws that failure itself).
                    producer.Run(static () => { });
                    producer.ThrowIfFailed();
                }
            }
            catch (Exception exception)
            {
                seen = exception;
            }

            completed.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() =>
            {
                try
                {
                    producer.RunBatch(long.MaxValue, 64, () => { });
                }
                catch (Exception exception) when (Wraps(exception, thrown))
                {
                    // Posted work rethrows its failure on the render thread too, and the thread's failure after it.
                }

                return completed.IsSet;
            }, TimeSpan.FromSeconds(10)), "the command thread never got past the failed work");
            Assert.NotNull(seen);
            Assert.Same(thrown, seen!.InnerException);
            if (refusal)
            {
                Assert.IsType<SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException>(seen);
                Assert.True(SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException.IsStop(seen));
                // The filters at ShaderProgramCache.cs (the draw's link, the per-record fallback) do not take it.
                Assert.False(seen is InvalidOperationException or SharpEmu.ShaderCompiler.Resources.ResourcePlanException);
            }
            else
            {
                Assert.IsType<InvalidOperationException>(seen);
                Assert.False(SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException.IsStop(seen));
            }
        }
        finally
        {
            try
            {
                producer.Stop(() =>
                {
                    try
                    {
                        producer.RunBatch(long.MaxValue, 64, () => { });
                    }
                    catch (Exception exception) when (Wraps(exception, thrown))
                    {
                    }
                });
            }
            catch (Exception exception) when (Wraps(exception, thrown))
            {
                // Stop reports the posted work's failure once more.
            }
        }
    }

    private static bool Wraps(Exception? exception, Exception inner)
    {
        for (var current = exception; current is not null; current = current.InnerException)
        {
            if (ReferenceEquals(current, inner))
            {
                return true;
            }
        }

        return false;
    }

    // A barrier or pass end only orders GPU commands: it runs in stream order like any other
    // item, but the draws after it do not wait for it to resolve their programs.
    [Fact]
    public void AnOrderingItemRunsInOrderWithoutHoldingTheGate()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var completed = new ManualResetEventSlim();
        var values = new List<int>();
        long gateAfterPost = -1, gateAfterOrdering = -1;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            producer.Post(() => values.Add(1));
            gateAfterPost = producer.Gate;
            producer.PostOrdering(() => values.Add(2));
            gateAfterOrdering = producer.Gate;
            producer.Run(() => values.Add(3));
            completed.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return completed.IsSet;
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
            Assert.Equal(new[] { 1, 2, 3 }, values);
            Assert.Equal(gateAfterPost, gateAfterOrdering);
            Assert.Equal(gateAfterPost + 1, producer.Gate);
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }
    }

    // A look past a job's closed gate may read nothing that a store named ahead of the job still changes, whatever kind of item
    // carries it; what is queued behind the job is not its business.
    [Fact]
    public void EveryNamedStoreAheadOfAJobHoldsItsRangeForALookPastTheGate()
    {
        var host = new RecordingCommandStreamHost();
        var producer = new DeferredCommandThread(new CommandStreamQueue(host), host.Memory, _ => { }, null, () => { }, false);
        Assert.False(producer.NamedStoreHolds(0, 0x1000, 0x1000));
        producer.PostRange(() => { }, 0x1000, 0x100);
        producer.PostRange(() => { }, 0x2000, 0x100, ungated: true);
        producer.PostLabel(() => { }, 0x3000, 8);
        const ulong stored = RecordingCommandStreamHost.MemoryBase + 0x4000;
        producer.PostWrite(stored, new byte[16]);
        foreach (var (address, size) in new[] { (0x1000UL, 0x100UL), (0x2000UL, 0x100UL), (0x3000UL, 8UL), (stored, 16UL) })
        {
            Assert.True(producer.NamedStoreHolds(0, address + size - 4, 4), $"0x{address:X}");
            Assert.True(producer.NamedStoreHolds(0, address - 4, 8), $"0x{address:X}");
            Assert.False(producer.NamedStoreHolds(0, address + size, 4), $"0x{address:X}");
            Assert.False(producer.NamedStoreHolds(0, address - 4, 4), $"0x{address:X}");
            Assert.False(producer.NamedStoreHolds(-1, address, 4), $"0x{address:X}");
        }

        while (producer.HasWork)
        {
            Assert.True(producer.RunBatch(long.MaxValue, 64, () => { }) > 0);
        }

        Assert.False(producer.NamedStoreHolds(0, 0x1000, 0x4000));
        Assert.False(producer.NamedStoreHolds(0, stored, 16));
    }

    [Fact]
    public void AnUngatedWriteHoldsOnlyItsRangeForTheResolutionsAfterIt()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var queued = new ManualResetEventSlim();
        long gateBefore = -1, gateAfter = -1;
        bool heldInside = false, heldOutside = true, heldEarlierJob = true, heldGated = true;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            gateBefore = producer.Gate;
            producer.PostRange(() => { }, 0x1000, 0x100, ungated: true);
            gateAfter = producer.Gate;
            producer.PostRange(() => { }, 0x8000, 0x100);
            heldInside = producer.PendingRangeHolds(0, 0x10F0, 0x20);
            heldOutside = producer.PendingRangeHolds(0, 0x1100, 0x20);
            heldEarlierJob = producer.PendingRangeHolds(-1, 0x1000, 0x10);
            heldGated = producer.PendingRangeHolds(0, 0x8000, 0x10);
            queued.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(queued.Wait(TimeSpan.FromSeconds(10)));
            Assert.Equal(gateBefore, gateAfter);
            Assert.True(heldInside);
            Assert.False(heldOutside);
            Assert.False(heldEarlierJob);
            Assert.False(heldGated);
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return !producer.PendingRangeHolds(0, 0x1000, 0x100);
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }
    }

    [Fact]
    public void AQueuedFillAnswersReadsOfTheBytesItCoversUntilAWriteQueuedAfterItOverlaps()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var queued = new ManualResetEventSlim();
        var inside = new byte[4];
        var shifted = new byte[2];
        bool readInside = false, readShifted = false, readPartial = true, readCovered = true, readBehindLabel = false;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            producer.PostFill(() => { }, 0x1000, 0x10, 0x44332211u, ungated: true);
            readInside = producer.TryReadQueuedFill(0x1004, inside);
            readShifted = producer.TryReadQueuedFill(0x1001, shifted);
            readPartial = producer.TryReadQueuedFill(0x100E, new byte[4]);
            producer.PostLabel(() => { }, 0x1000, 0x8, ungated: true);
            readBehindLabel = producer.TryReadQueuedFill(0x1000, new byte[4]);
            producer.PostRange(() => { }, 0x1008, 0x4, ungated: true);
            readCovered = producer.TryReadQueuedFill(0x1008, new byte[4]);
            queued.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(queued.Wait(TimeSpan.FromSeconds(10)));
            Assert.True(readInside);
            Assert.Equal(new byte[] { 0x11, 0x22, 0x33, 0x44 }, inside);
            Assert.True(readShifted);
            Assert.Equal(new byte[] { 0x22, 0x33 }, shifted);
            Assert.False(readPartial);
            Assert.True(readBehindLabel);
            Assert.False(readCovered);
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return !producer.TryReadQueuedFill(0x1000, new byte[4]);
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }
    }

    [Fact]
    public void QueuedWritesOfKnownBytesAnswerReadsTheyFullyCoverWithoutDraining()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        using var queued = new ManualResetEventSlim();
        var written = new byte[4];
        var qword = new byte[8];
        bool readWrite = false, readPastWrite = true, readQword = false, readGap = true, readShadowed = true;
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            // An 8-byte command-processor write: reads inside it are its bytes.
            producer.PostWrite(() => { }, 0x2000, [1, 2, 3, 4, 5, 6, 7, 8], ungated: true);
            readWrite = producer.TryReadQueuedFill(0x2002, written);
            readPastWrite = producer.TryReadQueuedFill(0x2006, new byte[4]);
            // Two qwords 16 bytes apart: the gap between them is not this item's to answer.
            producer.PostQwords(() => { }, 0x3000, 0x18, 0x1122334455667788ul, 0x10, ungated: true);
            readQword = producer.TryReadQueuedFill(0x3010, qword);
            readGap = producer.TryReadQueuedFill(0x3008, new byte[4]);
            // An unknown range queued after the write decides its bytes again.
            producer.PostRange(() => { }, 0x2000, 0x4, ungated: true);
            readShadowed = producer.TryReadQueuedFill(0x2000, new byte[4]);
            queued.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(queued.Wait(TimeSpan.FromSeconds(10)));
            Assert.True(readWrite);
            Assert.Equal(new byte[] { 3, 4, 5, 6 }, written);
            Assert.False(readPastWrite);
            Assert.True(readQword);
            Assert.Equal(BitConverter.GetBytes(0x1122334455667788ul), qword);
            Assert.False(readGap);
            Assert.False(readShadowed);
            producer.ThrowIfFailed();
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ProducerFailureIsReportedAndThreadCanBeStopped(bool useHostQos)
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        using var failed = new ManualResetEventSlim();
        var expected = new InvalidOperationException("producer failure");
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, failed.Set, useHostQos);
        Assert.True(queue.TryEnqueueControlBarrier(() => throw expected, () => { }));
        producer.Start();
        try
        {
            Assert.True(failed.Wait(TimeSpan.FromSeconds(10)));
            Assert.Same(expected, Assert.Throws<InvalidOperationException>(producer.ThrowIfFailed).InnerException);
        }
        finally
        {
            producer.Stop(() => { });
        }
        Assert.False(producer.IsAlive);
    }
}
