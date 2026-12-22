// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Tests.Shared;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

/// <summary>
/// What the command stream hands the consumer per slice: a slice's prologue goes out in front of its first item and not
/// at all for a slice that posts nothing; a release that yields leaves the other watched heads parked; an acquire is one
/// ordering call; the consumer's park does not lose a wake-up.
/// </summary>
public sealed class CommandStreamSliceWorkTests
{
    private const ulong Label = StreamRunner.LabelAddress;
    private const ulong Graphics = StreamRunner.CommandAddress;
    private const ulong Compute = StreamRunner.DataAddress;

    private static uint[] WaitEqual(ulong address, uint reference) =>
        StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 0x13u, StreamRunner.Low(address), StreamRunner.High(address), reference, 0xFFFF_FFFFu, 0);

    // Runs body on the producer thread (as a control barrier the queue runs there) and the items on this thread.
    private static List<string> RunOnProducer(Action<DeferredCommandThread, List<string>> body, Action<DeferredCommandThread>? configure = null)
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false);
        var log = new List<string>();
        producer.SlicePrologue = (queueId, submissionId) => log.Add($"prologue {queueId}:{submissionId}");
        configure?.Invoke(producer);
        using var done = new ManualResetEventSlim();
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            body(producer, log);
            done.Set();
        }, () => { }));
        producer.Start();
        try
        {
            // The consumer runs while the body does: a synchronous Run in it waits for this thread.
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return done.IsSet && !producer.HasWork;
            }, TimeSpan.FromSeconds(10)));
            producer.ThrowIfFailed();
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }

        return log;
    }

    [Fact]
    public void ASliceThatPostsNothingPostsNoPrologueAndOneThatDoesPostsItFirstAndOnce()
    {
        bool? emptyPosted = null, busyPosted = null;
        long sequenceAfterEmpty = -1, sequenceBefore = -1;
        (long, long, long) counters = default;
        var log = RunOnProducer((producer, log) =>
        {
            sequenceBefore = producer.PostSequence;
            // A head that re-reads an unmet wait: begun, nothing posted, ended. N times.
            for (var retry = 0; retry < 50; retry++)
            {
                producer.BeginSlice(3, 7);
                emptyPosted = producer.EndSlice();
            }

            sequenceAfterEmpty = producer.PostSequence;
            producer.BeginSlice(4, 9);
            Assert.True(producer.SlicePrologueOwed);
            producer.Post(() => log.Add("a"));
            Assert.False(producer.SlicePrologueOwed);
            producer.PostOrdering(() => log.Add("b"));
            busyPosted = producer.EndSlice();
            // After the slice: no prologue owed, none posted.
            producer.Post(() => log.Add("c"));
            counters = producer.TakeSliceCounters();
        });

        Assert.False(emptyPosted);
        Assert.True(busyPosted);
        Assert.Equal(sequenceBefore, sequenceAfterEmpty);
        Assert.Equal(["prologue 4:9", "a", "b", "c"], log);
        Assert.Equal((51L, 1L, 50L), counters);
    }

    [Fact]
    public void ASynchronousRunInASliceGetsThePrologueAheadOfIt()
    {
        var log = RunOnProducer((producer, log) =>
        {
            producer.BeginSlice(1, 2);
            producer.Run(() => log.Add("run"));
            _ = producer.EndSlice();
        });

        Assert.Equal(["prologue 1:2", "run"], log);
    }

    // A blocked head that posts a host call on every retry (CommitPendingOperandWrite) sends a prologue in front of it: the
    // stall watchdog must count neither, or it never ends a run whose operand will not come.
    [Fact]
    public void ASlicePrologueIsNoGuestProgress()
    {
        long before = 0, after = 0;
        SharpEmu.HLE.GuestGpuProgress progress = new();
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host) { Progress = progress };
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => { }, false) { SlicePrologue = (_, _) => { } };
        using var done = new ManualResetEventSlim();
        Assert.True(queue.TryEnqueueControlBarrier(() =>
        {
            before = progress.SampleLocal().LastWork;
            producer.BeginSlice(0, 1);
            producer.Run(() => { });
            _ = producer.EndSlice();
            producer.BeginSlice(0, 1);
            producer.Run(() => { });
            _ = producer.EndSlice();
            after = progress.SampleLocal().LastWork;
            done.Set();
        }, () => { }));
        producer.Start();
        try
        {
            Assert.True(SpinWait.SpinUntil(() =>
            {
                producer.RunBatch(long.MaxValue, 64, () => { });
                return done.IsSet && !producer.HasWork;
            }, TimeSpan.FromSeconds(10)));
        }
        finally
        {
            producer.Stop(() => producer.RunBatch(long.MaxValue, 64, () => { }));
        }

        Assert.Equal(before, after);
    }

    // The whole queue: a head re-reading its unmet wait N times ends every slice (EndSlice after each), so a host
    // that posts its slice beginning lazily posts nothing for them.
    [Fact]
    public void EverySliceEndsWithEndSliceIncludingThoseThatMakeNoProgress()
    {
        var host = new RecordingCommandStreamHost { RecordSliceEnds = true };
        var queue = new CommandStreamQueue(host);
        host.WriteDword(Label, 0);
        var words = StreamRunner.Concat(WaitEqual(Label, 1));
        host.WriteWords(Graphics, words);
        queue.EnqueueGraphics(Graphics, (uint)words.Length, 1, null);

        for (var retry = 0; retry < 5; retry++)
        {
            Assert.Equal(SliceResult.BlockedWithoutProgress, queue.ProcessOne());
            queue.RetryBlocked();
        }

        Assert.Equal(5, host.Calls.Count(call => call == "begin 0 1"));
        Assert.Equal(5, host.SliceEnds);
        Assert.DoesNotContain("flush", host.Calls);
        // Each begin is closed by its end before the next begins.
        var order = host.Calls.Where(call => call is "begin 0 1" or "end_slice").ToArray();
        for (var index = 0; index < order.Length; index++)
        {
            Assert.Equal(index % 2 == 0 ? "begin 0 1" : "end_slice", order[index]);
        }

        host.WriteDword(Label, 1);
        queue.RetryBlocked();
        Assert.Equal(SliceResult.Completed, queue.ProcessOne());
        Assert.Equal(6, host.SliceEnds);
    }

    // Graphics, compute 1 (older), compute 2 (the release), compute 3 (younger), all parked on unmet waits. The release
    // on compute 2 yields: compute 1 re-reads its wait; with the switch on, nothing else does.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AYieldingReleaseRetriesOnlyTheOlderComputeHeads(bool olderOnly)
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host) { YieldWakesOlderOnly = olderOnly };
        host.WriteDword(Label, 0);
        Enqueue(host, queue, Graphics, null, 1);
        Enqueue(host, queue, Compute, 0x20u, 2);
        Enqueue(host, queue, Compute + 0x100, 0x21u, 3);
        Enqueue(host, queue, Compute + 0x200, 0x22u, 4);
        for (var slice = 0; slice < 4; slice++)
        {
            _ = queue.ProcessOne();
        }

        Assert.Equal(4, queue.BlockedQueueCount);
        var releaseQueue = 2;
        var ordinal = queue.GetInterpreter(releaseQueue).AdmissionOrdinal;
        Assert.True(queue.GetInterpreter(1).AdmissionOrdinal < ordinal);
        Assert.True(queue.GetInterpreter(3).AdmissionOrdinal > ordinal);

        Assert.True(queue.YieldToOlderWork(releaseQueue, ordinal, runnableOnly: false));

        if (olderOnly)
        {
            // Compute 1 is retried; graphics, compute 3 and the releasing queue's own head stay parked.
            Assert.Equal((1UL, 2UL), (queue.YieldRetries, queue.YieldRetriesSkipped));
            Assert.Equal(3, queue.BlockedQueueCount);
            host.Calls.Clear();
            Assert.Equal(SliceResult.BlockedWithoutProgress, queue.ProcessOne());
            Assert.Equal(["begin 1 2"], host.Calls.Where(call => call.StartsWith("begin", StringComparison.Ordinal)));
        }
        else
        {
            Assert.Equal(0, queue.BlockedQueueCount);
        }
    }

    // A head whose wait no poll re-reads (an operand a shader has not written yet) is retried at a yield, older or not.
    [Fact]
    public void AYieldingReleaseRetriesAHeadThatIsNotWatched()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host) { YieldWakesOlderOnly = true };
        host.WriteDword(Label, 0);
        // Graphics predicates on a qword the GPU still owes, which parks it on the memory itself.
        const ulong Owed = Label + 0x40;
        host.OwedOperandWrites.Add((Owed, sizeof(ulong)));
        var predication = StreamRunner.Packet(PacketOpcode.SetPredication, (3u << 16) | (1u << 8), StreamRunner.Low(Owed), StreamRunner.High(Owed));
        host.WriteWords(Graphics, predication);
        queue.EnqueueGraphics(Graphics, (uint)predication.Length, 1, null);
        Enqueue(host, queue, Compute, 0x20u, 2);
        Enqueue(host, queue, Compute + 0x100, 0x21u, 3);
        for (var slice = 0; slice < 3; slice++)
        {
            _ = queue.ProcessOne();
        }

        Assert.Equal(3, queue.BlockedQueueCount);
        Assert.True(queue.YieldToOlderWork(2, queue.GetInterpreter(2).AdmissionOrdinal, runnableOnly: false));

        // Graphics (not watched) and the older compute head run again; the releasing queue's own head stays parked.
        Assert.Equal((2UL, 0UL), (queue.YieldRetries, queue.YieldRetriesSkipped));
        Assert.Equal(1, queue.BlockedQueueCount);
    }

    private static void Enqueue(RecordingCommandStreamHost host, CommandStreamQueue queue, ulong address, uint? computeQueue, ulong submissionId)
    {
        var words = StreamRunner.Concat(WaitEqual(Label, 1));
        host.WriteWords(address, words);
        if (computeQueue is { } compute)
        {
            queue.EnqueueCompute(compute, address, (uint)words.Length, submissionId, null);
        }
        else
        {
            queue.EnqueueGraphics(address, (uint)words.Length, submissionId, null);
        }
    }

    // One OrderShaderWrites call per acquire: the barrier with a cache action, the release always, barrier first.
    [Fact]
    public void AnAcquireIsOneOrderingCallWithItsBarrierBeforeItsRelease()
    {
        var runner = new StreamRunner();
        runner.Interpreter.AcquireMemory(1u << 23, 0);
        runner.Interpreter.AcquireMemory(0, 0);

        Assert.Equal([(true, true), (false, true)], runner.Host.OrderingCalls);
        Assert.Equal(["barrier"], runner.Host.Calls);
        Assert.Equal(2, runner.Host.ShaderWriteReleases);
    }
}
