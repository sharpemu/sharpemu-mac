// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

// What of the command stream counts as the GPU side getting on (GuestGpuProgress): work done, never the retries and
// commits of a stream that waits. Counted wrongly, the stall watchdog either ends a run that works or never ends a hung one.
[Collection(CommandStreamQueueStateCollection.Name)]
public sealed class GuestGpuProgressWorkTests
{
    private const ulong Label = StreamRunner.LabelAddress;

    private readonly GuestGpuProgress _progress = new();
    private readonly RecordingCommandStreamHost _host = new();
    private long _seen;

    private sealed record Work : AgcExports.DeferredWork;

    // Whether anything was counted since the last call.
    private bool Advanced()
    {
        var last = _progress.Sample().LastWork;
        var moved = last != _seen;
        _seen = last;
        return moved;
    }

    private void Submit(CommandStreamQueue queue, ulong submission, params uint[][] packets)
    {
        var words = StreamRunner.Concat(packets);
        _host.WriteWords(StreamRunner.CommandAddress, words);
        queue.EnqueueGraphics(StreamRunner.CommandAddress, (uint)words.Length, submission, null);
    }

    private static uint[] WaitForLabel(uint value) =>
        StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 3 | 0x10u,
            StreamRunner.Low(Label), StreamRunner.High(Label), value, 0xFFFF_FFFFu, 0);

    [Fact]
    public void ASliceCountsWhenItWalkedPacketsAndNotWhenItOnlyLookedAtItsLabelAgain()
    {
        var queue = new CommandStreamQueue(_host) { Progress = _progress };
        Submit(queue, 1, StreamRunner.Packet(PacketOpcode.NumInstances, 5), WaitForLabel(1), StreamRunner.Packet(PacketOpcode.NumInstances, 6));

        Assert.Equal(SliceResult.Progressed, queue.ProcessOne());
        Assert.True(Advanced());

        // What a blocked stream does for ever: the retry interval's look at the label.
        for (var retry = 0; retry < 3; retry++)
        {
            queue.RetryBlocked();
            Assert.Equal(SliceResult.BlockedWithoutProgress, queue.ProcessOne());
            Assert.Equal(SliceResult.AllBlocked, queue.ProcessOne());
        }

        Assert.False(Advanced());

        _host.WriteDword(Label, 1);
        queue.RetryBlocked();
        Assert.Equal(SliceResult.Completed, queue.ProcessOne());
        Assert.True(Advanced());
        Assert.Equal(SliceResult.NoWork, queue.ProcessOne());
        Assert.False(Advanced());
    }

    [Fact]
    public void TheWorkerCountsTheGuestsWorkAndNotTheHostsCalls()
    {
        var queue = new CommandStreamQueue(_host) { Progress = _progress };
        var stream = new DeferredCommandThread(queue, _host.Memory, _ => { }, null, () => { });

        void Run()
        {
            Assert.Equal(1, stream.RunBatch(long.MaxValue, 64, () => { }));
        }

        // The commit before each wait and the like: a stream that waits for ever posts them for ever.
        stream.Post(() => { });
        Run();
        stream.PostOrdering(() => { });
        Run();
        Assert.False(Advanced());

        stream.EnqueueDeferredDispatch(new Work(), hasJob: false);
        Run();
        Assert.True(Advanced());

        stream.PostWrite(StreamRunner.DataAddress, [1, 2, 3, 4]);
        Run();
        Assert.True(Advanced());

        stream.PostRange(() => { }, StreamRunner.DataAddress, 16);
        Run();
        Assert.True(Advanced());

        stream.PostLabel(() => { }, Label, 4);
        Run();
        Assert.True(Advanced());
        _ = stream.Stop(() => { });
    }

    // The item is counted once it is done: a draw that never returns is not progress.
    [Fact]
    public void AnItemThatIsStillRunningDoesNotCount()
    {
        var queue = new CommandStreamQueue(_host) { Progress = _progress };
        var during = true;
        DeferredCommandThread? stream = null;
        var described = string.Empty;
        stream = new DeferredCommandThread(queue, _host.Memory, _ =>
        {
            during = Advanced();
            described = stream!.DescribeState();
        }, null, () => { });
        stream.EnqueueDeferredDispatch(new Work(), hasJob: false);

        Assert.Equal(1, stream.RunBatch(long.MaxValue, 64, () => { }));
        Assert.False(during);
        Assert.Contains("executing=[Work]", described);
        Assert.Contains("queued_items=1", described);
        Assert.True(Advanced());
        Assert.Contains("executing=[none]", stream.DescribeState());
        _ = stream.Stop(() => { });
    }
}
