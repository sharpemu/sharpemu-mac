// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Tests.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.FrameState;

/// <summary>What a queue carries over a frame boundary goes into a recording and out of it again (docs/macos/frame-replay.md).</summary>
[Collection(CommandStreamQueueStateCollection.Name)]
public sealed class InterpreterFrameStateTests
{
    // Of one submission, one slice, one process, or how the queue was built: nothing of them outlives a frame boundary in the guest's
    // eyes. A new field of the interpreter goes here or into GpuCommandInterpreter.SavedFields.
    private static readonly HashSet<string> NotState =
    [
        "_callReadOrder", "_callOrderKindsSeen", "CallReadBehindForTest", "_ticketShadow", "_ticketWords", "_ticketFound", "_ticketTable",
        "IndirectInstanceInherit", "_indexExtents", "_indexExtentDraws", "_trackDispatchOverlap", "_displayWaitExecution",
        "_displayWaitAddress", "_displayWaitOrder", "Queues", "_yieldedExecution", "_yieldedPacket", "_yieldChecks", "_suspendedForYield",
        "_lookaheadSubmitId", "_lookaheadBuffer", "_lookaheadEnd", "QueuedSubmissionsLookup", "AdmissionOrdinal", "_lookaheadCovered",
        "_lookaheadBlock", "_lookaheadBlockAddress", "_lookaheadBlockDwords", "BatchCommandProcessorWrites", "_packetBlocks",
        "_packetBlockSlice", "_packetBlockWrites", "UsePacketBlocks", "ServeRootFromCopy", "SubmittedCopyServes", "VerifyPacketBlocks",
        "PacketBlockFills", "PacketBlockRefusals", "_contextStamps", "_sliceStartTicks", "_streamContextReportedPacket",
        "_clobberTablePacket", "_clobberTableAddress", "_clobberTableCount", "StrictHeaders", "_host", "_commandStamps", "_packetHandlers",
        "_payloadScratchByDepth", "_packetWindowsByDepth", "_packetWindowGeneration", "_pendingCommands", "_execution", "_chainRequested",
        "_packetSerial", "LastPacketAddress", "LastPacketDepth", "_submittedCommands", "_submittedRegisterTables", "_submittedTablesFromCopy",
        "_submittedCommandAddress", "_lastWriteAddress", "_lastWriteValue", "_lastWriteLength", "_lastWritePacket", "_lastWriteIsImmediate",
        "_softWait", "_suspendedForLanding", "_packetAddress", "_runs", "_rewind", "_cpWriteCausal", "_pendingAnswersAtWrite", "_packetTrace",
        "_packetTraceCount", "_indirectArguments", "QueueId", "CompletionLabelsRequireGpu", "InterruptEventId", "Landings",
        "MayDeferForLanding", "CompletedGpuTick", "TypedRegisters", "PendingFlip", "_syntheticOcclusionCounters", "_dsHasWaitOperands",
        "_dsWaitReference", "_dsWaitMask", "_dsWaitFunction", "_dsWaitCurrent", "_yieldRequested", "GuestMemoryWritten",
        "PendingLabelRecorded", "PendingQwordsRecorded", "PendingLabelLookup",
        // Diagnostics: who set a base, what was skipped, the words of the last packet; and the undo log of a run still being recorded.
        "CallsCompared", "LastPacketWords", "_runUndo", "_drawIndirectBaseSetBy", "_dispatchIndirectBaseSetBy", "_deferredInstanceCountSetBy",
        "_skippedPredicates",
    ];

    private static string NameOf(FieldInfo field) => field.Name[0] == '<' ? field.Name[1..field.Name.IndexOf('>')] : field.Name;

    private static void AssertClassified(Type type, IEnumerable<string> saved, IEnumerable<string> not)
    {
        var fields = PlainGraph.FieldsOf(type).Select(NameOf).ToHashSet();
        var known = saved.Concat(not).ToArray();
        Assert.Equal(known.Length, known.Distinct().Count());
        Assert.True(fields.SetEquals(known),
            $"{type.Name}: say of these whether a recording holds them: {string.Join(", ", fields.Except(known))}; gone: {string.Join(", ", known.Except(fields))}");
    }

    [Fact]
    public void EveryFieldOfTheInterpreterIsSavedOrKnownNotToBeState() =>
        AssertClassified(typeof(GpuCommandInterpreter), GpuCommandInterpreter.SavedFields, NotState);

    [Fact]
    public void EveryFieldOfTheRegisterBanksIsSavedOrMadeFresh() =>
        AssertClassified(typeof(RegisterBanks), RegisterBanks.SavedFields, RegisterBanks.FieldsMadeFresh);

    private static byte[] Save(GpuCommandInterpreter interpreter)
    {
        var bytes = new MemoryStream();
        interpreter.SaveFrameState(new BinaryWriter(bytes), new PlainGraph());
        return bytes.ToArray();
    }

    [Fact]
    public void AnotherInterpreterGoesOnWithTheRegistersOfTheFirst()
    {
        var first = new StreamRunner();
        first.Run(
            StreamRunner.Packet(PacketOpcode.SetContextRegister, ContextRegisterOffset.CbTargetMask, 0xF3),
            StreamRunner.Packet(PacketOpcode.SetShaderRegister, 0x10, 0xAA),
            StreamRunner.Packet(PacketOpcode.SetUserConfigRegister, 0x1000_0243, 0x1),
            StreamRunner.CustomPacket(PacketOpcode.Nop, PacketCustomCode.ContextState, (uint)ContextStateOperation.Push, 0),
            StreamRunner.Packet(PacketOpcode.SetContextRegister, ContextRegisterOffset.CbTargetMask, 0x5));
        var state = Save(first.Interpreter);

        var second = new StreamRunner();
        // Something else before: none of it may stay.
        second.Run(
            StreamRunner.Packet(PacketOpcode.SetContextRegister, ContextRegisterOffset.CbTargetMask, 0xFF),
            StreamRunner.Packet(PacketOpcode.SetShaderRegister, 0x11, 0xBB));
        var stamp = second.Interpreter.TypedRegisters.ContextStamp;
        var graph = new PlainGraph();
        second.Interpreter.LoadFrameState(new BinaryReader(new MemoryStream(state)), graph);

        Assert.Empty(graph.Notes);
        Assert.Equal(state, Save(second.Interpreter));
        var typed = second.Interpreter.TypedRegisters;
        Assert.Equal(0x5u, typed.Context.RenderTargetMask);
        Assert.Equal(0xAAu, typed.Shader.Pixel.UserScalars.Values[4]);
        Assert.Equal(1u, second.Interpreter.IndexTypeAndSize);
        Assert.NotEqual(stamp, typed.ContextStamp);

        second.Run(StreamRunner.CustomPacket(PacketOpcode.Nop, PacketCustomCode.ContextState, (uint)ContextStateOperation.Pop, 0));
        Assert.Equal(0xF3u, second.Interpreter.TypedRegisters.Context.RenderTargetMask);
        // The first one's registers are its own still.
        Assert.Equal(0x5u, first.Interpreter.TypedRegisters.Context.RenderTargetMask);
        Assert.Equal(state, Save(first.Interpreter));
    }

    [Fact]
    public void NothingTheSavedFieldsCanHoldIsRefusedLater()
    {
        Assert.Empty(PlainGraph.FindUnsavable(typeof(GpuCommandInterpreter), GpuCommandInterpreter.SavedFields));
        Assert.Empty(PlainGraph.FindUnsavable(typeof(RegisterBanks), RegisterBanks.SavedFields));
        // The check finds what it is for.
        Assert.NotEmpty(PlainGraph.FindUnsavable(typeof(GpuCommandInterpreter), ["PendingLabelLookup"]));
    }

    private const ulong Label = StreamRunner.LabelAddress;

    private static uint[] WaitEqual(ulong address, uint value) =>
        StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 0x13u, StreamRunner.Low(address), StreamRunner.High(address), value, uint.MaxValue, 0);

    private static uint[] WriteLabel(ulong address, uint value) =>
        StreamRunner.Packet(PacketOpcode.WriteData, 0x500u, StreamRunner.Low(address), StreamRunner.High(address), value);

    // What a title puts in front of drawing into a display buffer.
    private static uint[] DisplayWait()
    {
        var payload = new uint[16];
        payload[0] = Libs.VideoOut.VideoOutExports.WaitFlipPadMagic;
        payload[1] = 77;
        return StreamRunner.Packet(PacketOpcode.Nop, payload);
    }

    private static void Enqueue(RecordingCommandStreamHost host, CommandStreamQueue queue, uint compute, ulong address, params uint[][] packets)
    {
        var words = StreamRunner.Concat(packets);
        host.WriteWords(address, words);
        if (compute == 0)
        {
            queue.EnqueueGraphics(address, (uint)words.Length, address, null);
        }
        else
        {
            queue.EnqueueCompute(compute, address, (uint)words.Length, address, null);
        }
    }

    // A title that waits for the display inside a submission could never be recorded: the wait's submission was remembered for ever.
    [Fact]
    public void ADisplayWaitThatIsOverDoesNotCountAsAnUnfinishedSubmission()
    {
        var runner = new StreamRunner();
        runner.Run(DisplayWait(), StreamRunner.Packet(PacketOpcode.NumInstances, 3));
        Assert.True(runner.Commands.IsEmpty);
        Assert.NotEmpty(Save(runner.Interpreter));
    }

    [Fact]
    public void BehindABarrierEveryQueueIsBetweenSubmissionsWhereverItsWaitsStood()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        // Graphics waits in the middle for what one compute queue writes, that one for the other.
        Enqueue(host, queue, 0, StreamRunner.CommandAddress, DisplayWait(), WaitEqual(Label, 1), DisplayWait(), StreamRunner.Packet(PacketOpcode.NumInstances, 5));
        Enqueue(host, queue, GpuCommandInterpreter.ComputeQueueBase + 17, StreamRunner.CommandAddress + 0x400, WaitEqual(Label + 0x40, 2), WriteLabel(Label, 1));
        Enqueue(host, queue, GpuCommandInterpreter.ComputeQueueBase + 25, StreamRunner.CommandAddress + 0x800, WriteLabel(Label + 0x40, 2));
        List<string>? refusals = null;
        Assert.True(queue.TryEnqueueControlBarrier(() => queue.SaveFrameState(new BinaryWriter(new MemoryStream()), refusals = []), static () => { }));
        for (var slice = 0; slice < 50 && refusals is null; slice++)
        {
            _ = queue.ProcessOne();
        }

        Assert.Empty(Assert.IsType<List<string>>(refusals));
        Assert.Equal(5u, queue.GetInterpreter(0).InstanceCount);
    }

    [Fact]
    public void EveryQueueThatCannotBeSavedIsNamed()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        Enqueue(host, queue, 0, StreamRunner.CommandAddress, WaitEqual(Label, 1), StreamRunner.Packet(PacketOpcode.NumInstances, 5));
        Enqueue(host, queue, GpuCommandInterpreter.ComputeQueueBase + 17, StreamRunner.CommandAddress + 0x400, WaitEqual(Label + 0x40, 2));
        var ran = false;
        Assert.True(queue.TryEnqueueControlBarrier(() => ran = true, static () => { }));
        for (var slice = 0; slice < 10; slice++)
        {
            _ = queue.ProcessOne();
        }

        Assert.False(ran);
        var refusals = new List<string>();
        queue.SaveFrameState(new BinaryWriter(new MemoryStream()), refusals);
        Assert.Equal(2, refusals.Count);
        Assert.Contains($"queue 0 has 1 unfinished submissions, the first begun, waiting for GuestMemory at 0x{Label:X}", refusals);
        Assert.Contains(refusals, reason => reason.Contains($"0x{Label + 0x40:X}", StringComparison.Ordinal));
    }

    // A replay waits for a label while a queue stands at a rewind: only the word named here tells it which store of the guest to give.
    [Fact]
    public void AQueueThatStandsNamesTheWordTheGuestHasToStore()
    {
        const ulong rewind = StreamRunner.CommandAddress + 0x400;
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        Assert.True(queue.StandsStill());
        Enqueue(host, queue, 0, StreamRunner.CommandAddress, WaitEqual(Label, 1));
        Enqueue(host, queue, GpuCommandInterpreter.ComputeQueueBase + 17, rewind, StreamRunner.Packet(PacketOpcode.Rewind, 0), WriteLabel(Label, 1));
        Assert.False(queue.StandsStill());
        for (var slice = 0; slice < 10; slice++)
        {
            _ = queue.ProcessOne();
        }

        Assert.True(queue.StandsStill());
        Assert.Equal([Label, rewind + sizeof(uint)], queue.StandsAt());
        Assert.Contains($"wait=Unknown@0x{rewind + sizeof(uint):X}", queue.DescribeHeads(), StringComparison.Ordinal);

        host.WriteDword(rewind + sizeof(uint), 0x8000_0000);
        queue.Wake();
        queue.NotifyGuestMemoryWritten(rewind, 8);
        for (var slice = 0; slice < 10; slice++)
        {
            _ = queue.ProcessOne();
        }

        Assert.Empty(queue.StandsAt());
        Assert.Equal(1u, host.ReadDword(Label));
    }

    // A replay keeps the streams behind the guest's stores: an open gate is not passed until it says so, and what stands there is found.
    [Fact]
    public void AStreamStandsAtAnOpenGateUntilItMayGoOn()
    {
        const ulong commands = StreamRunner.CommandAddress;
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        host.WriteDword(Label, 1);
        var open = false;
        var asked = new List<ulong>();
        FrameRecordHooks.AttachReplay((queue, packet) =>
        {
            Assert.Equal(0, queue);
            asked.Add(packet);
            return open;
        }, null);
        try
        {
            Enqueue(host, queue, 0, commands, StreamRunner.Packet(PacketOpcode.Rewind, 0x8000_0000), WriteLabel(Label + 0x40, 5),
                WaitEqual(Label, 1), WriteLabel(Label + 0x40, 6));
            void Run()
            {
                for (var slice = 0; slice < 10; slice++)
                {
                    _ = queue.ProcessOne();
                }
            }

            Run();
            Assert.True(queue.StandsStill());
            Assert.Equal([commands], asked.Distinct());
            Assert.Equal(0u, host.ReadDword(Label + 0x40));

            open = true;
            queue.LookAgain();
            Assert.False(queue.StandsStill());
            _ = queue.ProcessOne();
            open = false;
            Run();
            open = true;
            queue.LookAgain();
            Run();
            Assert.Equal(2, asked.Distinct().Count());
            Assert.Equal(6u, host.ReadDword(Label + 0x40));
        }
        finally
        {
            FrameRecordHooks.AttachReplay(null, null);
        }
    }
}
