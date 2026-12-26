// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

public sealed class GpuCommandInterpreterPacketBlockTests
{
    private const ulong Command = StreamRunner.CommandAddress;
    private const ulong Label = StreamRunner.LabelAddress;
    private const ulong Nested = StreamRunner.DataAddress;

    private static StreamRunner Create(bool verify = false)
    {
        var host = new RecordingCommandStreamHost { SupportsCommandBlocks = true };
        var runner = new StreamRunner(0, host);
        runner.Interpreter.UsePacketBlocks = true;
        runner.Interpreter.VerifyPacketBlocks = verify;
        return runner;
    }

    private static uint[] Instances(uint count) => StreamRunner.Packet(PacketOpcode.NumInstances, count);

    private static uint[] WriteData(ulong destination, uint value) =>
        StreamRunner.Packet(PacketOpcode.WriteData, 5u << 8, StreamRunner.Low(destination), StreamRunner.High(destination), value);

    private static uint[] WaitEqual(ulong address, uint reference) =>
        StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 0x13u, StreamRunner.Low(address), StreamRunner.High(address), reference, 0xFFFF_FFFFu, 0);

    private static uint[] IndirectBuffer(ulong address, uint dwords) =>
        StreamRunner.Packet(PacketOpcode.IndirectBuffer, StreamRunner.Low(address), StreamRunner.High(address) & 0xFFFF, dwords);

    private static ulong PayloadOf(int dwordIndex) => Command + ((ulong)dwordIndex * sizeof(uint));

    [Fact]
    public void ManyPackets_CostOneHostRead()
    {
        var runner = Create();
        var packets = Enumerable.Range(1, 20).Select(index => Instances((uint)index)).ToArray();

        var progress = runner.Run(packets);

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(20u, runner.Interpreter.InstanceCount);
        Assert.Single(runner.Host.BlockReads);
        Assert.Empty(runner.Host.GuestReads);
    }

    [Fact]
    public void ALongStream_RefillsPerBlockAndNeverReadsPastTheCursor()
    {
        var runner = Create();
        var packets = Enumerable.Range(1, 100).Select(index => Instances((uint)index)).ToArray();

        runner.Run(packets);

        Assert.Equal(100u, runner.Interpreter.InstanceCount);
        Assert.InRange(runner.Host.BlockReads.Count, 2, 3);
        Assert.All(runner.Host.BlockReads, read =>
            Assert.True(read.Address + (ulong)read.Size <= Command + 200 * sizeof(uint)));
        Assert.Empty(runner.Host.GuestReads);
    }

    // The counters behind a block's token are moved by other threads as well (the GPU worker's images). An indexed indirect
    // draw asks for its words twice, for the packet and for a run behind it, so the block can be filled again in between:
    // the draw still runs with its own payload.
    [Fact]
    public void ABlockThatGoesStaleAtAnyCheck_LeavesTheDrawsAsTheyAre()
    {
        const ulong indices = StreamRunner.DataAddress + 0x800;
        (StreamRunner Runner, int Checks) Run(int staleAt)
        {
            var runner = Create();
            runner.Host.ResolvesIndirectDrawOnGpu = true;
            var checks = 0;
            runner.Host.OnBlockCheck = () =>
            {
                if (checks++ == staleAt) runner.Host.BlockVersion++;
            };
            var progress = runner.Run(
                StreamRunner.Packet(PacketOpcode.SetBase, 1, StreamRunner.Low(Nested), StreamRunner.High(Nested)),
                StreamRunner.Packet(PacketOpcode.IndexBase, StreamRunner.Low(indices), StreamRunner.High(indices)),
                StreamRunner.Packet(PacketOpcode.IndexType, 0),
                StreamRunner.Packet(PacketOpcode.IndexBufferSize, 40),
                StreamRunner.Packet(PacketOpcode.DrawIndexIndirect, 16, 0, 0, 0x22),
                Instances(0x101), Instances(0x102), Instances(0x103),
                StreamRunner.Packet(PacketOpcode.DrawIndexIndirect, 48, 0, 0, 0),
                Instances(0x104), Instances(0x105), Instances(0x106), Instances(0x107));
            Assert.Equal(SubmissionProgress.Complete, progress);
            return (runner, checks);
        }

        var checks = Run(-1).Checks;
        Assert.True(checks >= 13);
        for (var staleAt = 0; staleAt < checks; staleAt++)
        {
            var runner = Run(staleAt).Runner;
            Assert.Equal([Nested + 16, Nested + 48], runner.Host.IndexedDraws.Select(draw => draw.IndirectArgumentsAddress));
            Assert.All(runner.Host.IndexedDraws, draw => Assert.Equal((40u, indices), (draw.IndexCount, draw.IndexAddress)));
            Assert.Equal(0x107u, runner.Interpreter.InstanceCount);
        }
    }

    [Fact]
    public void ACommandProcessorWriteIntoALaterPacketOfTheSameBlock_IsSeenByThatPacket()
    {
        var runner = Create();
        // Dwords: Instances 0-1, WriteData 2-6, Instances 7-8. The write patches the count at 8.
        var progress = runner.Run(Instances(1), WriteData(PayloadOf(8), 77), Instances(5));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(77u, runner.Interpreter.InstanceCount);
        Assert.True(runner.Host.BlockReads.Count >= 2);
    }

    [Fact]
    public void AHostVersionBumpMidBlock_MakesTheNextPacketReadTheOwedBytes()
    {
        var runner = Create();
        runner.Load(Instances(1), Instances(2), Instances(3));
        var packetsRun = 0;
        // What the real host does when a command-processor write lands in the buffer: the bytes
        // are owed (here: written) and the overlay's version moves.
        var patched = false;
        runner.Host.OnRunPending = () =>
        {
            if (++packetsRun == 2 && !patched)
            {
                patched = true;
                runner.Host.WriteDword(PayloadOf(5), 99);
                runner.Host.BlockVersion++;
            }
        };

        runner.Run();

        Assert.Equal(99u, runner.Interpreter.InstanceCount);
        Assert.Equal(2, runner.Host.BlockReads.Count);
    }

    [Fact]
    public void AGuestCpuWriteBetweenSlices_IsSeenByTheNextSlice()
    {
        var runner = Create();
        // Dwords: Instances 0-1, Wait 2-8, Instances 9-10. The wait is unmet, so the slice ends.
        var progress = runner.Run(Instances(1), WaitEqual(Label, 1), Instances(5));
        Assert.Equal(SubmissionProgress.Blocked, progress);
        Assert.Equal(1u, runner.Interpreter.InstanceCount);
        var readsAfterFirstSlice = runner.Host.BlockReads.Count;

        // The guest rewrites the packet it has not been parsed yet; nothing tells the host.
        runner.Host.WriteDword(PayloadOf(10), 9);
        runner.Host.WriteDword(Label, 1);
        progress = runner.Run();

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
        Assert.True(runner.Host.BlockReads.Count > readsAfterFirstSlice);
    }

    [Fact]
    public void ABlockRefusedForCrossingAPage_FallsBackToPacketReads()
    {
        var runner = Create();
        runner.Host.RefusesBlock = (address, size) => (address >> 12) != ((address + (ulong)size - 1) >> 12);
        // Start 8 bytes under a page boundary, so every block from there on crosses it.
        var start = RecordingCommandStreamHost.MemoryBase + 0x2000 - 8;
        var packets = Enumerable.Range(1, 12).Select(index => Instances((uint)index)).ToArray();
        runner.Load(start, StreamRunner.Concat(packets));

        var progress = runner.Interpreter.Process(runner.Commands, start, runner.Dwords);

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(12u, runner.Interpreter.InstanceCount);
        Assert.NotEmpty(runner.Host.GuestReads);
        // A refusal covers its region: the packets in it do not ask again.
        Assert.Single(runner.Host.BlockReads);
    }

    [Fact]
    public void ABlockWithAnUnmappedTail_FallsBackAndTheMappedPacketsStillRun()
    {
        var runner = Create();
        // 40 dwords fit in memory; the cursor claims 64. The stream suspends before the end of the mapped part.
        var start = RecordingCommandStreamHost.MemoryBase + (ulong)RecordingCommandStreamHost.MemorySize - 40 * sizeof(uint);
        var words = StreamRunner.Concat(Instances(3), Instances(4), WaitEqual(Label, 1));
        Assert.True(words.Length <= 16);
        runner.Host.WriteWords(start, words);

        var progress = runner.Interpreter.Process(new PacketCursorStack(), start, 64);

        Assert.Equal(SubmissionProgress.Blocked, progress);
        Assert.Equal(4u, runner.Interpreter.InstanceCount);
        Assert.Single(runner.Host.BlockReads);
        Assert.NotEmpty(runner.Host.GuestReads);
    }

    [Fact]
    public void AChainedIndirectBuffer_HasABlockPerDepthAndTheParentKeepsItsOwn()
    {
        var runner = Create();
        var nested = StreamRunner.Concat(Instances(10), Instances(11), Instances(12));
        runner.Host.WriteWords(Nested, nested);

        var progress = runner.Run(Instances(1), IndirectBuffer(Nested, (uint)nested.Length), Instances(2));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(2u, runner.Interpreter.InstanceCount);
        Assert.Equal(2, runner.Host.BlockReads.Count);
        Assert.Contains(runner.Host.BlockReads, read => read.Address == Nested);
        Assert.Contains(runner.Host.BlockReads, read => read.Address == Command);
        Assert.Equal(Nested, Assert.Single(runner.Host.GuestReads));
    }

    [Fact]
    public void AnIndirectBuffer_PatchedByTheParentBeforeItRuns_IsReadAfterThePatch()
    {
        var runner = Create();
        var nested = StreamRunner.Concat(Instances(10), Instances(11));
        runner.Host.WriteWords(Nested, nested);
        // The parent patches the nested buffer's second count, then calls it. Dwords: WriteData 0-4, IB 5-8.
        var progress = runner.Run(WriteData(Nested + 3 * sizeof(uint), 55), IndirectBuffer(Nested, (uint)nested.Length));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(55u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void WithBlocksOff_EveryPacketIsReadFromTheHost()
    {
        var runner = Create();
        runner.Interpreter.UsePacketBlocks = false;

        runner.Run(Instances(1), Instances(2), Instances(3));

        Assert.Empty(runner.Host.BlockReads);
        // Upstream's packet window reads the three packets from the host in one read.
        Assert.Single(runner.Host.GuestReads);
    }

    [Fact]
    public void VerifyMode_LogsAndRecoversWhenTheBufferChangedBehindTheBlock()
    {
        var runner = Create(verify: true);
        runner.Load(Instances(1), Instances(2), Instances(3));
        var packetsRun = 0;
        runner.Host.OnRunPending = () =>
        {
            // A store nobody reported: no counter moves.
            if (++packetsRun == 2)
            {
                runner.Host.WriteDword(PayloadOf(5), 42);
            }
        };
        var before = PacketBlockReads.VerifyMismatches;
        var captured = new StringWriter();
        var error = Console.Error;
        Console.SetError(captured);
        try
        {
            runner.Run();
        }
        finally
        {
            Console.SetError(error);
        }

        Assert.True(PacketBlockReads.VerifyMismatches > before);
        Assert.Contains("[PERF][VERIFY] packet-block", captured.ToString());
        // The packet is read from the host once the block is found wrong.
        Assert.Equal(42u, runner.Interpreter.InstanceCount);
    }

    // What a stream fatal prints about the memory under the walk, taken here before the second packet.
    private static string CommandMemoryBeforeSecondPacket(StreamRunner runner, Action beforeReport)
    {
        runner.Load(Instances(1), Instances(2), Instances(3));
        var packetsRun = 0;
        var report = string.Empty;
        runner.Host.OnRunPending = () =>
        {
            if (++packetsRun == 2)
            {
                beforeReport();
                report = runner.Interpreter.DescribeCommandMemory();
            }
        };
        runner.Run();
        return report;
    }

    // A store nobody reported into a later packet of the block: the report names the block the words came from, the
    // one dword that differs now, and that memory from the packet on is still a whole stream.
    [Fact]
    public void TheCommandMemoryReport_NamesTheBlockAndTheDwordsThatChangedSinceItWasRead()
    {
        var runner = Create();

        var report = CommandMemoryBeforeSecondPacket(runner, () => runner.Host.WriteDword(PayloadOf(5), 42));

        Assert.Contains($"packet=0x{PayloadOf(2):X16} words_from=block(0x{Command:X16}+6dw read ", report);
        Assert.Contains($" block_now=changed(1 of 6 dwords, 0x{PayloadOf(5):X16}..0x{PayloadOf(5):X16})", report);
        Assert.Contains(" slice_ms=", report);
        Assert.EndsWith(" live_walk=to_end(2 packets)", report);
    }

    [Fact]
    public void TheCommandMemoryReport_SaysSoWhenTheBlockStillMatchesMemory()
    {
        var report = CommandMemoryBeforeSecondPacket(Create(), () => { });

        Assert.Contains(" block_now=same", report);
        Assert.EndsWith(" live_walk=to_end(2 packets)", report);
    }

    // Memory that is no longer a packet stream from some header on (a buffer the guest is recording again, caught
    // part-way) is reported with the offset and the word found there.
    [Fact]
    public void TheCommandMemoryReport_NamesWhereMemoryStopsBeingAPacketStream()
    {
        var runner = Create();

        var report = CommandMemoryBeforeSecondPacket(runner, () => runner.Host.WriteDword(PayloadOf(4), 0x0000_0001u));

        Assert.EndsWith(" live_walk=stops@0x00004(header=0x00000001 after 1 packets)", report);
    }

    // A hole of zeros: how long it is, and that packets go on behind it.
    [Fact]
    public void TheCommandMemoryReport_SaysHowLongAHoleIsAndWhatFollowsIt()
    {
        var runner = Create();

        var report = CommandMemoryBeforeSecondPacket(runner, () =>
        {
            runner.Host.WriteDword(PayloadOf(2), 0);
            runner.Host.WriteDword(PayloadOf(3), 0);
        });

        Assert.Contains(" live_walk=stops@0x00002(header=0x00000000 after 0 packets) zeros=2dw then@0x00004=0x", report);
        Assert.EndsWith("(to_end(1 packets))", report);
    }

    // The check at submit follows a jump into the buffer it leads to, and names the hole there.
    [Fact]
    public void TheStreamCheck_FollowsJumpsAndNamesTheHole()
    {
        var runner = Create();
        const int target = 32;
        runner.Load(Instances(1),
            [PacketHeader.Make(4, PacketOpcode.IndirectBuffer), (uint)PayloadOf(target), (uint)(PayloadOf(target) >> 32), 0x0010_0000u | 6u]);
        foreach (var (word, index) in Instances(1).Concat(Instances(2)).Concat(Instances(3)).Select((word, index) => (word, index)))
        {
            runner.Host.WriteDword(PayloadOf(target + index), word);
        }

        Assert.Equal("whole(buffers=2 dwords=12)", CommandStreamCheck.Describe(runner.Host, Command, 6, submitting: true));

        runner.Host.WriteDword(PayloadOf(target + 2), 0);
        runner.Host.WriteDword(PayloadOf(target + 3), 0);

        Assert.StartsWith($"hole@0x{PayloadOf(target + 2):X16}(buffer=0x{PayloadOf(target):X16}+6dw offset=0x00002 header=0x00000000 " +
            "after 1 packets zeros=2dw then@0x00004=0x", CommandStreamCheck.Describe(runner.Host, Command, 6, submitting: false));
    }

    // The host's own read commits what the worker is recording and waits for it. Made while the guest submitted, it left the
    // worker a command buffer with an encoder open, which Metal ends the process for.
    [Fact]
    public void TheDiagnosticsAtSubmit_LeaveTheHostAlone()
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host) { ChecksAtSubmit = true, HashesAtSubmit = true };
        var words = Instances(4);
        host.WriteWords(Command, words);

        queue.EnqueueGraphics(Command, (uint)words.Length, 1, null);

        Assert.Empty(host.GuestReads);
        Assert.Equal($"whole(buffers=1 dwords={words.Length})", CommandStreamCheck.Describe(host, Command, (uint)words.Length, submitting: false));
        Assert.NotEmpty(host.GuestReads);
    }

    [Fact]
    public void TheCommandMemoryReport_SaysWhenTheZerosGoToTheEnd()
    {
        var runner = Create();

        var report = CommandMemoryBeforeSecondPacket(runner, () =>
        {
            for (var index = 2; index < 6; index++)
            {
                runner.Host.WriteDword(PayloadOf(index), 0);
            }
        });

        Assert.EndsWith(" live_walk=stops@0x00002(header=0x00000000 after 0 packets) zeros=4dw(to_end)", report);
    }

    [Fact]
    public void TheCommandMemoryReport_SaysTheWordsCameFromTheHostWithoutABlock()
    {
        var runner = new StreamRunner();
        runner.Interpreter.UsePacketBlocks = false;

        var report = CommandMemoryBeforeSecondPacket(runner, () => { });

        Assert.Contains(" words_from=host slice_ms=", report);
        Assert.EndsWith(" live_walk=to_end(2 packets)", report);
    }
}
