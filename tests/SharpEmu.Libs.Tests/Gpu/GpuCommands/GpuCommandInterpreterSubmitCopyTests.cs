// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

// A root buffer copied at submit (SubmitCapture) is walked as it was submitted, packet blocks or not: a guest that
// records into it again after submitting it changes nothing the walk reads.
public sealed class GpuCommandInterpreterSubmitCopyTests
{
    private const ulong Command = StreamRunner.CommandAddress;
    private const ulong Label = StreamRunner.LabelAddress;

    private static StreamRunner Create(bool blocks, bool serveFromCopy = true)
    {
        var host = new RecordingCommandStreamHost { SupportsCommandBlocks = blocks };
        var runner = new StreamRunner(0, host);
        runner.Interpreter.UsePacketBlocks = blocks;
        runner.Interpreter.VerifyPacketBlocks = false;
        runner.Interpreter.ServeRootFromCopy = serveFromCopy;
        return runner;
    }

    private static uint[] Instances(uint count) => StreamRunner.Packet(PacketOpcode.NumInstances, count);

    private static uint[] WriteData(ulong destination, uint value) =>
        StreamRunner.Packet(PacketOpcode.WriteData, 5u << 8, StreamRunner.Low(destination), StreamRunner.High(destination), value);

    private static uint[] WaitEqual(ulong address, uint reference) =>
        StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 0x13u, StreamRunner.Low(address), StreamRunner.High(address), reference, 0xFFFF_FFFFu, 0);

    private static ulong PayloadOf(int dwordIndex) => Command + ((ulong)dwordIndex * sizeof(uint));

    // Loads the packets and returns the copy a submit would make of them.
    private static byte[] LoadAndCopy(StreamRunner runner, params uint[][] packets)
    {
        var words = StreamRunner.Concat(packets);
        runner.Load(Command, words);
        var bytes = new byte[words.Length * sizeof(uint)];
        Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static SubmissionProgress RunCopy(StreamRunner runner, byte[] copy, bool packetsOnly = true,
        IReadOnlyDictionary<ulong, byte[]>? tables = null) =>
        runner.Interpreter.Process(runner.Commands, Command, runner.Dwords, copy, tables, packetsOnly);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARootRecordedAgainAfterSubmit_IsWalkedAsSubmitted(bool blocks)
    {
        var runner = Create(blocks);
        var copy = LoadAndCopy(runner, Instances(1), Instances(2), Instances(3));
        // The guest records something else into the buffer before the worker reaches it.
        runner.Host.WriteWords(Command, StreamRunner.Concat(Instances(7), Instances(8), Instances(0x00030000)));

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy));
        Assert.Equal(3u, runner.Interpreter.InstanceCount);
        // Nothing of the root was read from memory, by block or by packet.
        Assert.Empty(runner.Host.BlockReads);
        Assert.DoesNotContain(runner.Host.GuestReads, address => address >= Command && address < Command + (ulong)copy.Length);
    }

    // The Astro Bot case: the walk stops at an unmet wait mid-buffer, the guest (a frame boundary ahead) records the
    // buffer again, and the wait is released. The rest of the buffer is walked as submitted.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARootRecordedAgainWhileTheWalkWaits_IsWalkedAsSubmitted(bool blocks)
    {
        var runner = Create(blocks);
        // Dwords: Instances 0-1, Wait 2-8, Instances 9-10.
        var copy = LoadAndCopy(runner, Instances(1), WaitEqual(Label, 1), Instances(5));
        Assert.Equal(SubmissionProgress.Blocked, RunCopy(runner, copy));
        Assert.Equal(1u, runner.Interpreter.InstanceCount);

        runner.Host.WriteDword(PayloadOf(9), 0xC0032500u);
        runner.Host.WriteDword(PayloadOf(10), 0x00000280u);
        runner.Host.WriteDword(Label, 1);

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy));
        Assert.Equal(5u, runner.Interpreter.InstanceCount);
        Assert.Empty(runner.Host.BlockReads);
    }

    // SHARPEMU_GPU_SUBMIT_CAPTURE=0: blocks read the root from memory, as before the copy was served.
    [Fact]
    public void WithServingFromTheCopyOff_BlocksReadTheRootFromMemory()
    {
        var runner = Create(blocks: true, serveFromCopy: false);
        var copy = LoadAndCopy(runner, Instances(1), Instances(2), Instances(3));
        runner.Host.WriteDword(PayloadOf(5), 9);

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy));
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
        Assert.NotEmpty(runner.Host.BlockReads);
    }

    // The copy's meaning without blocks (TryReadCommand) is kept with blocks: a command-processor write into a later
    // packet of the copied root is not seen. Memory holds the write.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACommandProcessorWriteIntoTheCopiedRoot_IsNotSeenWithOrWithoutBlocks(bool blocks)
    {
        var runner = Create(blocks);
        // Dwords: Instances 0-1, WriteData 2-6, Instances 7-8. The write patches the count at 8.
        var copy = LoadAndCopy(runner, Instances(1), WriteData(PayloadOf(8), 77), Instances(5));

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy));
        Assert.Equal(5u, runner.Interpreter.InstanceCount);
        Assert.Equal(77u, runner.Host.ReadDword(PayloadOf(8)));
    }

    // An indirect buffer the root calls is not part of the copy: it is read from memory as it is when it runs.
    [Fact]
    public void AnIndirectBufferOfACopiedRoot_IsReadFromMemoryWithBlocks()
    {
        var runner = Create(blocks: true);
        var nested = StreamRunner.DataAddress;
        runner.Host.WriteWords(nested, Instances(3));
        var copy = LoadAndCopy(runner, StreamRunner.Packet(PacketOpcode.IndirectBuffer,
            StreamRunner.Low(nested), StreamRunner.High(nested) & 0xFFFF, 2));
        runner.Host.WriteWords(nested, Instances(9));

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy));
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    // A full in-process capture (tables too) keeps its table rule with blocks: the embedded table as submitted,
    // unless the GPU may have written it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFullCaptureWithBlocks_KeepsItsEmbeddedRegisterTableUnlessGpuProduced(bool gpuProduced)
    {
        var runner = Create(blocks: true);
        var table = Command + 8;
        var copy = LoadAndCopy(runner,
            [PacketHeader.Make(4, PacketOpcode.Nop), 0, 0x10, 7],
            StreamRunner.Packet(PacketOpcode.SetShaderRegisterIndirect, StreamRunner.Low(table), StreamRunner.High(table), 0, 1));
        runner.Host.WriteWords(Command, new uint[copy.Length / sizeof(uint)]);
        runner.Host.GpuWrittenCommandData = (_, _) => gpuProduced;
        if (gpuProduced)
            runner.Host.PendingGpuValues[table] = (11UL << 32) | 0x10;

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy, packetsOnly: false));
        Assert.Equal(gpuProduced ? 11u : 7u, runner.Interpreter.Registers.Shader[0x10]);
    }

    // The split's copy holds packet words only: a register table, embedded in the root or not, is read from memory as
    // it was before the copy crossed, and the host is not asked whether the GPU wrote it.
    [Fact]
    public void APacketsOnlyCopy_ReadsRegisterTablesFromMemory()
    {
        var runner = Create(blocks: true);
        var table = Command + 8;
        var copy = LoadAndCopy(runner,
            [PacketHeader.Make(4, PacketOpcode.Nop), 0, 0x10, 7],
            StreamRunner.Packet(PacketOpcode.SetShaderRegisterIndirect, StreamRunner.Low(table), StreamRunner.High(table), 0, 1));
        runner.Host.WriteDword(table + 4, 13);
        var asked = 0;
        runner.Host.GpuWrittenCommandData = (_, _) => { asked++; return true; };

        Assert.Equal(SubmissionProgress.Complete, RunCopy(runner, copy, packetsOnly: true));
        Assert.Equal(13u, runner.Interpreter.Registers.Shader[0x10]);
        Assert.Equal(0, asked);
    }

    [Fact]
    public void TheCommandMemoryReport_SaysTheWordsCameFromTheSubmitCopyAndWhatMemoryHoldsNow()
    {
        var runner = Create(blocks: true);
        var copy = LoadAndCopy(runner, Instances(1), Instances(2), Instances(3));
        runner.Host.WriteDword(PayloadOf(3), 42);
        var packetsRun = 0;
        var report = string.Empty;
        runner.Host.OnRunPending = () =>
        {
            if (++packetsRun == 2)
                report = runner.Interpreter.DescribeCommandMemory();
        };

        RunCopy(runner, copy);

        Assert.Contains($"packet=0x{PayloadOf(2):X16} words_from=submit_copy(0x{Command:X16}+6dw)", report);
        Assert.Contains($" memory_now=changed(1 of 4 dwords, first 0x{PayloadOf(3):X16})", report);
    }
}
