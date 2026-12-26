// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

public sealed class GpuCommandInterpreterLoopTests
{
    private const uint Nop = PacketOpcode.Nop;
    private const ulong Command = StreamRunner.CommandAddress;
    private const ulong Label = StreamRunner.LabelAddress;
    private const ulong Nested = StreamRunner.DataAddress;

    private static uint[] CreateInstanceCountPacket(uint count) => StreamRunner.Packet(PacketOpcode.NumInstances, count);

    private static uint[] IndirectBuffer(ulong address, uint dwords, bool chain = false) =>
        StreamRunner.Packet(PacketOpcode.IndirectBuffer, StreamRunner.Low(address), StreamRunner.High(address) & 0xFFFF, dwords | (chain ? 1u << 20 : 0));

    private static uint[] Rewind(bool valid) => StreamRunner.Packet(PacketOpcode.Rewind, valid ? 0x8000_0000u : 0);

    private static uint[] WaitEqual(ulong address, uint reference) =>
        StreamRunner.Packet(PacketOpcode.WaitRegisterMemory, 0x13u, StreamRunner.Low(address), StreamRunner.High(address), reference, 0xFFFF_FFFFu, 0);

    private static uint[] WriteData(ulong destination, params uint[] values)
    {
        var payload = new uint[3 + values.Length];
        payload[0] = 5u << 8;
        payload[1] = StreamRunner.Low(destination);
        payload[2] = StreamRunner.High(destination);
        values.CopyTo(payload, 3);
        return StreamRunner.Packet(PacketOpcode.WriteData, payload);
    }

    [Fact]
    public void FillerAndPredicatedPackets_AreSkipped()
    {
        var runner = new StreamRunner();
        var predicated = CreateInstanceCountPacket(7);
        predicated[0] |= 1u;
        runner.Host.WriteQword(Label, 1);
        var predication = StreamRunner.Packet(PacketOpcode.SetPredication, StreamRunner.Low(Label), StreamRunner.High(Label) | (3u << 16), 0);

        var progress = runner.Run(new[] { PacketHeader.FillerHeader }, predication, predicated, CreateInstanceCountPacket(9));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void UnknownOpcode_IsFatalWithTheOffsetAndHeader()
    {
        var runner = new StreamRunner();

        var fatal = runner.RunExpectingFatal(CreateInstanceCountPacket(2), StreamRunner.Packet(0x41, 0));

        Assert.Contains("opcode=0x41", fatal.Message);
        Assert.Contains("offset=0x00002", fatal.Message);
    }

    [Fact]
    public void StrictHeaders_RejectANonType3HeaderAtTheFirstBadDword()
    {
        var runner = new StreamRunner();
        runner.Interpreter.StrictHeaders = true;

        var fatal = runner.RunExpectingFatal(CreateInstanceCountPacket(2), new uint[] { 0x0000_0041u, 0 });

        Assert.Contains("not type 3", fatal.Message);
        Assert.Contains("offset=0x00002", fatal.Message);
    }

    [Fact]
    public void StrictHeaders_StillAcceptTheFillerHeaderAndType3Packets()
    {
        var runner = new StreamRunner();
        runner.Interpreter.StrictHeaders = true;

        var progress = runner.Run(new[] { PacketHeader.FillerHeader }, CreateInstanceCountPacket(9));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void UnknownEventType_IsStillFatal()
    {
        var runner = new StreamRunner();

        var fatal = runner.RunExpectingFatal(StreamRunner.Packet(PacketOpcode.EventWrite, 1u));

        Assert.Contains("The event type is unknown: type=0x00000001 index=0x00000000", fatal.Message);
    }

    // A handler that reports a fixed size for the variant it knows must not be
    // able to leave the cursor inside the packet body it did not finish. The
    // register-NOP offsets return two dwords whatever the header declares, so a
    // longer encoding of the same packet used to resume on an operand and read
    // it as the next header.
    [Theory]
    [InlineData(PacketOpcode.SetContextRegister, RegisterBankLayout.ContextNop)]
    [InlineData(PacketOpcode.SetShaderRegister, RegisterBankLayout.ShaderRegisterNop)]
    public void AHandlerThatUnderReportsItsPacketStillAdvancesPastIt(uint opcode, uint nopOffset)
    {
        var runner = new StreamRunner();

        // Five dwords: the header, the NOP register offset and three operands
        // the handler never looks at.
        var longNop = StreamRunner.Packet(opcode, nopOffset, 0x11111111u, 0x22222222u, 0x33333333u);
        Assert.Equal(5u, PacketHeader.Length(longNop[0]));

        var progress = runner.Run(longNop, CreateInstanceCountPacket(9));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void AnUnderReportedPacketInsideAnIndirectBufferDoesNotDeriveTheNextHeaderFromItsBody()
    {
        // The same misalignment one level down: the nested buffer has to end on
        // its own boundary so the parent resumes at the packet after the call.
        var runner = new StreamRunner();
        runner.Load(Nested, StreamRunner.Concat(
            StreamRunner.Packet(PacketOpcode.SetContextRegister, RegisterBankLayout.ContextNop, 0xC0031500u, 1u),
            CreateInstanceCountPacket(4)));

        var progress = runner.Run(IndirectBuffer(Nested, 6), CreateInstanceCountPacket(9));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    // COND_EXEC is the one packet that reports more dwords than its own header
    // declares, because it skips the packets it covers. The clamp must leave it
    // alone.
    [Fact]
    public void ConditionalExecuteStillSkipsThePacketsItCovers()
    {
        var runner = new StreamRunner();
        runner.Host.WriteQword(Label, 0);
        var condition = StreamRunner.Packet(
            PacketOpcode.ConditionalExecute,
            StreamRunner.Low(Label),
            StreamRunner.High(Label),
            0,
            2u);

        var progress = runner.Run(condition, CreateInstanceCountPacket(3), CreateInstanceCountPacket(9));

        Assert.Equal(SubmissionProgress.Complete, progress);
        // The skipped packet never set 3, so the last packet's value is what stands.
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void PacketLongerThanTheBuffer_IsFatal()
    {
        var runner = new StreamRunner();
        runner.Load(Command, new[] { PacketHeader.Make(4, PacketOpcode.NumInstances), 1u });

        var fatal = Assert.Throws<CommandStreamFatalException>(() => runner.Run());

        Assert.Contains("length=4 remaining=2", fatal.Message);
    }

    [Fact]
    public void NestedIndirectBuffer_RunsBeforeTheParentContinues()
    {
        var runner = new StreamRunner();
        runner.Load(Nested, CreateInstanceCountPacket(5));

        var progress = runner.Run(CreateInstanceCountPacket(2), IndirectBuffer(Nested, 2), CreateInstanceCountPacket(3));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(3u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void ChainedIndirectBuffer_ReplacesTheParent()
    {
        var runner = new StreamRunner();
        runner.Load(Nested, CreateInstanceCountPacket(5));

        var progress = runner.Run(CreateInstanceCountPacket(2), IndirectBuffer(Nested, 2, chain: true), CreateInstanceCountPacket(3));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(5u, runner.Interpreter.InstanceCount);
    }

    // A GPU pass earlier in the stream can build the buffer a packet calls or chains to (a dispatch
    // list): the list holds padding until that work ran. The submitted buffer is the guest's own.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CalledBuffer_IsReadBehindTheWorkBeforeTheCall(bool chain)
    {
        var runner = new StreamRunner();
        runner.Load(Nested, [0x80000000, 0x80000000]);
        runner.Host.BeforeOperandRead = address =>
        {
            if (address == Nested) runner.Load(Nested, CreateInstanceCountPacket(5));
        };

        var progress = runner.Run(CreateInstanceCountPacket(2), IndirectBuffer(Nested, 2, chain));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(5u, runner.Interpreter.InstanceCount);
        Assert.DoesNotContain(Command, runner.Host.OperandReads);
    }

    // The command processor fetches a called buffer ahead of the work before it: a call reads behind
    // that work again only once a packet orders it (here PFP_SYNC_ME), not after state and draws.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CallsReadBehindEarlierWorkAgainOnlyAfterAnOrderingPacket(bool ordered)
    {
        var runner = new StreamRunner();
        var second = Nested + 0x100;
        runner.Load(Nested, CreateInstanceCountPacket(5));
        runner.Host.WriteWords(second, CreateInstanceCountPacket(6));
        var between = ordered ? StreamRunner.Packet(PacketOpcode.PfpSyncMe, 0) : CreateInstanceCountPacket(3);

        var progress = runner.Run(IndirectBuffer(Nested, 2), between, IndirectBuffer(second, 2));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(6u, runner.Interpreter.InstanceCount);
        Assert.Equal(ordered ? [Nested, second] : [Nested], runner.Host.OperandReads);
    }

    // The engine each packet names, in its own form and as the library wraps it: a wait's operation, an acquire's top bit (clear
    // for the parser), a write's or copy's top bits, a DMA's lowest.
    [Theory]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.PfpSyncMe, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.WaitRegisterMemory, 0u, 0x13u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.WaitRegisterMemory, 0u, 0x113u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.WaitRegisterMemory64, 0u, 0x13u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.WaitRegisterMemory64, 0u, 0x113u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.Nop, PacketCustomCode.WaitMemory32, 0x1000u, 0u, ~0u, 0x13u, 0x113u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.Nop, PacketCustomCode.WaitMemory32, 0x1000u, 0u, ~0u, 0x113u, 0x13u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.Nop, PacketCustomCode.WaitMemory32, 0x1000u, 0u, ~0u, 0x113u, 0x13u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.Nop, PacketCustomCode.WaitMemory32, 0x1000u, 0u, ~0u, 0x13u, 0x113u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.Nop, PacketCustomCode.WaitMemory64, 0x1000u, 0u, ~0u, ~0u, 1u, 0u, 0x13u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.Nop, PacketCustomCode.WaitMemory64, 0x1000u, 0u, ~0u, ~0u, 1u, 0u, 0x113u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.AcquireMemory, 0u, 0x8000_0000u, 0u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.AcquireMemory, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.Nop, PacketCustomCode.AcquireMemory, 0x8000_0000u, 0u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.Nop, PacketCustomCode.AcquireMemory, 0u, 0u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.EventWrite, 0u, 0x407u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.WriteData, 0u, 0x500u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.WriteData, 0u, 0x4000_0500u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.Nop, PacketCustomCode.WriteData, 0x4u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.Nop, PacketCustomCode.WriteData, 0x5u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.MicroEngine, PacketOpcode.DmaData, 0u, 0x6000_0000u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.DmaData, 0u, 0x6000_0001u, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.ConditionalExecute, 0u, 0u, 0u, 0u, 0u)]
    [InlineData((byte)CallReadOrder.Parser, PacketOpcode.Nop, PacketCustomCode.WaitFlipDone, 0u, 0u)]
    [InlineData((byte)CallReadOrder.None, PacketOpcode.DispatchDirect, 0u, 1u, 1u, 1u, 0x41u)]
    [InlineData((byte)CallReadOrder.None, PacketOpcode.Nop, PacketCustomCode.ReleaseMemory, 0u, 0u)]
    public void ACallIsOrderedByTheEngineThePacketHolds(byte order, uint opcode, uint customCode, params uint[] payload)
    {
        var header = PacketHeader.Make((uint)payload.Length + 1, opcode, customCode);
        Assert.Equal((CallReadOrder)order, GpuCommandInterpreter.CallReadOrderOf(opcode, header, payload).Order);
    }

    // With =parser, a call behind a packet that holds the micro engine alone is fetched as the parser would: at once. One that
    // holds the parser still counts for the next call, whatever was called in between. A compute queue has one engine.
    [Theory]
    [InlineData(GpuCommandInterpreter.CallReadBehindAny, 0, false)]
    [InlineData(GpuCommandInterpreter.CallReadBehindVerify, 0, false)]
    [InlineData(GpuCommandInterpreter.CallReadBehindParser, 0, true)]
    [InlineData(GpuCommandInterpreter.CallReadBehindParser, 1, false)]
    public void ACallBehindAPacketThatHoldsTheMicroEngineIsReadAtOnceByTheParserRule(int rule, int queue, bool atOnce)
    {
        var runner = new StreamRunner(queue);
        runner.Interpreter.CallReadBehindForTest = rule;
        ulong Buffer(uint index) => Nested + 0x1000 + (index * 0x100);
        for (var index = 0u; index < 5; index++) runner.Host.WriteWords(Buffer(index), CreateInstanceCountPacket(index + 1));
        var flush = StreamRunner.Packet(PacketOpcode.EventWrite, 0x407);
        var sync = StreamRunner.Packet(PacketOpcode.PfpSyncMe, 0);

        // The first call of a queue is behind whatever ran before it.
        Assert.Equal(SubmissionProgress.Complete, runner.Run(IndirectBuffer(Buffer(0), 2), flush, IndirectBuffer(Buffer(1), 2),
            IndirectBuffer(Buffer(2), 2), sync, flush, IndirectBuffer(Buffer(3), 2), IndirectBuffer(Buffer(4), 2)));

        Assert.Equal(5u, runner.Interpreter.InstanceCount);
        Assert.Equal(atOnce ? [Buffer(0), Buffer(3)] : [Buffer(0), Buffer(1), Buffer(3)], runner.Host.OperandReads);
    }

    // =verify waits as =any does, and says when the work before a call wrote the buffer though nothing held the parser.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void VerifyComparesACallNothingHoldsTheParserFor(bool written)
    {
        var runner = new StreamRunner();
        runner.Interpreter.CallReadBehindForTest = GpuCommandInterpreter.CallReadBehindVerify;
        var second = Nested + 0x100;
        runner.Load(Nested, CreateInstanceCountPacket(5));
        runner.Host.WriteWords(second, CreateInstanceCountPacket(6));
        runner.Host.BeforeOperandRead = address =>
        {
            if (written && address == second) runner.Host.WriteWords(second, CreateInstanceCountPacket(7));
        };

        Assert.Equal(SubmissionProgress.Complete, runner.Run(
            IndirectBuffer(Nested, 2), StreamRunner.Packet(PacketOpcode.EventWrite, 0x407), IndirectBuffer(second, 2)));
        Assert.Equal(written ? 7u : 6u, runner.Interpreter.InstanceCount);
        Assert.Equal((1, written ? 1 : 0), runner.Interpreter.CallsCompared);
    }

    // The host is told the whole buffer a call executes, not only what one read of it may bring in: the host decides from that
    // range which of the work it holds may have written it. A call nothing orders asks for nothing, as before.
    [Fact]
    public void ACallNamesTheWholeBufferItReadsBehindEarlierWork()
    {
        var runner = new StreamRunner();
        ulong Buffer(uint index) => Nested + 0x1000 + (index * 0x100);
        for (var index = 0u; index < 3; index++)
        {
            runner.Host.WriteWords(Buffer(index), CreateInstanceCountPacket(index + 1));
        }

        var sync = StreamRunner.Packet(PacketOpcode.PfpSyncMe, 0);
        var work = StreamRunner.Packet(PacketOpcode.DispatchDirect, 1, 1, 1, 0x41);
        Assert.Equal(SubmissionProgress.Complete, runner.Run(
            work, sync, work, IndirectBuffer(Buffer(0), 2), work, IndirectBuffer(Buffer(1), 2), sync, IndirectBuffer(Buffer(2), 2)));
        Assert.Equal(3u, runner.Interpreter.InstanceCount);
        Assert.Equal([(Buffer(0), 8UL), (Buffer(2), 8UL)], runner.Host.CalledBuffers);
        Assert.Equal([Buffer(0), Buffer(2)], runner.Host.OperandReads);
    }

    // A release signals once the work before it is done and a rewind waits for the CPU; the command
    // processor waits for neither, so the next call stays unordered. A wait, a cache acquire or a
    // partial flush orders it.
    [Theory]
    [InlineData(PacketOpcode.Nop, PacketCustomCode.ReleaseMemory, true)]
    [InlineData(PacketOpcode.Nop, PacketCustomCode.DrawIndexAuto, true)]
    [InlineData(PacketOpcode.ReleaseMemory, 0u, true)]
    [InlineData(PacketOpcode.EventWriteEndOfPipe, 0u, true)]
    [InlineData(PacketOpcode.DrawIndexAuto, 0u, true)]
    [InlineData(PacketOpcode.Rewind, 0u, true)]
    [InlineData(PacketOpcode.Nop, PacketCustomCode.WaitMemory32, false)]
    [InlineData(PacketOpcode.Nop, PacketCustomCode.AcquireMemory, false)]
    [InlineData(PacketOpcode.WaitRegisterMemory, 0u, false)]
    [InlineData(PacketOpcode.AcquireMemory, 0u, false)]
    [InlineData(PacketOpcode.EventWrite, 0u, false)]
    [InlineData(PacketOpcode.PfpSyncMe, 0u, false)]
    [InlineData(PacketOpcode.WriteData, 0u, false)]
    [InlineData(PacketOpcode.DmaData, 0u, false)]
    public void OnlyPacketsThatMakeTheCommandProcessorWaitOrderACall(uint opcode, uint customCode, bool unordered)
    {
        Assert.Equal(unordered, GpuCommandInterpreter.LeavesCallReadUnordered(opcode, PacketHeader.Make(3, opcode, customCode)));
    }

    // The read behind the work before a call or chain names the whole called buffer, and so does the first read of its
    // packets, so a host that must wait for that work brings the buffer in at once instead of waiting again per read.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CalledBuffer_ReadsNameTheRestOfTheBuffer(bool chain)
    {
        var runner = new StreamRunner();
        // Longer than one packet window, so the window read names more than it reads.
        var filler = Enumerable.Repeat(PacketHeader.FillerHeader, 300).ToArray();
        var nested = StreamRunner.Concat(CreateInstanceCountPacket(5), filler, CreateInstanceCountPacket(6));
        runner.Load(Nested, nested);

        var progress = runner.Run(CreateInstanceCountPacket(2), IndirectBuffer(Nested, (uint)nested.Length, chain), CreateInstanceCountPacket(7));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal(chain ? 6u : 7u, runner.Interpreter.InstanceCount);
        var bytes = (ulong)nested.Length * sizeof(uint);
        Assert.Contains((Nested, sizeof(uint), bytes, true), runner.Host.CommandSpanReads);
        Assert.Contains(runner.Host.CommandSpanReads, read => !read.Operand && read.Address == Nested && read.Span == bytes);
        Assert.Contains(Nested, runner.Host.OperandReads);
    }

    [Fact]
    public void IndirectBufferPaddingAndRingChunkAdvance()
    {
        var runner = new StreamRunner();
        var chunkBase = RecordingCommandStreamHost.MemoryBase + 0x2_0000;
        var nextChunk = chunkBase + GpuCommandInterpreter.RingChunkBytes;
        runner.Host.WriteWords(chunkBase, StreamRunner.Concat(CreateInstanceCountPacket(4), IndirectBuffer(1, 0)));
        runner.Host.WriteWords(nextChunk, CreateInstanceCountPacket(6));

        // Padding is ignored; the chain enters the ring; the sentinel advances to the next chunk.
        var progress = runner.Run(IndirectBuffer(0, 0), IndirectBuffer(chunkBase, 6, chain: true));

        Assert.Equal(SubmissionProgress.Blocked, progress);
        Assert.Equal(6u, runner.Interpreter.InstanceCount);

        // The next word of the ring is still unwritten: the stream parks until the guest appends.
        runner.Host.WriteWords(nextChunk + 8, CreateInstanceCountPacket(8));
        Assert.Equal(SubmissionProgress.Blocked, runner.Run());
        Assert.Equal(8u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void SuspensionInsideANestedBuffer_ResumesAtTheSameCursor()
    {
        var runner = new StreamRunner();
        runner.Host.WriteDword(Label, 0);
        runner.Host.WriteWords(Nested, StreamRunner.Concat(WaitEqual(Label, 1), CreateInstanceCountPacket(5)));

        Assert.Equal(SubmissionProgress.Blocked, runner.Run(CreateInstanceCountPacket(2), IndirectBuffer(Nested, 9), CreateInstanceCountPacket(3)));
        Assert.Equal(2u, runner.Interpreter.InstanceCount);

        runner.Host.WriteDword(Label, 1);
        Assert.Equal(SubmissionProgress.Complete, runner.Run());
        Assert.Equal(3u, runner.Interpreter.InstanceCount);
    }

    // A branch with a predicate (label 5 compared with 5) runs then when the compare holds, and else (if-then-else, mode 2)
    // or nothing (if-then, mode 1) when it fails. One without a predicate (mode 0, the "always" function 0 or no compare
    // address) runs then and reads no memory, not even an unmapped compare address. The stream continues after the branch,
    // and a branch that ends its buffer runs then too.
    [Theory]
    [InlineData(2u, 3u, Label, 11u)]
    [InlineData(2u, 4u, Label, 22u)]
    [InlineData(1u, 3u, Label, 11u)]
    [InlineData(1u, 4u, Label, 7u)]
    [InlineData(0u, 3u, 0ul, 11u)]
    [InlineData(2u, 0u, 0ul, 11u)]
    [InlineData(1u, 0u, 0xDEAD_0000ul, 11u)]
    public void BranchPacket_TakesThenOrElse(uint mode, uint function, ulong compare, uint expected)
    {
        var runner = new StreamRunner();
        var thenBuffer = Nested;
        var elseBuffer = Nested + 0x100;
        runner.Host.WriteWords(thenBuffer, CreateInstanceCountPacket(11));
        runner.Host.WriteWords(elseBuffer, CreateInstanceCountPacket(22));
        runner.Host.WriteQword(Label, 5);
        var branch = StreamRunner.Packet(
            PacketOpcode.IndirectBuffer,
            mode | (function << 8),
            StreamRunner.Low(compare), StreamRunner.High(compare),
            0xFFFF_FFFFu, 0xFFFF_FFFFu,
            5, 0,
            StreamRunner.Low(thenBuffer), StreamRunner.High(thenBuffer), 2,
            StreamRunner.Low(elseBuffer), StreamRunner.High(elseBuffer), 2);

        runner.Run(CreateInstanceCountPacket(7), branch, WriteData(Label + 0x40, 1));
        Assert.Equal(expected, runner.Interpreter.InstanceCount);
        Assert.Equal(1u, runner.Host.ReadDword(Label + 0x40));
        Assert.Equal(compare == Label, runner.Host.OperandReads.Contains(compare));

        runner.Run(CreateInstanceCountPacket(7), branch);
        Assert.Equal(expected, runner.Interpreter.InstanceCount);
    }

    // A type-3 NOP whose count field is all ones (0xFFFF1000, a one-dword NOP) is one dword: the packet right after it runs,
    // and one that ends the buffer ends the stream.
    [Fact]
    public void HeaderOnlyNop_IsOneDword()
    {
        var runner = new StreamRunner();
        Assert.Equal(SubmissionProgress.Complete,
            runner.Run([PacketHeader.HeaderOnlyNop], WriteData(Label, 17), [PacketHeader.HeaderOnlyNop]));
        Assert.Equal(17u, runner.Host.ReadDword(Label));
    }

    [Fact]
    public void ContextState_PushPopAndDoublePush()
    {
        var runner = new StreamRunner();
        var setTargetMask = StreamRunner.Packet(PacketOpcode.SetContextRegister, 0x8E, 0xF);
        uint[] State(uint operation) => StreamRunner.CustomPacket(Nop, PacketCustomCode.ContextState, operation, 0);

        runner.Run(setTargetMask, State(1), StreamRunner.Packet(PacketOpcode.SetContextRegister, 0x8E, 0x1), State(2));
        Assert.Equal(0xFu, runner.Interpreter.TypedRegisters.Context.RenderTargetMask);

        runner.Run(State(3));
        Assert.Equal(0u, runner.Interpreter.TypedRegisters.Context.RenderTargetMask);
        Assert.True(runner.Interpreter.TypedRegisters.ContextPushed);

        var fatal = runner.RunExpectingFatal(State(1));
        Assert.Contains("already pushed", fatal.Message);
    }

    [Fact]
    public void ConstantRam_WritesDumpsAndBounds()
    {
        var runner = new StreamRunner();
        var write = StreamRunner.Packet(PacketOpcode.WriteConstantRam, 0x10, 0xAAAA_0001, 0xAAAA_0002);
        var dump = StreamRunner.Packet(PacketOpcode.DumpConstantRam, 0x10, 2, StreamRunner.Low(Label), StreamRunner.High(Label));

        runner.Run(write, dump);

        Assert.Equal(0xAAAA_0001u, runner.Host.ReadDword(Label));
        Assert.Equal(0xAAAA_0002u, runner.Host.ReadDword(Label + 4));
        Assert.Contains("out of range", runner.RunExpectingFatal(StreamRunner.Packet(PacketOpcode.WriteConstantRam, 0xC000, 1)).Message);
    }

    [Fact]
    public void Reset_ClearsBanksButKeepsInstancesAndIndexBase()
    {
        var runner = new StreamRunner();
        runner.Run(
            CreateInstanceCountPacket(4),
            StreamRunner.Packet(PacketOpcode.IndexBase, 0x1234, 0),
            StreamRunner.Packet(PacketOpcode.SetShaderRegister, 0x10, 1),
            StreamRunner.Packet(PacketOpcode.WriteConstantRam, 0, 9));

        runner.Interpreter.Reset();

        Assert.Empty(runner.Interpreter.Registers.Shader);
        Assert.Equal(0u, runner.Interpreter.ConstantRam[0]);
        Assert.Equal(4u, runner.Interpreter.InstanceCount);
        Assert.Equal(0x1234UL, runner.Interpreter.IndexBaseAddress);

        runner.Run(StreamRunner.CustomPacket(Nop, PacketCustomCode.DrawReset, 0));
        Assert.Equal(1u, runner.Interpreter.InstanceCount);
        Assert.Equal(0UL, runner.Interpreter.IndexBaseAddress);
        Assert.Contains("queue_reset 0", runner.Host.Calls);
    }

    [Fact]
    public void NestedBuffer_PatchingTheParentsNextPacket_IsSeen()
    {
        var runner = new StreamRunner();
        var patched = CreateInstanceCountPacket(30);
        var parentPacketAddress = Command + 4 * 4;
        runner.Host.WriteWords(Nested, WriteData(parentPacketAddress + 4, 31));

        runner.Run(IndirectBuffer(Nested, 5), patched);

        Assert.Equal(31u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void DmaFillOverCommandsAhead_IsSeen()
    {
        var runner = new StreamRunner();
        var target = Command + (8 * 4);
        var fill = StreamRunner.Packet(PacketOpcode.DmaData, 2u << 29, 17, 0, StreamRunner.Low(target), StreamRunner.High(target), 4);

        runner.Run(fill, CreateInstanceCountPacket(1));

        Assert.Equal(17u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void PacketPatchedWhileSuspended_IsReadOnResume()
    {
        var runner = new StreamRunner();

        Assert.Equal(SubmissionProgress.Blocked, runner.Run(Rewind(false), CreateInstanceCountPacket(3)));
        Assert.Equal(1u, runner.Interpreter.InstanceCount);

        runner.Host.WriteDword(Command + 4, 0x8000_0000u);
        runner.Host.WriteDword(Command + 12, 4);
        Assert.Equal(SubmissionProgress.Complete, runner.Run());
        Assert.Equal(4u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void EveryGuestRead_GoesThroughTheHost()
    {
        var runner = new StreamRunner();
        runner.Host.WriteDword(Label, 1);

        runner.Run(WaitEqual(Label, 1));

        Assert.Contains(Command, runner.Host.GuestReads);
        Assert.Contains(Label, runner.Host.GuestReads);
    }

    [Fact]
    public void PendingCommands_RunBeforeEveryPacket()
    {
        var runner = new StreamRunner();
        var ran = new List<uint>();
        runner.Host.PendingCommands.Enqueue(() => ran.Add(runner.Interpreter.InstanceCount));

        runner.Run(CreateInstanceCountPacket(2), CreateInstanceCountPacket(3));

        Assert.Equal(new uint[] { 1 }, ran);
        Assert.Equal(3, runner.Host.PendingCommandRuns);
    }

    [Fact]
    public void SequentialChains_DoNotConsumeNestingDepth()
    {
        var runner = new StreamRunner();
        const int chains = 100;
        for (var index = 0; index < chains; index++)
        {
            var buffer = Nested + ((ulong)index * 0x40);
            var next = buffer + 0x40;
            var words = index == chains - 1
                ? CreateInstanceCountPacket((uint)index + 1)
                : StreamRunner.Concat(CreateInstanceCountPacket((uint)index + 1), IndirectBuffer(next, index == chains - 2 ? 2u : 6u, chain: true));
            runner.Host.WriteWords(buffer, words);
        }

        var progress = runner.Run(IndirectBuffer(Nested, 6, chain: true));

        Assert.Equal(SubmissionProgress.Complete, progress);
        Assert.Equal((uint)chains, runner.Interpreter.InstanceCount);
        Assert.Equal(0, runner.Commands.Depth);
    }

    [Fact]
    public void WriteDataPatchingALaterPacketOfTheSameBuffer_IsSeen()
    {
        var runner = new StreamRunner();
        var later = Command + (7 * 4);

        runner.Run(WriteData(later + 4, 41), CreateInstanceCountPacket(2), CreateInstanceCountPacket(40));

        Assert.Equal(41u, runner.Interpreter.InstanceCount);
        Assert.Equal(1, runner.Host.GuestReads.Count(address => address == Command));
    }

    [Fact]
    public void RegisterAndDrawPackets_ShareOneReadOfTheirWindow()
    {
        var runner = new StreamRunner();

        runner.Run(
            CreateInstanceCountPacket(2),
            StreamRunner.Packet(PacketOpcode.SetShaderRegister, 0x10, 0xAA, 0xBB),
            StreamRunner.Packet(PacketOpcode.DrawIndexAuto, 3, 0),
            CreateInstanceCountPacket(5));

        Assert.Equal(new[] { Command }, runner.Host.GuestReads);
        Assert.Equal(2u, Assert.Single(runner.Host.AutoDraws).InstanceCount);
        Assert.Equal(5u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void PacketsAcrossWindowAndPageEdges_RunInOrder()
    {
        var runner = new StreamRunner();
        var packets = new List<uint[]> { new[] { PacketHeader.FillerHeader } };
        for (var draw = 0u; draw < 250; draw++)
        {
            packets.Add(CreateInstanceCountPacket(draw + 1));
            packets.Add(StreamRunner.Packet(PacketOpcode.DrawIndexAuto, draw, 0));
        }

        var longValues = Enumerable.Range(0, 300).Select(static value => (uint)value + 0x100).ToArray();
        packets.Add(StreamRunner.Packet(Nop, longValues));
        packets.Add(StreamRunner.Packet(PacketOpcode.SetShaderRegister, 0x10, 0xAB));
        packets.Add(CreateInstanceCountPacket(77));

        Assert.Equal(SubmissionProgress.Complete, runner.Run(packets.ToArray()));

        Assert.Equal(250, runner.Host.AutoDraws.Count);
        for (var draw = 0; draw < 250; draw++)
        {
            Assert.Equal((uint)draw, runner.Host.AutoDraws[draw].VertexCount);
            Assert.Equal((uint)draw + 1, runner.Host.AutoDraws[draw].InstanceCount);
        }

        Assert.Equal(0xABu, runner.Interpreter.Registers.Shader[0x10]);
        Assert.Equal(77u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void CpuWriteAheadOfASuspendedWait_IsReadOnResume()
    {
        var runner = new StreamRunner();
        runner.Host.WriteDword(Label, 0);

        Assert.Equal(SubmissionProgress.Blocked, runner.Run(WaitEqual(Label, 1), CreateInstanceCountPacket(3)));

        runner.Host.WriteDword(Command + (7 * 4) + 4, 9);
        runner.Host.WriteDword(Label, 1);
        Assert.Equal(SubmissionProgress.Complete, runner.Run());
        Assert.Equal(9u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void RingChunkAppendAfterTheHeader_IsReadWithThePacket()
    {
        var runner = new StreamRunner();
        var chunkBase = RecordingCommandStreamHost.MemoryBase + 0x2_0000;
        var nextChunk = chunkBase + GpuCommandInterpreter.RingChunkBytes;
        runner.Host.WriteWords(chunkBase, StreamRunner.Concat(CreateInstanceCountPacket(4), IndirectBuffer(1, 0)));
        runner.Host.WriteWords(nextChunk, StreamRunner.Concat(CreateInstanceCountPacket(6), new[] { PacketHeader.Make(2, PacketOpcode.NumInstances) }));
        runner.Host.BeforeGuestRead = address =>
        {
            if (address == nextChunk + 12)
            {
                runner.Host.WriteDword(nextChunk + 12, 11);
            }
        };

        Assert.Equal(SubmissionProgress.Blocked, runner.Run(IndirectBuffer(chunkBase, 6, chain: true)));

        Assert.Equal(11u, runner.Interpreter.InstanceCount);
    }

    [Fact]
    public void LoweredCommandSignal_SkipsThePendingCommandCall()
    {
        var runner = new StreamRunner();
        var signal = new PendingCommandSignal();
        runner.Host.CommandSignal = signal;

        runner.Run(CreateInstanceCountPacket(2), CreateInstanceCountPacket(3));
        Assert.Equal(0, runner.Host.PendingCommandRuns);

        signal.Raise();
        runner.Run(CreateInstanceCountPacket(2));
        Assert.Equal(2, runner.Host.PendingCommandRuns);
    }

    [Fact]
    public void NestingDeeperThanTheLimit_IsFatal()
    {
        var runner = new StreamRunner();
        runner.Host.WriteWords(Nested, StreamRunner.Concat(IndirectBuffer(Nested, 6), CreateInstanceCountPacket(1)));

        var fatal = runner.RunExpectingFatal(IndirectBuffer(Nested, 6), CreateInstanceCountPacket(1));

        Assert.Contains("nesting is too deep", fatal.Message);
    }
}
