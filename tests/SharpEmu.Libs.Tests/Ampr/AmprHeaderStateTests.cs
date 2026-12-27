// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Ampr;
using Xunit;

namespace SharpEmu.Libs.Tests.Ampr;

/// <summary>
/// A command buffer's header is guest memory: what it names is what a submit runs, whether the title emptied it with a
/// call or wrote it itself. A buffer of the memory manager is submitted by the address and the bytes of its records.
/// Each command here writes a counter of its own.
/// </summary>
[Collection("AmprFileRegistry")]
public sealed class AmprHeaderStateTests
{
    private const ulong Header = 0x3310000100;
    private const ulong Records = Header + 0x100;
    private const ulong OffsetField = Header + 4;
    private const ulong CountField = Header + 8;
    private const uint RecordBytes = 4;
    private const int First = 40;
    private const int Second = 41;
    private const int Third = 42;
    private const int NotImplemented = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_IMPLEMENTED;

    private readonly CpuContext _context = new(new FakeCpuMemory(Header - 0x100, 0x1000), Generation.Gen5);

    public AmprHeaderStateTests()
    {
        AmprExports.ResetCounters();
        Call(AmprExports.CommandBufferConstructor, Header);
        Call(AmprExports.CommandBufferSetBuffer, Header, Records, 0x100);
    }

    private void Call(Func<CpuContext, int> export, params ulong[] arguments)
    {
        CpuRegister[] registers = [CpuRegister.Rdi, CpuRegister.Rsi, CpuRegister.Rdx];
        for (var i = 0; i < arguments.Length; i++) _context[registers[i]] = arguments[i];
        Assert.Equal(0, export(_context));
    }

    private void Count(int counter, uint value) =>
        Call(AmprExports.CommandBufferWriteCounterOnCompletion, Header, (ulong)counter, value);

    private void WriteHeader(uint offset, uint count) =>
        Assert.True(_context.TryWriteUInt32(OffsetField, offset) && _context.TryWriteUInt32(CountField, count));

    private void CheckHeader(uint offset, uint count)
    {
        Assert.True(_context.TryReadUInt32(OffsetField, out var hasOffset));
        Assert.True(_context.TryReadUInt32(CountField, out var hasCount));
        Assert.Equal((offset, count), (hasOffset, hasCount));
    }

    private int Submit()
    {
        var result = AmprExports.CompleteCommandBuffer(_context, Header, out var executed, out _);
        Assert.Equal(0, executed);
        return result;
    }

    // As the title's SDK does it: the records' address, the bytes, the priority.
    private int SubmitMapping(uint bytes)
    {
        _context[CpuRegister.Rdi] = Records;
        _context[CpuRegister.Rsi] = bytes;
        _context[CpuRegister.Rdx] = 0;
        return AmprExports.AmmSubmitCommandBuffer(_context);
    }

    private static void CheckCounters(ulong first, ulong second, ulong third) =>
        Assert.Equal((first, second, third),
            (AmprExports.ReadCounter(First, 1), AmprExports.ReadCounter(Second, 1), AmprExports.ReadCounter(Third, 1)));

    private void Empty(bool withACall)
    {
        if (withACall) Call(AmprExports.CommandBufferReset, Header);
        else WriteHeader(0, 0);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnEmptiedBufferRunsNothingAndThenOnlyWhatIsRecordedNext(bool withACall)
    {
        Count(First, 1);
        Count(Second, 1);
        Assert.Equal(0, Submit());
        CheckCounters(1, 1, 0);
        AmprExports.ResetCounters();

        Empty(withACall);
        Assert.Equal(0, Submit());
        CheckCounters(0, 0, 0);
        Call(AmprExports.CommandBufferGetCurrentOffset, Header);
        Assert.Equal(0UL, _context[CpuRegister.Rax]);

        Count(Third, 5);
        CheckHeader(RecordBytes, 1);
        Assert.Equal(0, Submit());
        CheckCounters(0, 0, 5);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnEmptiedMappingBufferRunsOnlyWhatIsRecordedNext(bool withACall)
    {
        Count(First, 1);
        Count(Second, 1);
        Assert.Equal(0, SubmitMapping(2 * RecordBytes));
        CheckCounters(1, 1, 0);
        AmprExports.ResetCounters();

        Empty(withACall);
        Assert.Equal(0, SubmitMapping(0));
        CheckCounters(0, 0, 0);

        Count(Third, 5);
        Assert.Equal(0, SubmitMapping(RecordBytes));
        CheckCounters(0, 0, 5);
    }

    [Fact]
    public void AShortenedHeaderKeepsTheCommandsItNames()
    {
        var changed = AmprExports.AmprWarningTotals.HeaderChanged;
        Count(First, 1);
        Count(Second, 1);
        WriteHeader(RecordBytes, 1);
        Assert.Equal(0, Submit());
        CheckCounters(1, 0, 0);
        Assert.True(AmprExports.AmprWarningTotals.HeaderChanged > changed);

        Count(Third, 5);
        CheckHeader(2 * RecordBytes, 2);
        AmprExports.ResetCounters();
        Assert.Equal(0, Submit());
        CheckCounters(1, 0, 5);
    }

    // The bytes the submit names are all the engine reads, whatever the header says.
    [Fact]
    public void AMappingSubmitRunsTheBytesItNames()
    {
        Count(First, 1);
        Count(Second, 1);
        Assert.Equal(0, SubmitMapping(RecordBytes));
        CheckCounters(1, 0, 0);
        Assert.Equal(0, SubmitMapping(2 * RecordBytes));
        CheckCounters(1, 1, 0);

        AmprExports.ResetCounters();
        WriteHeader(0, 0);
        Assert.Equal(0, SubmitMapping(2 * RecordBytes));
        CheckCounters(1, 1, 0);
    }

    // Records that nothing here wrote cannot be run: the submit fails and says so, and the recorded commands do not run in
    // their place.
    [Theory]
    [InlineData(2u, 1u, false)]
    [InlineData(4u, 2u, false)]
    [InlineData(4u, 0u, false)]
    [InlineData(12u, 3u, false)]
    [InlineData(4u, 1u, true)]
    public void AHeaderThatNamesUnknownRecordsIsRefused(uint offset, uint count, bool rewritten)
    {
        Count(First, 1);
        Count(Second, 1);
        WriteHeader(offset, count);
        if (rewritten) Assert.True(_context.TryWriteUInt32(Records, 0x0001_2A03));
        Assert.Equal(NotImplemented, Submit());
        CheckCounters(0, 0, 0);

        Call(AmprExports.CommandBufferReset, Header);
        Count(Third, 5);
        Assert.Equal(0, Submit());
        CheckCounters(0, 0, 5);
    }

    [Theory]
    [InlineData(2u, false)]
    [InlineData(12u, false)]
    [InlineData(8u, true)]
    public void AMappingSubmitOfUnknownRecordsIsRefused(uint bytes, bool rewritten)
    {
        var unknown = AmprExports.AmprWarningTotals.UnknownRecords;
        Count(First, 1);
        Count(Second, 1);
        if (rewritten) Assert.True(_context.TryWriteUInt32(Records + RecordBytes, 0x0001_2A03));
        Assert.Equal(NotImplemented, SubmitMapping(bytes));
        CheckCounters(0, 0, 0);
        Assert.True(AmprExports.AmprWarningTotals.UnknownRecords > unknown);
    }

    // An empty header with another buffer, as a title that rebuilds the object in place leaves it.
    [Fact]
    public void AnEmptyHeaderWithAnotherBufferRecordsThere()
    {
        const ulong other = Records + 0x200;
        Count(First, 1);
        WriteHeader(0, 0);
        Assert.True(_context.TryWriteUInt64(Header + 0x10, other));
        Count(Third, 5);
        Assert.True(_context.TryReadUInt32(other, out var record));
        Assert.NotEqual(0u, record);
        Assert.Equal(0, Submit());
        CheckCounters(0, 0, 5);

        AmprExports.ResetCounters();
        _context[CpuRegister.Rdi] = other;
        _context[CpuRegister.Rsi] = RecordBytes;
        _context[CpuRegister.Rdx] = 0;
        Assert.Equal(0, AmprExports.AmmSubmitCommandBuffer(_context));
        CheckCounters(0, 0, 5);
    }
}
