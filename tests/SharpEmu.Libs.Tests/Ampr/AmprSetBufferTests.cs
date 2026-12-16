// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Ampr;
using Xunit;

namespace SharpEmu.Libs.Tests.Ampr;

[Collection("AmprFileRegistry")]
public sealed class AmprSetBufferTests
{
    private const ulong MemoryBase = 0x3_0000_0000;
    private const ulong CommandBuffer = MemoryBase + 0x100;
    private const ulong Records = MemoryBase + 0x200;
    private const ulong Output = MemoryBase + 0x800;
    private const ulong SecondOutput = MemoryBase + 0x808;

    // Death Stranding sets the same buffer before every command it appends; the commands
    // already queued must survive, or only the last one runs.
    [Fact]
    public void SettingAnAttachedBufferAgainKeepsItsQueuedCommands()
    {
        var context = new CpuContext(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);
        Construct(context);
        Assert.Equal(0, SetBuffer(context));
        Write(context, Output, 1);

        Assert.Equal(unchecked((int)0x80020010), SetBuffer(context));
        Write(context, SecondOutput, 2);

        Assert.Equal(0, AmprExports.SubmitCommandBuffer(context, CommandBuffer, AmprExports.AmprEngine.Apr, 0x7201, null, out var submission));
        Assert.Equal(!AmprExports.AsyncAprBuffers, submission!.CompletedInline);
        Assert.True(submission.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(1UL, Read(context, Output));
        Assert.Equal(2UL, Read(context, SecondOutput));
    }

    [Fact]
    public void AClearedBufferCanBeSetAgain()
    {
        var context = new CpuContext(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);
        Construct(context);
        Assert.Equal(0, SetBuffer(context));

        context[CpuRegister.Rdi] = CommandBuffer;
        Assert.Equal(0, AmprExports.CommandBufferClearBuffer(context));

        Assert.Equal(0, SetBuffer(context));
    }

    // The APR and AMM constructors leave the header alone, so a recycled object can hold an old
    // pointer there: only a buffer this module attached makes SetBuffer busy.
    [Fact]
    public void LeftoverBytesInAnObjectNeverSetAreNotBusy()
    {
        var context = new CpuContext(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);
        Construct(context);
        Assert.True(context.TryWriteUInt64(CommandBuffer + 0x10, 0x1234_5000));

        Assert.Equal(0, SetBuffer(context));
        Assert.Equal(Records, Read(context, CommandBuffer + 0x10));
    }

    // A header the title never destroyed, whose memory later holds another buffer's records: submitting that buffer by
    // its records' address runs the new buffer's commands, not the old header's (once a refused copied buffer).
    [Fact]
    public void RecordsOverAnUndestroyedHeaderSubmitTheirOwnCommands()
    {
        const ulong oldHeader = MemoryBase + 0x400;
        const ulong oldRecords = MemoryBase + 0x600;
        var context = new CpuContext(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);
        Assert.True(context.TryWriteUInt64(Output, 0));
        Assert.True(context.TryWriteUInt64(SecondOutput, 0));
        Construct(context, oldHeader);
        Assert.Equal(0, SetBuffer(context, oldHeader, oldRecords));
        Write(context, Output, 1, oldHeader);

        Construct(context);
        Assert.Equal(0, SetBuffer(context, CommandBuffer, oldHeader));
        Write(context, SecondOutput, 2);

        Assert.Equal(0, AmprExports.SubmitCommandBuffer(context, oldHeader, AmprExports.AmprEngine.Apr, 0x7202, null, out var submission));
        Assert.True(submission!.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, submission.ExecutionResult);
        Assert.Equal(2UL, Read(context, SecondOutput));
        Assert.Equal(0UL, Read(context, Output));
    }

    private static void Construct(CpuContext context, ulong commandBuffer = CommandBuffer)
    {
        context[CpuRegister.Rdi] = commandBuffer;
        Assert.Equal(0, AmprExports.CommandBufferConstructor(context));
    }

    private static int SetBuffer(CpuContext context, ulong commandBuffer = CommandBuffer, ulong records = Records)
    {
        context[CpuRegister.Rdi] = commandBuffer;
        context[CpuRegister.Rsi] = records;
        context[CpuRegister.Rdx] = 0x100;
        return AmprExports.CommandBufferSetBuffer(context);
    }

    private static void Write(CpuContext context, ulong address, ulong value, ulong commandBuffer = CommandBuffer)
    {
        context[CpuRegister.Rdi] = commandBuffer;
        context[CpuRegister.Rsi] = address;
        context[CpuRegister.Rdx] = value;
        Assert.Equal(0, AmprExports.CommandBufferWriteAddress0400(context));
    }

    private static ulong Read(CpuContext context, ulong address)
    {
        Assert.True(context.TryReadUInt64(address, out var value));
        return value;
    }
}
