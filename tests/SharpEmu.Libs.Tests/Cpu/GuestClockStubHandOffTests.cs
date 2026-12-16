// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The monotonic clock_gettime and sceKernelGetProcessTime stubs hand a call they do not answer
/// to the managed export by jumping to its trampoline, so at that jump the machine state must be
/// the one the stub was entered with: clock id in RDI, timespec pointer in RSI, RSP back at the
/// entry value (8 mod 16, the return address on top), RBX RBP R12-R15 untouched and the
/// direction flag clear. The stubs call the host counter in between, which may clobber every
/// caller-saved register, so the fake counter here clobbers them all.
///
/// Each stub runs against its own hold state and a fake counter (both are stub targets, no
/// production hook): the tests drive every hand-off path deterministically, including a hold that
/// begins or ends between the two sequence reads (the counter bumps the sequence). A SysV caller
/// thunk loads known values into the callee-saved registers, records RSP around the call, and a
/// recording trampoline captures the registers at the hand-off. x64 only (the stubs are x86-64
/// machine code); skipped on arm64.
/// </summary>
public sealed unsafe class GuestClockStubHandOffTests : IDisposable
{
    private const ulong FallbackSentinel = 0x5A5A_1234_5678_9ABCUL;
    private const long ProcessStart = 1_000_000_000L;
    private const long HeldTicks = 7_000L;
    private const long Elapsed = 5_123_456_789L;

    // Record block (longs at byte offsets); the fake hold state lives at StateOffset.
    private const int FallbackCount = 0, FallbackRdi = 8, FallbackRsi = 16, FallbackRsp = 24;
    private const int FallbackCalleeSaved = 32; // rbx rbp r12 r13 r14 r15
    private const int FallbackFlags = 80, CounterCount = 88, CounterRsp = 96;
    private const int ThunkRspBefore = 104, ThunkRspAfter = 112, ThunkCalleeSaved = 120; // rbx..r15
    private const int CounterBump = 168, CounterValue = 176;
    private const int StateOffset = 256;
    private const int RecordSize = 512;

    // rbx rbp r12 r13 r14 r15 as register numbers and the values the thunk loads into them.
    private static readonly int[] CalleeSaved = [3, 5, 12, 13, 14, 15];
    private static readonly ulong[] CalleeSavedValues =
    [
        0x1111_2222_3333_0003UL, 0x1111_2222_3333_0005UL, 0x1111_2222_3333_000CUL,
        0x1111_2222_3333_000DUL, 0x1111_2222_3333_000EUL, 0x1111_2222_3333_000FUL,
    ];

    private readonly byte* _page;
    private readonly byte* _record;
    private readonly nint _thunk;

    public GuestClockStubHandOffTests()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64 || OperatingSystem.IsWindows())
        {
            return;
        }

        _record = (byte*)NativeMemory.AlignedAlloc(RecordSize, 64);
        NativeMemory.Clear(_record, RecordSize);
        _page = (byte*)HostMemory.Alloc(
            null, 4096, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_EXECUTE_READWRITE);
        Assert.True(_page != null);
        Write(0x000, EmitCounter());
        Write(0x100, EmitRecordingTrampoline());
        Write(0x400, EmitThunk());
        _thunk = (nint)(_page + 0x400);
    }

    public void Dispose()
    {
        if (_page != null)
        {
            _ = HostMemory.Free(_page, 0, HostMemory.MEM_RELEASE);
        }

        if (_record != null)
        {
            NativeMemory.AlignedFree(_record);
        }
    }

    public enum HandOff
    {
        HoldActive,
        SequenceOdd,
        SequenceChangedDuringRead,
        NegativeElapsed,
    }

    [NativeX64Theory]
    [InlineData(HandOff.HoldActive, 4UL)]
    [InlineData(HandOff.SequenceOdd, 4UL)]
    [InlineData(HandOff.SequenceChangedDuringRead, 4UL)]
    [InlineData(HandOff.NegativeElapsed, 4UL)]
    [InlineData(HandOff.HoldActive, 12UL)]
    [InlineData(HandOff.SequenceChangedDuringRead, 12UL)]
    [InlineData(HandOff.NegativeElapsed, 12UL)]
    public void ClockGettime_HandsOffWithTheGuestsArgumentsAndStack(HandOff path, ulong clockId)
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var stub = BuildStub(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        Arrange(path);
        var timespec = stackalloc long[4] { -1, -2, -3, -4 };

        var result = Call(stub, clockId, (ulong)(timespec + 1));

        Assert.Equal(FallbackSentinel, result);
        Assert.Equal(1L, Read(FallbackCount));
        Assert.Equal(clockId, (ulong)Read(FallbackRdi));
        Assert.Equal((ulong)(timespec + 1), (ulong)Read(FallbackRsi));
        AssertHandOffFrame(path);
        // The stub wrote nothing: the export answers.
        Assert.Equal(new[] { -1L, -2L, -3L, -4L }, new[] { timespec[0], timespec[1], timespec[2], timespec[3] });
    }

    [NativeX64Theory]
    [InlineData(HandOff.HoldActive)]
    [InlineData(HandOff.SequenceOdd)]
    [InlineData(HandOff.SequenceChangedDuringRead)]
    [InlineData(HandOff.NegativeElapsed)]
    public void ProcessTime_HandsOffWithTheCallersStack(HandOff path)
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var stub = BuildStub(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds);
        Arrange(path);

        var result = Call(stub, 0xDEAD_0001UL, 0xDEAD_0002UL);

        Assert.Equal(FallbackSentinel, result);
        Assert.Equal(1L, Read(FallbackCount));
        AssertHandOffFrame(path);
    }

    [NativeX64Theory]
    [InlineData(4UL)]
    [InlineData(5UL)]
    [InlineData(7UL)]
    [InlineData(8UL)]
    [InlineData(11UL)]
    [InlineData(12UL)]
    public void ClockGettime_FastPathWritesThroughTheOriginalPointer(ulong clockId)
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var stub = BuildStub(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        SetCounter(ProcessStart + HeldTicks + Elapsed, bump: 0);
        var timespec = stackalloc long[4] { -1, -2, -3, -4 };

        // The counter clobbers RDI and RSI, so this only lands at timespec+1 if the stub kept them.
        var result = Call(stub, clockId, (ulong)(timespec + 1));

        Assert.Equal(0UL, result);
        Assert.Equal(0L, Read(FallbackCount));
        Assert.Equal(1L, Read(CounterCount));
        Assert.Equal(8L, Read(CounterRsp) & 15);
        Assert.Equal(new[] { -1L, Elapsed / 1_000_000_000L, Elapsed % 1_000_000_000L, -4L },
            new[] { timespec[0], timespec[1], timespec[2], timespec[3] });
        AssertCallerStateAfterReturn();
    }

    [NativeX64Fact]
    public void ProcessTime_FastPathReturnsTheGuestMicroseconds()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var stub = BuildStub(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds);
        SetCounter(ProcessStart + HeldTicks + Elapsed, bump: 0);

        Assert.Equal((ulong)(Elapsed / 1000), Call(stub, 0, 0));
        Assert.Equal(0L, Read(FallbackCount));
        Assert.Equal(1L, Read(CounterCount));
        Assert.Equal(8L, Read(CounterRsp) & 15);
        AssertCallerStateAfterReturn();
    }

    private void Arrange(HandOff path)
    {
        switch (path)
        {
            case HandOff.HoldActive:
                State(GuestClockHold.NativeSequenceOffset) = 2;
                State(GuestClockHold.NativePausedOffset) = 1;
                SetCounter(ProcessStart + HeldTicks + Elapsed, bump: 0);
                break;
            case HandOff.SequenceOdd:
                State(GuestClockHold.NativeSequenceOffset) = 3;
                SetCounter(ProcessStart + HeldTicks + Elapsed, bump: 0);
                break;
            case HandOff.SequenceChangedDuringRead:
                // A hold begins and ends while the counter is read: even before, even after, changed.
                State(GuestClockHold.NativeSequenceOffset) = 2;
                SetCounter(ProcessStart + HeldTicks + Elapsed, bump: 2);
                break;
            case HandOff.NegativeElapsed:
                SetCounter(ProcessStart + HeldTicks - 1_000, bump: 0);
                break;
        }
    }

    private void AssertHandOffFrame(HandOff path)
    {
        // At the jump RSP is the stub's entry RSP: the thunk's 16-aligned RSP minus the return address.
        Assert.Equal(Read(ThunkRspBefore) - 8, Read(FallbackRsp));
        for (var i = 0; i < CalleeSaved.Length; i++)
        {
            Assert.Equal(CalleeSavedValues[i], (ulong)Read(FallbackCalleeSaved + i * 8));
        }

        Assert.Equal(0L, Read(FallbackFlags) & 0x400); // DF
        var counterCalled = path is HandOff.SequenceChangedDuringRead or HandOff.NegativeElapsed;
        Assert.Equal(counterCalled ? 1L : 0L, Read(CounterCount));
        if (counterCalled)
        {
            Assert.Equal(8L, Read(CounterRsp) & 15);
        }

        AssertCallerStateAfterReturn();
    }

    private void AssertCallerStateAfterReturn()
    {
        Assert.Equal(0L, Read(ThunkRspBefore) & 15);
        Assert.Equal(Read(ThunkRspBefore), Read(ThunkRspAfter));
        for (var i = 0; i < CalleeSaved.Length; i++)
        {
            Assert.Equal(CalleeSavedValues[i], (ulong)Read(ThunkCalleeSaved + i * 8));
        }
    }

    private ulong Call(nint stub, ulong rdi, ulong rsi) =>
        ((delegate* unmanaged<ulong, ulong, nint, ulong>)_thunk)(rdi, rsi, stub);

    private nint BuildStub(DirectExecutionBackend.GuestFastPathStub kind)
    {
        var targets = new DirectExecutionBackend.ClockStubTargets(
            (nint)_page, ProcessStart, ClockGettime: 0, ClockHoldState: (nint)(_record + StateOffset));
        var code = DirectExecutionBackend.EmitGuestClockStub(kind, targets, (nint)(_page + 0x100));
        Assert.True(code.Count <= 256, $"{kind} stub is {code.Count} bytes");
        Write(0x200, [.. code]);
        State(GuestClockHold.NativeHeldStopwatchOffset) = HeldTicks;
        return (nint)(_page + 0x200);
    }

    private void SetCounter(long value, long bump)
    {
        *(long*)(_record + CounterValue) = value;
        *(long*)(_record + CounterBump) = bump;
    }

    private ref long State(int offset) => ref *(long*)(_record + StateOffset + offset);

    private long Read(int offset) => *(long*)(_record + offset);

    private void Write(int offset, byte[] code)
    {
        Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READWRITE, out _));
        code.CopyTo(new Span<byte>(_page + offset, code.Length));
        Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
        HostMemory.FlushInstructionCache(_page, 4096);
    }

    // Stand-in for mach_absolute_time: counts the call, records RSP, adds the configured bump to the
    // hold sequence, returns the configured value and clobbers every other caller-saved register.
    private byte[] EmitCounter()
    {
        var asm = new Asm();
        asm.MovImm(11, (ulong)_record);
        asm.Inc(CounterCount);
        asm.Store(4, CounterRsp);
        asm.Load(0, CounterBump);
        asm.AddToMemory(0, StateOffset + GuestClockHold.NativeSequenceOffset);
        foreach (var reg in new[] { 1, 2, 6, 7, 8, 9, 10 })
        {
            asm.MovImm(reg, 0xBAD0_0000_0000_0000UL | (ulong)reg);
        }

        asm.Load(0, CounterValue);
        asm.Bytes(0xC3);
        return asm.Code;
    }

    // Stand-in for the export's trampoline: records RDI RSI RSP, the callee-saved registers and
    // RFLAGS at the hand-off, then returns the sentinel.
    private byte[] EmitRecordingTrampoline()
    {
        var asm = new Asm();
        asm.MovImm(11, (ulong)_record);
        asm.Inc(FallbackCount);
        asm.Store(7, FallbackRdi);
        asm.Store(6, FallbackRsi);
        asm.Store(4, FallbackRsp);
        for (var i = 0; i < CalleeSaved.Length; i++)
        {
            asm.Store(CalleeSaved[i], FallbackCalleeSaved + i * 8);
        }

        asm.Bytes(0x9C, 0x58); // pushfq; pop rax
        asm.Store(0, FallbackFlags);
        asm.MovImm(0, FallbackSentinel);
        asm.Bytes(0xC3);
        return asm.Code;
    }

    // thunk(rdi, rsi, stub in rdx): saves the callee-saved registers, loads known values into them,
    // calls the stub with a 16-aligned RSP, records RSP and the callee-saved registers after the
    // return, restores them and returns the stub's RAX.
    private byte[] EmitThunk()
    {
        var asm = new Asm();
        foreach (var reg in CalleeSaved)
        {
            asm.Push(reg);
        }

        asm.Bytes(0x48, 0x83, 0xEC, 0x08); // sub rsp, 8
        asm.MovImm(11, (ulong)_record);
        asm.Store(4, ThunkRspBefore);
        for (var i = 0; i < CalleeSaved.Length; i++)
        {
            asm.MovImm(CalleeSaved[i], CalleeSavedValues[i]);
        }

        asm.Bytes(0xFF, 0xD2); // call rdx
        asm.MovImm(11, (ulong)_record);
        asm.Store(4, ThunkRspAfter);
        for (var i = 0; i < CalleeSaved.Length; i++)
        {
            asm.Store(CalleeSaved[i], ThunkCalleeSaved + i * 8);
        }

        asm.Bytes(0x48, 0x83, 0xC4, 0x08); // add rsp, 8
        for (var i = CalleeSaved.Length - 1; i >= 0; i--)
        {
            asm.Pop(CalleeSaved[i]);
        }

        asm.Bytes(0xC3);
        return asm.Code;
    }

    /// <summary>The few x86-64 encodings the harness needs; memory operands are [r11+disp32].</summary>
    private sealed class Asm
    {
        private readonly List<byte> _code = [];

        public byte[] Code => [.. _code];

        public void Bytes(params byte[] bytes) => _code.AddRange(bytes);

        public void MovImm(int reg, ulong value)
        {
            Bytes((byte)(0x48 | (reg >> 3)), (byte)(0xB8 | (reg & 7)));
            _code.AddRange(BitConverter.GetBytes(value));
        }

        public void Store(int reg, int disp) => R11Operand(0x89, reg, disp);

        public void Load(int reg, int disp) => R11Operand(0x8B, reg, disp);

        public void AddToMemory(int reg, int disp) => R11Operand(0x01, reg, disp);

        public void Inc(int disp) => R11Operand(0xFF, 0, disp);

        public void Push(int reg)
        {
            if (reg >= 8) Bytes(0x41);
            Bytes((byte)(0x50 | (reg & 7)));
        }

        public void Pop(int reg)
        {
            if (reg >= 8) Bytes(0x41);
            Bytes((byte)(0x58 | (reg & 7)));
        }

        // REX.W (+R for r8-r15) +B (r11), opcode, ModRM mod=10 rm=011, disp32.
        private void R11Operand(byte opcode, int reg, int disp)
        {
            Bytes((byte)(0x49 | ((reg >> 3) << 2)), opcode, (byte)(0x83 | ((reg & 7) << 3)));
            _code.AddRange(BitConverter.GetBytes(disp));
        }
    }
}
