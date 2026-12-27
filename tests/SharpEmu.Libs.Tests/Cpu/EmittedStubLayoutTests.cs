// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.GnmMode.Libraries.Gnm;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The emulator's stubs follow guest pointers, so in a range the host blocks each of their accesses has to be long
/// enough to become a jump (EmittedStubLayout). The code must stay the same otherwise.
/// </summary>
public sealed class EmittedStubLayoutTests
{
    private static readonly nint Trampoline = unchecked((nint)0x1234_5678_9000L);

    internal static readonly string[] IntrinsicNids =
    [
        "-2IRUCO--PM", "j4ViWNHEgww", "5jNubw4vlAA", "LHMrG7e8G78", "WkkeywLJcgU", "Ovb2dSJOAuE", "aesyjrHVWy4", "AV6ipCNa4Rw",
        "viiwFMaNamA", "pNtJdE3x49E", "fV2xHER+bKE", "E8wCoUEbfzk", "kiZSXIWd9vg", "6sJWiWSRuqk", "Q3VBxCXhUHs", "8zTFvBIAIN8",
    ];

    // Name, code, and the size of the allocation it goes to.
    private static IEnumerable<(string Name, IReadOnlyList<byte> Code, int Room)> Stubs()
    {
        foreach (var nid in IntrinsicNids)
        {
            foreach (var multiplier in new ulong[] { 0, 0x1_2345_6789 })
            {
                if (DirectExecutionBackend.NativeImportIntrinsicCode(nid, multiplier) is { IsEmpty: false } code)
                {
                    yield return ($"intrinsic {nid}", code.ToArray(), 0x4000);
                }
            }
        }

        foreach (var nid in new[] { DirectExecutionBackend.MemcpyStubNid, DirectExecutionBackend.MemsetStubNid })
        {
            yield return ($"memory {nid}", DirectExecutionBackend.EmitGuestMemoryStub(nid, Trampoline), 1024);
        }

        foreach (var load in Enum.GetValues<DirectExecutionBackend.GuestTlsBlockLoad>())
        {
            foreach (var nid in new[] { DirectExecutionBackend.MutexLockStubNid, DirectExecutionBackend.MutexUnlockStubNid })
            {
                yield return ($"mutex {nid} {load}", DirectExecutionBackend.EmitGuestMutexStub(nid, 40, Trampoline, load), 1024);
            }

            AgcNativeWriterRecord?[] records = [null, new AgcNativeWriterRecord(unchecked((nint)0x1111_2222_0000L), 40, load)];
            var agc = AgcPacketStubTests.Nids().Concat(AgcPacketStubTests.VariableNids()).Concat(AgcPacketStubTests.PatchNids()).Select(row => (string)row[0])
                .Append("D9sr1xGUriE").Append("V++UgBtQhn0").Append("wr23dPKyWc0");
            foreach (var nid in agc)
            {
                foreach (var record in records)
                {
                    yield return ($"agc {nid} {load} {record is not null}", DirectExecutionBackend.EmitGuestAgcStub(nid, Trampoline, record), 1024);
                }
            }
        }

        yield return ("once", DirectExecutionBackend.EmitGuestPthreadOnceStub(Trampoline), 1024);
        yield return ("strchr", DirectExecutionBackend.EmitGuestStrchrStub(Trampoline), 1024);
        yield return ("wcschr", DirectExecutionBackend.EmitGuestWcschrStub(Trampoline), 1024);
        yield return ("gettimeofday", DirectExecutionBackend.EmitGuestGettimeofdayStub(0x7777_0000, Trampoline), 1024);
        yield return ("self", DirectExecutionBackend.EmitGuestPthreadSelfStub(40, Trampoline), 1024);
        yield return ("constant", DirectExecutionBackend.EmitGuestConstantStub(0x1234_5678_9ABC), 1024);
        yield return ("yield", DirectExecutionBackend.EmitGuestYieldStub(0x7777_0000, 0x7777_1000), 1024);
        yield return ("clock_gettime", DirectExecutionBackend.EmitGuestClockGettimeStub(0x7777_0000, 0x7777_1000, 0x7777_2000, 12345, 1_000_000_000, Trampoline), 1024);
        foreach (var nid in new[] { GnmGuestStubs.IsUserPaEnabledNid, GnmGuestStubs.SetVsShaderNid, GnmGuestStubs.SetPsShaderNid, GnmGuestStubs.SetCsShaderNid })
        {
            yield return ($"gnm {nid}", GnmGuestStubs.TryEmit(nid, Trampoline)!, 1024);
        }

        yield return ("getspecific", DirectExecutionBackend.EmitGuestPthreadGetspecificStub(40, Trampoline), 1024);
        yield return ("getthreadid", DirectExecutionBackend.EmitGuestPthreadGetthreadidStub(40, Trampoline), 1024);
        var clocks = new DirectExecutionBackend.ClockStubTargets(0x7777_0000, 12345, 0x7777_1000, 0x7777_2000);
        foreach (var kind in Enum.GetValues<DirectExecutionBackend.GuestFastPathStub>())
        {
            if (kind != DirectExecutionBackend.GuestFastPathStub.None)
            {
                var clock = kind is DirectExecutionBackend.GuestFastPathStub.ClockGettime or DirectExecutionBackend.GuestFastPathStub.GetTimeOfDay or
                    DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds;
                yield return ($"fast path {kind}", clock
                    ? DirectExecutionBackend.EmitGuestClockStub(kind, clocks, Trampoline)
                    : DirectExecutionBackend.EmitGuestFastPathStub(kind, 40, Trampoline, 0x7777_3000), (int)DirectExecutionBackend.FastPathStubAllocationSize);
            }
        }
    }

    [Fact]
    public void EveryAccessOfEveryStubHasRoomForAJumpAndTheCodeIsOtherwiseTheSame()
    {
        var accesses = 0;
        var lengthened = 0;
        foreach (var (name, code, room) in Stubs())
        {
            var widened = EmittedStubLayout.WithRoomForJumps(code);
            Assert.True(widened.Length <= room, $"{name}: {widened.Length} bytes do not fit into {room}");
            Assert.Equal(widened, EmittedStubLayout.WithRoomForJumps(widened));
            var before = Decode(name, code);
            var after = Decode(name, widened);
            Assert.True(before.Count == after.Count, $"{name}: {before.Count} instructions became {after.Count}");
            for (var index = 0; index < before.Count; index++)
            {
                var (was, now) = (before[index], after[index]);
                var label = $"{name}: {was} became {now}";
                Assert.True(was.Mnemonic == now.Mnemonic && was.OpCount == now.OpCount && was.HasLockPrefix == now.HasLockPrefix &&
                    was.HasRepPrefix == now.HasRepPrefix && was.HasRepnePrefix == now.HasRepnePrefix, label);
                if (was.IsJccShortOrNear || was.IsJmpShortOrNear || was.IsCallNear)
                {
                    Assert.True(IndexOf(before, was.NearBranchTarget) == IndexOf(after, now.NearBranchTarget), label);
                    continue;
                }

                for (var operand = 0; operand < was.OpCount; operand++)
                {
                    Assert.True(was.GetOpKind(operand) == now.GetOpKind(operand) && was.GetOpRegister(operand) == now.GetOpRegister(operand), label);
                    Assert.True(was.GetOpKind(operand) is not (>= OpKind.Immediate8 and <= OpKind.Immediate32to64) || was.GetImmediate(operand) == now.GetImmediate(operand), label);
                }

                Assert.True(was.MemoryBase == now.MemoryBase && was.MemoryIndex == now.MemoryIndex && was.MemoryIndexScale == now.MemoryIndexScale &&
                    was.MemorySize == now.MemorySize && (was.IsIPRelativeMemoryOperand || was.MemoryDisplacement64 == now.MemoryDisplacement64), label);
                if (EmittedStubLayout.AccessesThroughRegister(in now, out _))
                {
                    accesses++;
                    lengthened += was.Length < EmittedStubLayout.JumpBytes ? 1 : 0;
                    Assert.True(now.Length >= EmittedStubLayout.JumpBytes, $"{label}: {now.Length} bytes");
                }
            }
        }

        Assert.True(accesses > 200 && lengthened > 100, $"{lengthened} of {accesses}");
    }

    // The dispatch tells the request of a copy stub from a guest call by its return address, which moves with the code.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheReturnAddressOfACopyStubsRequestIsReadFromTheCodeAsItIsInstalled(bool memset)
    {
        var kind = memset ? DirectExecutionBackend.GuestFastPathStub.MemorySet : DirectExecutionBackend.GuestFastPathStub.MemoryCopy;
        var code = DirectExecutionBackend.EmitGuestFastPathStub(kind, 40, Trampoline, 0x7777_3000);
        var widened = EmittedStubLayout.WithRoomForJumps(code);
        Assert.NotEqual(code.Count, widened.Length);
        foreach (var installed in new IReadOnlyList<byte>[] { code, widened })
        {
            var instructions = Decode(kind.ToString(), installed);
            var call = Assert.Single(instructions, static instruction => instruction.Code == Code.Call_rm64);
            Assert.Equal((int)(call.NextIP - instructions[0].IP), DirectExecutionBackend.CallReturnOffset(installed));
        }

        Assert.Equal(0, DirectExecutionBackend.CallReturnOffset(DirectExecutionBackend.EmitGuestFastPathStub(kind, 40, Trampoline)));
    }

    [Fact]
    public void WhatBranchesToAStringInstructionFindsItsPrefixesToo()
    {
        // jmp over a nop to rep stosb: the jump has to arrive at the first byte of the longer instruction.
        var widened = EmittedStubLayout.WithRoomForJumps([0xEB, 0x01, 0x90, 0xF3, 0xAA, 0xC3]);
        Assert.Equal<byte>([0xEB, 0x01, 0x90, 0x2E, 0x2E, 0x2E, 0xF3, 0xAA, 0xC3], widened);
    }

    [Fact]
    public void CodeThatRefersToItselfOrDoesNotDecodeIsRefused()
    {
        Assert.Throws<InvalidOperationException>(() => EmittedStubLayout.WithRoomForJumps([0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3])); // mov rax, [rip+0]
        Assert.Throws<InvalidOperationException>(() => EmittedStubLayout.WithRoomForJumps([0x06, 0xC3]));
    }

    // Without the address behind a jmp [rip+0].
    private static List<Instruction> Decode(string name, IReadOnlyList<byte> code)
    {
        byte[] bytes = [.. code];
        var reader = new ByteArrayCodeReader(bytes);
        var decoder = Decoder.Create(64, reader, 0x1000);
        var instructions = new List<Instruction>();
        while (reader.CanReadByte)
        {
            decoder.Decode(out var instruction);
            Assert.False(instruction.IsInvalid, name);
            instructions.Add(instruction);
            if (instruction.IsIPRelativeMemoryOperand)
            {
                Assert.Equal(Trampoline, (nint)BitConverter.ToInt64(bytes, reader.Position));
                reader.Position += 8;
                decoder.IP += 8;
            }
        }

        return instructions;
    }

    private static int IndexOf(List<Instruction> instructions, ulong address)
    {
        var index = instructions.FindIndex(instruction => instruction.IP == address);
        Assert.True(index >= 0);
        return index;
    }
}
