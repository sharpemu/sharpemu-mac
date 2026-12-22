// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE.GuestMemory;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// What a blocked-window trampoline may contain, without running one (BlockedWindowExecutionTests runs them): the
/// guest's instruction once and otherwise unchanged, nothing else that changes the flags, no store above RSP minus
/// what the guest may still use, and a refusal with a reason for every form that is not modelled.
/// </summary>
public sealed class WindowAccessTrampolineTests
{
    private const ulong Site = 0x8_0000_1000;
    private const ulong Table = 0x1_2345_0000;

    private static Instruction Decode(params byte[] code)
    {
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(code), Site);
        decoder.Decode(out var instruction);
        Assert.False(instruction.IsInvalid);
        Assert.Equal(code.Length, instruction.Length);
        return instruction;
    }

    private static byte[] Encode(Action<Assembler> emit)
    {
        var assembler = new Assembler(64);
        emit(assembler);
        using var stream = new MemoryStream();
        assembler.Assemble(new StreamCodeWriter(stream), Site);
        return stream.ToArray();
    }

    public static TheoryData<string, byte[]> PlainAccesses()
    {
        var data = new TheoryData<string, byte[]>();
        void Add(string name, Action<Assembler> emit) => data.Add(name, Encode(emit));
        Add("mov [r15], 0 (the title's first store)", c => c.mov(__qword_ptr[r15], 0));
        Add("mov rax, [rbx]", c => c.mov(rax, __qword_ptr[rbx]));
        Add("mov [rcx+rdx*8+0x1234], r9d", c => c.mov(__dword_ptr[rcx + rdx * 8 + 0x1234], r9d));
        Add("mov [rbx], ah", c => c.mov(__byte_ptr[rbx], ah));
        Add("add [rsp+8], rax", c => c.add(__qword_ptr[rsp + 8], rax));
        Add("lock cmpxchg [rdi], rsi", c => c.@lock.cmpxchg(__qword_ptr[rdi], rsi));
        Add("lock cmpxchg16b [rsi]", c => c.@lock.cmpxchg16b(__xmmword_ptr[rsi]));
        Add("vmovdqu [rax+r8], ymm9", c => c.vmovdqu(__ymmword_ptr[rax + r8], ymm9));
        Add("adc rax, [rax]", c => c.adc(rax, __qword_ptr[rax]));
        return data;
    }

    [Theory]
    [MemberData(nameof(PlainAccesses))]
    public void TheAccessIsTheGuestsOwnInstructionAndNothingElseTouchesFlagsOrTheRedZone(string name, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out var body, out var refusal), $"{name}: {refusal}");
        var factory = new InstructionInfoFactory();
        var accesses = 0;
        var moved = 0L;
        foreach (var instruction in body.Code)
        {
            var restores = instruction.Code == Code.Mov_r64_rm64 && instruction.MemoryBase == Register.RSP && original.MemoryBase != Register.RSP;
            if (instruction.Code == original.Code && !restores)
            {
                accesses++;
                Assert.Equal(original.HasLockPrefix, instruction.HasLockPrefix);
                Assert.Equal(original.MemorySize, instruction.MemorySize);
                continue;
            }

            Assert.True(instruction.RflagsModified == RflagsBits.None, $"{name}: {instruction} changes the flags");
            if (instruction.Code == Code.Lea_r64_m && instruction.Op0Register == Register.RSP)
            {
                moved += unchecked((long)instruction.MemoryDisplacement64);
                continue;
            }

            foreach (var memory in factory.GetInfo(instruction).GetUsedMemory())
            {
                if (memory.Access is OpAccess.Write or OpAccess.ReadWrite)
                {
                    // A signal may use anything below RSP minus the red zone, and the guest what is above it.
                    Assert.Equal(Register.RSP, memory.Base);
                    var fromGuestStack = moved + unchecked((long)memory.Displacement);
                    Assert.InRange(fromGuestStack, moved, -128 - 8);
                }
            }
        }

        Assert.Equal(1, accesses);
        Assert.Equal(0, moved);
        Assert.Equal(original.NextIP, body.Code[^1].NearBranchTarget);
    }

    [Fact]
    public void RegistersTheGuestNoLongerNeedsAreUsedWithoutSavingThem()
    {
        // mov rax, [rbx]: RAX is the instruction's own to overwrite, and RCX is known dead behind it.
        var original = Decode(0x48, 0x8B, 0x03);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 1 << 1, out var body, out _));
        Assert.DoesNotContain(body.Code, instruction => instruction.Op0Register == Register.RSP || instruction.MemoryBase == Register.RSP);

        // Without that knowledge RCX is not free.
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out body, out _));
        Assert.Contains(body.Code, instruction => instruction.MemoryBase == Register.RSP);
    }

    [Theory]
    [InlineData("call [r13+0x10]", new byte[] { 0x41, 0xFF, 0x55, 0x10 })]
    [InlineData("jmp [rax]", new byte[] { 0xFF, 0x20 })]
    public void WhatTheCodeBehindACallOrJumpOverwritesIsStillReadWhereItGoes(string name, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out var careful, out _), name);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, ushort.MaxValue, out var body, out _), name);
        Assert.Equal(careful.Code.Select(instruction => instruction.ToString()), body.Code.Select(instruction => instruction.ToString()));
    }

    [Theory]
    [InlineData("vpgatherdd xmm0, [rax+xmm1], xmm2", 1, new byte[] { 0xC4, 0xE2, 0x69, 0x90, 0x04, 0x08 })]
    [InlineData("vgatherdps ymm0, [rax+ymm1], ymm2", 2, new byte[] { 0xC4, 0xE2, 0x6D, 0x92, 0x04, 0x08 })]
    [InlineData("vgatherqpd ymm0, [rsp+ymm1], ymm2", 1, new byte[] { 0xC4, 0xE2, 0xED, 0x93, 0x04, 0x0C })]
    public void AGatherIsDoneByGathersOfWholeAddressesWithoutTouchingTheFlags(string name, int gathers, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, 0, out var body, out var refusal), $"{name}: {refusal}");
        Assert.All(body.Code, instruction => Assert.True(instruction.RflagsModified == RflagsBits.None, $"{name}: {instruction}"));
        var done = body.Code.Where(instruction => instruction.MemoryIndex.IsVectorRegister()).ToArray();
        Assert.Equal(gathers, done.Length);
        Assert.All(done, gather => Assert.True(gather.MemoryBase == Register.None && gather.MemoryIndexScale == 1 && gather.MemoryDisplacement64 == 0));
        Assert.Equal(original.NextIP, body.Code[^1].NearBranchTarget);
    }

    [Theory]
    [InlineData("lodsd", new byte[] { 0xAD })]
    [InlineData("lodsq", new byte[] { 0x48, 0xAD })]
    [InlineData("rep movsq", new byte[] { 0xF3, 0x48, 0xA5 })]
    public void AStringInstructionLeavesTheComplementsOfItsPointersAlone(string name, byte[] code)
    {
        var original = Decode(code);
        Assert.True(WindowAccessTrampoline.TryBuild(in original, Table, ushort.MaxValue, out var body, out _), name);
        var used = new InstructionInfoFactory().GetInfo(original).GetUsedRegisters().Select(register => register.Register.GetFullRegister()).ToArray();
        Assert.All(body.Pointers, pointer => Assert.DoesNotContain(pointer.Complement, used));
    }

    [Theory]
    [InlineData("mov rax, fs:[0]", "segment", new byte[] { 0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0 })]
    [InlineData("mov eax, [ebx]", "32-bit address", new byte[] { 0x67, 0x8B, 0x03 })]
    [InlineData("rep movsb with ESI, EDI", "32-bit address", new byte[] { 0x67, 0xF3, 0xA4 })]
    [InlineData("vpgatherdd xmm0{k1}, [rax+xmm1]", "vector-indexed", new byte[] { 0x62, 0xF2, 0x7D, 0x09, 0x90, 0x04, 0x08 })]
    [InlineData("mov rax, [rip+0]", "instruction-relative", new byte[] { 0x48, 0x8B, 0x05, 0, 0, 0, 0 })]
    [InlineData("add rax, rbx", "no single memory operand", new byte[] { 0x48, 0x01, 0xD8 })]
    [InlineData("xlatb", "unsupported form", new byte[] { 0xD7 })]
    [InlineData("jmp far [rax]", "unsupported form", new byte[] { 0x48, 0xFF, 0x28 })]
    [InlineData("mov esp, [rax]", "partial stack pointer", new byte[] { 0x8B, 0x20 })]
    public void AFormThatIsNotModelledIsRefusedWithItsReason(string name, string reason, byte[] code)
    {
        var instruction = Decode(code);
        Assert.False(WindowAccessTrampoline.TryBuild(in instruction, Table, 0, out _, out var refusal), name);
        Assert.Contains(reason, refusal);
    }

    [Fact]
    public void ARegisterIsDeadOnlyWhenItIsOverwrittenWholeBeforeAnythingReadsIt()
    {
        static ushort Dead(Action<Assembler> emit) => WindowAccessTrampoline.FindDeadRegisters(Encode(emit), Site);

        // Written whole: 64-bit and 32-bit (which clears the upper half).
        Assert.Equal((1 << 0) | (1 << 1), Dead(c => { c.mov(rax, 1); c.mov(ecx, 2); c.ret(); }) & 0b11);
        // Read first, partly written, conditionally written, or possibly left alone.
        Assert.Equal(0, Dead(c => { c.add(rax, 1); c.mov(rax, 2); }) & 1);
        Assert.Equal(0, Dead(c => { c.mov(al, 1); c.mov(rbx, rax); }) & 1);
        Assert.Equal(0, Dead(c => c.cmove(rax, rbx)) & 1);
        Assert.Equal(0, Dead(c => c.bsf(rax, rbx)) & 1);
        // Used as an address by the instruction that overwrites it.
        Assert.Equal(0, Dead(c => c.mov(rax, __qword_ptr[rax])) & 1);
        // What is behind a branch is not known to run.
        Assert.Equal(0, Dead(c => { var away = c.CreateLabel(); c.jne(away); c.mov(rax, 1); c.Label(ref away); c.nop(); }) & 1);
        // Bytes cut off in the middle of an instruction say nothing.
        Assert.Equal(0, WindowAccessTrampoline.FindDeadRegisters([0x48, 0xB8, 0x01, 0x00], Site));
    }

    [Fact]
    public void TheLookupAddsTheTwinOffsetInsideTheWindowAndNothingElsewhere()
    {
        // The rotations and the table the trampolines use, on the addresses at every edge.
        static ulong Looked(ulong address)
        {
            var granule = (ushort)((address >> GuestAddressWindow.GranuleShift) | (address << (64 - GuestAddressWindow.GranuleShift)));
            var inside = (ulong)granule << GuestAddressWindow.GranuleShift is var start &&
                start >= GuestAddressWindow.Start && start < GuestAddressWindow.End ? 1UL : 0;
            return address + (inside << GuestAddressWindow.TwinBit);
        }

        foreach (var address in new[]
        {
            0UL, 0x7FFF_FFFFUL, 0x8_0000_0000UL, GuestAddressWindow.Start - 1, GuestAddressWindow.Start, 0x10_0000_0000UL,
            0x11_0020_0000UL, 0x20_0000_FFFFUL, GuestAddressWindow.End - 1, GuestAddressWindow.End, 0x7FFF_FFFF_FFFFUL,
        })
        {
            var expected = GuestAddressWindow.Contains(address) ? address + GuestAddressWindow.TwinOffset : address;
            Assert.Equal(expected, Looked(address));
        }

        Assert.Equal(0UL, GuestAddressWindow.Start & ((1UL << GuestAddressWindow.GranuleShift) - 1));
        Assert.Equal(0UL, GuestAddressWindow.End & ((1UL << GuestAddressWindow.GranuleShift) - 1));
    }
}
