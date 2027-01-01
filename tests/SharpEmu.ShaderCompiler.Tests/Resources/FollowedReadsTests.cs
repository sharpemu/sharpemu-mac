// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using System.Linq;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

/// <summary>
/// A program that walks a list - pointers in its table, a count beside them, an object with V#s of its own behind each - has
/// every read of it found for a dispatch (FollowedReads); a read that cannot be followed leaves all of them unknown.
/// </summary>
public sealed class FollowedReadsTests
{
    private const ulong Table = 0x1000;
    private const int Count = 0x10;
    private const int List = 0x18;
    private const uint Objects = 0x2000;
    private const uint ObjectBytes = 0x100;
    private const uint Buffers = 0x10_0000;

    // for (s3 = 0; s3 < [table + 0x10]; s3++) { object = [table + 0x18 + s3 * 8]; load [V# at object + 0x88]; load [object + 0xAC]; }
    // written: the first load of the V#'s buffer is a store. rounds: how often the whole loop stands in the program. mask: it
    // also reads a word of the table at an offset the buffer gives.
    internal static Gen5ShaderProgram Walker(uint guardRegister = 3, bool written = false, int rounds = 1, bool mask = false)
    {
        var instructions = new List<Gen5ShaderInstruction>();
        uint pc = 0;
        void Add(Gen5ShaderInstruction instruction)
        {
            instructions.Add(instruction);
            pc += (uint)instruction.Words.Count * sizeof(uint);
        }

        for (var round = 0; round < rounds; round++)
        {
            Add(MoveScalar(pc, 3, 0));
            var header = pc;
            Add(ScalarLoad(pc, 0, destination: 10, immediateOffset: Count));
            Add(Sopc(pc, "SCmpLtU32", Gen5Operand.Scalar(guardRegister), Gen5Operand.Scalar(10)));
            var exit = instructions.Count;
            Add(Branch(pc, "SCbranchScc0", 0));
            Add(Sop2(pc, "SLshl3AddU32", 12, Gen5Operand.Scalar(3), Operand(List)));
            Add(ScalarLoad(pc, 0, destination: 14, count: 2, dynamicOffsetRegister: 12));
            Add(ScalarLoad(pc, 14, destination: 4, count: 4, immediateOffset: 0x88));
            Add(written ? BufferStore(pc, 4) : ScalarBufferLoad(pc, 4, destination: 20));
            Add(ScalarLoad(pc, 14, destination: 21, immediateOffset: 0xAC));
            if (mask) Add(ScalarLoad(pc, 0, destination: 22, immediateOffset: 0x140, dynamicOffsetRegister: 20));
            Add(Sop2(pc, "SAddU32", 3, Gen5Operand.Scalar(3), Operand(1)));
            Add(Branch(pc, "SBranch", (short)(((int)header - (int)(pc + 4)) / 4)));
            var branch = instructions[exit];
            instructions[exit] = Branch(branch.Pc, "SCbranchScc0", (short)(((int)pc - (int)(branch.Pc + 4)) / 4));
        }

        Add(EndProgram(pc));
        return Program([.. instructions]);
    }

    internal static TestWordMemory Memory(uint count, uint listed = 8)
    {
        var memory = new TestWordMemory { Base = Table, Words = new uint[0x1000] };
        memory.At(Table + Count) = count;
        for (var index = 0u; index < listed; index++)
        {
            var at = Objects + (index * ObjectBytes);
            memory.At(Table + List + (index * 8)) = at;
            memory.At(at + 0x88) = Buffers + (index * 0x1_0000);
            memory.At(at + 0x8C) = 16u << 16;
            memory.At(at + 0x90) = 4 + index;
        }

        return memory;
    }

    private static List<GuestSpan>? Resolve(ShaderResourcePlan plan, TestWordMemory memory)
    {
        var reads = new List<GuestSpan>();
        return plan.FollowedReads!.TryResolve(plan, Inputs([(uint)Table, 0], memory.Read, memory.Read), reads) ? reads : null;
    }

    [Fact]
    public void EveryObjectOfTheListAndItsBufferIsFound()
    {
        var plan = Extract(Walker());
        Assert.False(plan.DeviceAddressReadsBounded);
        Assert.NotNull(plan.FollowedReads);

        // The pointers of the list, the words [0x88, 0xB0) of each object, and the buffer its V# names: 16 bytes a record. The
        // count is no read of the shader's: the host evaluates it into the resource table.
        Assert.Equal(
            [
                new GuestSpan(Table + List, 24),
                new GuestSpan(0x2088, 0x28), new GuestSpan(0x2188, 0x28), new GuestSpan(0x2288, 0x28),
                new GuestSpan(Buffers, 64), new GuestSpan(Buffers + 0x1_0000, 80), new GuestSpan(Buffers + 0x2_0000, 96),
            ],
            Resolve(plan, Memory(3))!);
        Assert.Empty(Resolve(plan, Memory(0))!);
    }

    // A read nothing else depends on, whose offset cannot be told: it stays within 32 bits of its base.
    [Fact]
    public void AnOffsetThatCannotBeListedReachesTheWindowBehindItsBase()
    {
        // The window takes in everything else that lies in it, here the objects and their buffers.
        var reads = Resolve(Extract(Walker(mask: true)), Memory(3))!;
        Assert.Equal([new GuestSpan(Table + List, 24), new GuestSpan(Table + 0x140, (1ul << 32) + 3)], reads);

        // Objects and buffers before the table keep their own.
        var memory = new TestWordMemory { Base = 0x1000, Words = new uint[0x4000] };
        const ulong table = 0x8000;
        memory.At(table + Count) = 1;
        memory.At(table + List) = 0x2000;
        memory.At(0x2088) = 0x3000;
        memory.At(0x208C) = 16u << 16;
        memory.At(0x2090) = 4;
        reads.Clear();
        var plan = Extract(Walker(mask: true));
        Assert.True(plan.FollowedReads!.TryResolve(plan, Inputs([(uint)table, 0], memory.Read, memory.Read), reads));
        Assert.Equal([new GuestSpan(0x2088, 0x28), new GuestSpan(0x3000, 64), new GuestSpan(table + List, 8), new GuestSpan(table + 0x140, (1ul << 32) + 3)], reads);
    }

    [Fact]
    public void AListWalkedByTwoLoopsIsReadOnce()
    {
        var (once, twice) = (Extract(Walker()), Extract(Walker(rounds: 2)));
        Assert.Equal(once.FollowedReads!.RootCount, twice.FollowedReads!.RootCount);
        var (first, second) = (Memory(5), Memory(5));
        Assert.Equal(Resolve(once, first)!, Resolve(twice, second)!);
        Assert.Equal(first.Reads, second.Reads);
    }

    [Fact]
    public void ANullPointerIsNoRead()
    {
        var memory = Memory(3);
        memory.At(Table + List + 8) = 0;
        var reads = Resolve(Extract(Walker()), memory)!;
        Assert.Equal(5, reads.Count);
        Assert.DoesNotContain(reads, span => span.Address is 0x2188 or Buffers + 0x1_0000);
    }

    [Theory]
    [InlineData(Table + Count)] // The loop's limit.
    [InlineData(Table + List + 8)] // A pointer.
    [InlineData(0x2190ul)] // A word of a V#.
    public void AWordThatCannotBeReadLeavesTheReadsUnknown(ulong refused)
    {
        var memory = Memory(3);
        memory.FailAddress = refused;
        Assert.Null(Resolve(Extract(Walker()), memory));
    }

    [Fact]
    public void TooManyRoundsOrABufferPastTheAddressSpaceLeaveTheReadsUnknown()
    {
        var plan = Extract(Walker());
        Assert.Null(Resolve(plan, Memory(DeviceAddressRangePlanner.MaxDescriptorTableEntries + 1)));

        var memory = Memory(3);
        memory.At(0x218C) = 0x3FFF_FFFFu;
        memory.At(0x2190) = uint.MaxValue;
        Assert.Null(Resolve(plan, memory));
    }

    [Fact]
    public void AListWithoutAProvenBoundOrWithAStoreIsNotFollowed()
    {
        Assert.Null(Extract(Walker(guardRegister: 11)).FollowedReads);
        Assert.Null(Extract(Walker(written: true)).FollowedReads);
    }

    // Nothing is missing from a program whose places the plan has all: it has nothing to follow.
    [Fact]
    public void AProgramWithoutUnplacedReadsHasNone() =>
        Assert.Null(Extract(Program(ScalarLoad(0, 0, 4, 4, 16), ScalarBufferLoad(8, 4, 20), EndProgram(16))).FollowedReads);
}
