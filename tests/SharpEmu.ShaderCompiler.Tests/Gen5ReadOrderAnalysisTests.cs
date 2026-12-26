// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

// How an ordered read's value (a GLC load or a returning GLC atomic) is followed to the branch it decides; the wait after
// the read is the acquire when it decides a branch with a GLC read behind it.
public sealed class Gen5ReadOrderAnalysisTests
{
    private const uint Resource = 4;
    private const uint VmWait = 0xBF8C3F70;

    // A poll loop (status GLC at pc 0 into v8, wait at pc 8, back to pc 0 while it reads zero, the sums behind it): a
    // scalar move between the compare and the branch keeps SCC, so the branch still decides on the polled value.
    [Fact]
    public void AScalarMoveBetweenTheCompareAndTheBranchKeepsTheDecision()
    {
        Assert.Equal([8u], Waits([
            Poll(0, "BufferLoadDword"),
            Wait(8),
            ReadFirstLane(12, 30, 8),
            Sopc(16, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            MoveScalar(20, 40, 5),
            Branch(24, "SCbranchScc1", -7),
            .. Sums(28)]));
    }

    // A two-component D16 load fills both halves of its register: the branch decides on the high half.
    [Fact]
    public void APackedD16LoadIsFollowedInBothHalves()
    {
        Assert.Equal([8u], Waits([
            Poll(0, "BufferLoadFormatD16Xy"),
            Wait(8),
            // v9 = v8's high half (SDWA src0_sel WORD_1).
            new Gen5ShaderInstruction(12, Gen5ShaderEncoding.Vop1, "VMovB32", [0u, 0u], [Gen5Operand.Vector(8)],
                [Gen5Operand.Vector(9)], new Gen5SdwaControl(6, 0, 5, 6, false, false, 0, 0, 0, false, null)),
            ReadFirstLane(20, 30, 9),
            Sopc(24, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            Branch(28, "SCbranchScc1", -8),
            .. Sums(32)]));
    }

    // A buffer store's data and a non-returning atomic's operand are read, not written (the decoder lists them as
    // destinations): the polled value they pass on is still in v8 for the compare.
    [Theory]
    [InlineData("BufferStoreDword")]
    [InlineData("BufferAtomicAdd")]
    public void AStoreOfThePolledValueKeepsIt(string opcode)
    {
        var store = BufferAccess(12, opcode, Resource, offset: 32, offsetEnabled: true, vectorData: 8) with
        {
            Destinations = [Gen5Operand.Vector(8)],
        };
        Assert.Equal([8u], Waits([
            Poll(0, "BufferLoadDword"),
            Wait(8),
            store,
            ReadFirstLane(20, 30, 8),
            Sopc(24, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            Branch(28, "SCbranchScc1", -8),
            .. Sums(32)]));
    }

    // A DPP move keeps the old value in the lanes whose source row is off: v8 still holds the polled value there.
    [Fact]
    public void ADppWriteKeepsThePolledValue()
    {
        Assert.Equal([8u], Waits([
            Poll(0, "BufferLoadDword"),
            Wait(8),
            new Gen5ShaderInstruction(12, Gen5ShaderEncoding.Vop1, "VMovB32", [0u, 0u], [Gen5Operand.Vector(20)],
                [Gen5Operand.Vector(8)], new Gen5DppControl(0x111, false, false, 0, 0, 0xF, 0x5)),
            ReadFirstLane(20, 30, 8),
            Sopc(24, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            Branch(28, "SCbranchScc1", -8),
            .. Sums(32)]));
    }

    // The last arriver (B0C4F2A65D9C3434 pc 1212-1408): a returning atomic counts the arrivals, a lane permute hands each
    // lane its count, and the lane that sees the final count reads what the others published. A permute moves values
    // between lanes and reads no memory: the count is still the atomic's value at the branch, so the wait after the
    // atomic is the acquire.
    [Theory]
    [InlineData("DsBpermuteB32")]
    [InlineData("DsPermuteB32")]
    [InlineData("DsSwizzleB32")]
    public void ALanePermuteKeepsTheLastArriversCount(string permute)
    {
        Assert.Equal([8u], Waits([
            Glc(BufferAccess(0, "BufferAtomicSub", Resource, vectorData: 8)),
            Wait(8),
            DataShare(12, permute, false, [Gen5Operand.Vector(18), Gen5Operand.Vector(8)], [9]),
            new Gen5ShaderInstruction(20, Gen5ShaderEncoding.Sopp, "SWaitcnt", [LdsWait], [], [], null),
            ReadFirstLane(24, 30, 9),
            Sopc(28, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            Branch(32, "SCbranchScc0", 5),
            .. Sums(36)]));
    }

    // An LDS read is memory: a value written there and read back is not followed (the address is not tracked).
    [Fact]
    public void AnLdsReadDoesNotCarryTheAtomicsValue()
    {
        Assert.Empty(Waits([
            Glc(BufferAccess(0, "BufferAtomicSub", Resource, vectorData: 8)),
            Wait(8),
            DataShare(12, "DsReadB32", false, [Gen5Operand.Vector(8)], [9]),
            new Gen5ShaderInstruction(20, Gen5ShaderEncoding.Sopp, "SWaitcnt", [LdsWait], [], [], null),
            ReadFirstLane(24, 30, 9),
            Sopc(28, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            Branch(32, "SCbranchScc0", 5),
            .. Sums(36)]));
    }

    // A loop that reads one GLC place until it changes, and stores nothing itself, ends only by another group's store: with
    // the value compared as it is, after a few steps of arithmetic, and with a trip limit beside it.
    [Fact]
    public void APollOfOnePlaceWaitsForAnotherGroup()
    {
        Assert.True(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            Poll(0, "BufferLoadDword"),
            Wait(8),
            Vopc(12, "VCmpEqU32", Operand(0), 8),
            Branch(16, "SCbranchVccnz", -5),
            .. Sums(20)]));
        Assert.True(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            Poll(0, "BufferLoadDword"),
            Wait(8),
            Vop2(12, "VLshrrevB32", 9, Operand(30), Gen5Operand.Vector(8)),
            ReadFirstLane(16, 30, 9),
            Sopc(20, "SCmpEqU32", Gen5Operand.Scalar(30), Operand(0)),
            Branch(24, "SCbranchScc1", -7),
            .. Sums(28)]));
        Assert.True(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            MoveScalar(0, 40, 100),
            Poll(4, "BufferLoadDword"),
            Wait(12),
            Vopc(16, "VCmpNeU32", Operand(0), 8),
            Branch(20, "SCbranchVccnz", 3),
            Sop2(24, "SSubI32", 40, Gen5Operand.Scalar(40), Operand(1)),
            Sopc(28, "SCmpLgU32", Gen5Operand.Scalar(40), Operand(0)),
            Branch(32, "SCbranchScc1", -8),
            .. Sums(36)]));
    }

    // The address is computed again on every trip from a register the loop leaves alone: still the same place.
    [Fact]
    public void AnAddressComputedAgainFromTheSameValueIsOnePlace()
    {
        Assert.True(Gen5ReadOrderAnalysis.WaitsForAnotherGroup(PollAt(Gen5Operand.Vector(1))));
        // From itself, it moves on: a walk over a list or an array, which ends by what the list holds.
        Assert.False(Gen5ReadOrderAnalysis.WaitsForAnotherGroup(PollAt(Gen5Operand.Vector(0))));

        static Gen5ShaderInstruction[] PollAt(Gen5Operand from) =>
        [
            Vop2(0, "VAddNcU32", 0, Operand(16), from),
            Poll(4, "BufferLoadDword"),
            Wait(12),
            Vopc(16, "VCmpEqU32", Operand(0), 8),
            Branch(20, "SCbranchVccnz", -6),
            .. Sums(24),
        ];
    }

    // Loops that are no wait: a read that is not coherent, a trip count that alone ends the loop, a loop that stores (it may
    // be what changes the place), a compare-and-swap that retries its own update, and no loop at all.
    [Fact]
    public void LoopsThatEndByTheirOwnWorkDoNotWait()
    {
        Assert.False(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            BufferAccess(0, "BufferLoadDword", Resource, offset: 16, offsetEnabled: true, vectorData: 8),
            Wait(8),
            Vopc(12, "VCmpEqU32", Operand(0), 8),
            Branch(16, "SCbranchVccnz", -5),
            .. Sums(20)]));
        Assert.False(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            MoveScalar(0, 40, 100),
            Poll(4, "BufferLoadDword"),
            Wait(12),
            Sop2(16, "SSubI32", 40, Gen5Operand.Scalar(40), Operand(1)),
            Sopc(20, "SCmpLgU32", Gen5Operand.Scalar(40), Operand(0)),
            Branch(24, "SCbranchScc1", -6),
            .. Sums(28)]));
        Assert.False(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            Poll(0, "BufferLoadDword"),
            Wait(8),
            BufferAccess(12, "BufferStoreDword", Resource, offset: 16, offsetEnabled: true, vectorData: 9),
            Vopc(20, "VCmpEqU32", Operand(0), 8),
            Branch(24, "SCbranchVccnz", -7),
            .. Sums(28)]));
        Assert.False(Gen5ReadOrderAnalysis.WaitsForAnotherGroup([
            Poll(0, "BufferAtomicCmpswap"),
            Wait(8),
            Vopc(12, "VCmpNeU32", Gen5Operand.Vector(9), 8),
            Branch(16, "SCbranchVccnz", -5),
            .. Sums(20)]));
        Assert.False(Gen5ReadOrderAnalysis.WaitsForAnotherGroup(Sums(0)));
    }

    // S_WAITCNT LGKMCNT(0) alone (VMCNT and EXPCNT at their maximum).
    private const uint LdsWait = 0xBF8CC07F;

    private static uint[] Waits(Gen5ShaderInstruction[] instructions) =>
        Gen5ReadOrderAnalysis.AcquireWaits(instructions).Order().ToArray();

    private static Gen5ShaderInstruction Poll(uint pc, string opcode) =>
        Glc(BufferAccess(pc, opcode, Resource, offset: 16, offsetEnabled: true, vectorData: 8));

    // The sums (GLC, x4), a wait and a store of what was read.
    private static Gen5ShaderInstruction[] Sums(uint pc) =>
    [
        Glc(BufferAccess(pc, "BufferLoadDwordx4", Resource, offsetEnabled: true, vectorData: 12, dwords: 4)),
        Wait(pc + 8),
        BufferAccess(pc + 12, "BufferStoreDwordx4", Resource, offset: 64, offsetEnabled: true, vectorData: 12, dwords: 4),
        EndProgram(pc + 20),
    ];

    private static Gen5ShaderInstruction Glc(Gen5ShaderInstruction instruction) =>
        instruction with { Control = ((Gen5BufferMemoryControl)instruction.Control!) with { Glc = true } };

    private static Gen5ShaderInstruction Wait(uint pc) => new(pc, Gen5ShaderEncoding.Sopp, "SWaitcnt", [VmWait], [], [], null);
}
