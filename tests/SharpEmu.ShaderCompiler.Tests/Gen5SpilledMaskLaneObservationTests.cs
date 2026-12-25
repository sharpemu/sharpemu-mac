// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

/// <summary>
/// The spilledMasks rules of <see cref="Gen5LaneObservationAnalysis"/> in a 32-lane wave, each with a program that must
/// keep its guard. Every program writes v10 under a narrowed EXEC, and the lanes that are off read it later or not.
/// Gen5LaneObservationNestedMaskFuzzTests runs random programs with the same operations on a lane simulator.
/// </summary>
public sealed class Gen5SpilledMaskLaneObservationTests
{
    private const uint Exec = 126;
    private const uint Vcc = 106;
    private const uint VccHi = 107;
    private const uint M0 = 124;

    private static readonly Gen5Vop3Control NoModifiers = new(0, 0, 0, false, 0, null);

    private readonly List<Gen5ShaderInstruction> _instructions = [];
    private uint _pc;

    private uint Add(Gen5ShaderInstruction instruction)
    {
        var pc = _pc;
        _instructions.Add(instruction with { Pc = pc });
        _pc += 8;
        return pc;
    }

    private static Gen5Operand S(uint register) => Gen5Operand.Scalar(register);

    private void Save(uint mask) => Add(Sop1(0, "SMovB32", mask, S(Exec)));

    private void Restore(uint mask) => Add(Sop1(0, "SMovB32", Exec, S(mask)));

    private void Narrow(uint register = 1) => Add(Vopc(0, "VCmpxLeU32", Operand(20), register));

    private void Compare() => Add(Vopc(0, "VCmpLeU32", Operand(20), 1));

    private uint Write(uint register, uint source = 2) => Add(Vop2(0, "VAddU32", register, Operand(1), Gen5Operand.Vector(source)));

    private void Read(uint register) => Write(9, register);

    private void Park(uint mask, uint vector, uint lane) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop3, "VWritelaneB32", [0u, 0u], [S(mask), Operand(lane)], [Gen5Operand.Vector(vector)], NoModifiers));

    private void Reload(uint mask, uint vector, uint lane) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop3, "VReadlaneB32", [0u, 0u], [Gen5Operand.Vector(vector), Operand(lane)], [S(mask)], NoModifiers));

    private uint FirstLane(uint scalar, uint vector) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop1, "VReadfirstlaneB32", [0u], [Gen5Operand.Vector(vector)], [S(scalar)], null));

    private bool Unobserved(uint pc, uint register, bool spilled = true, bool singleWrites = true, Dictionary<uint, uint[]>? offsets = null)
    {
        var plan = Gen5LaneObservationAnalysis.Analyze(Program([.. _instructions, EndProgram(_pc)]), wave32: true, trackLaneSpills: true,
            trackWholeWave: true, nestedMasks: true, exactLanes: true, spilledMasks: spilled, relativeOffsets: offsets, singleWrites: singleWrites);
        return plan is not null && plan.UnobservedWrites(pc).Contains(register);
    }

    // An outer region saved under a narrowed EXEC, an inner one that ends with a restore, and a read after it.
    // The first write of v10 is outside the outer region, where the lanes off never read it.
    [Theory]
    [InlineData(0u, true)]   // parked and reloaded from the same lane
    [InlineData(1u, false)]  // the reload is of another lane, whose value nothing here wrote
    public void AMaskParkedInAVgprLane_IsFollowed(uint reloaded, bool free)
    {
        Narrow();
        var write = Write(10);
        Save(20);
        Park(20, 30, 0);
        Narrow(3);
        Add(Sop1(0, "SMovB32", 20, S(40)));
        Reload(22, 30, reloaded);
        Restore(22);
        Read(10);

        Assert.Equal(free, Unobserved(write, 10));
        Assert.False(Unobserved(write, 10, spilled: false));
    }

    [Fact]
    public void AParkedMask_IsLostWhenItsVgprIsWritten()
    {
        Narrow();
        var write = Write(10);
        Save(20);
        Park(20, 30, 0);
        Narrow(3);
        Write(30);
        Reload(22, 30, 0);
        Restore(22);
        Read(10);

        Assert.False(Unobserved(write, 10));
    }

    [Fact]
    public void AMaskInVccHi_SurvivesACompare()
    {
        Narrow();
        var write = Write(10);
        Save(VccHi);
        Narrow(3);
        Compare();
        Restore(VccHi);
        Read(10);

        Assert.True(Unobserved(write, 10));
        Assert.False(Unobserved(write, 10, singleWrites: false));
    }

    [Fact]
    public void AMaskInVccHi_IsLostWhenItIsWritten()
    {
        Narrow();
        var write = Write(10);
        Save(VccHi);
        Narrow(3);
        Add(Sop1(0, "SMovB32", VccHi, S(40)));
        Restore(VccHi);
        Read(10);

        Assert.False(Unobserved(write, 10));
    }

    // S_AND_SAVEEXEC s20, s21; ...; S_ANDN2 EXEC, s20, s21: the lanes turned on are those of s20.
    [Theory]
    [InlineData("SAndn2B32")]
    [InlineData("SAndB32")]
    public void ExecMadeOfTwoMasks_WakesLanesOfTheFirst(string opcode)
    {
        Narrow();
        var write = Write(10);
        Add(Sop1(0, "SAndSaveexecB32", 20, S(21)));
        Write(11);
        Add(Sop2(0, opcode, Exec, S(20), S(21)));
        Read(10);

        Assert.True(Unobserved(write, 10));
        Assert.False(Unobserved(write, 10, spilled: false));
    }

    [Fact]
    public void AWriteBeforeALaneOfTheMaskTurnsOff_StaysGuarded()
    {
        Save(20);
        Narrow();
        var write = Write(10);
        Add(Sop2(0, "SAndn2B32", Exec, S(20), S(21)));
        Read(10);

        Assert.False(Unobserved(write, 10));
    }

    // A reduction over the whole wave inside the outer region: v10 is read after the outer restore only.
    private uint Reduction(Action? inSection = null)
    {
        Narrow();
        var write = Write(10);
        Save(20);
        Narrow(3);
        Write(5);
        Add(Sop1(0, "SOrn2SaveexecB32", Vcc, S(Exec)));
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop2, "VCndmaskB32", [0u], [Operand(0), Gen5Operand.Vector(5)], [Gen5Operand.Vector(6)], null));
        inSection?.Invoke();
        Restore(Vcc);
        Read(6);
        Restore(20);
        Read(10);
        return write;
    }

    [Fact]
    public void AWholeWaveSection_KeepsWhatAnOuterMaskBounds()
    {
        var write = Reduction();

        Assert.True(Unobserved(write, 10));
        Assert.False(Unobserved(write, 10, spilled: false));
    }

    [Fact]
    public void AWholeWaveSection_ThatReplacesTheOuterMaskOrReadsTheRegister_KeepsTheGuard()
    {
        Assert.False(Unobserved(Reduction(() => Add(Sop1(0, "SMovB32", 20, S(40)))), 10));

        _instructions.Clear();
        Assert.False(Unobserved(Reduction(() => Read(10)), 10));
    }

    // v5 goes into the reduction only from the lanes that were on; the others take the identity.
    [Theory]
    [InlineData(Vcc, true)]
    [InlineData(40u, false)] // the mask is not the one the section saved
    public void AReductionsIdentity_LeavesTheValueOfTheOtherLanesUnread(uint mask, bool free)
    {
        Narrow();
        var write = Write(5);
        Add(Sop1(0, "SOrn2SaveexecB32", Vcc, S(Exec)));
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop3, "VCndmaskB32", [0u, 0u], [Operand(0), Gen5Operand.Vector(5), S(mask)], [Gen5Operand.Vector(6)], NoModifiers));
        Restore(Vcc);
        Read(6);

        Assert.Equal(free, Unobserved(write, 5));
        Assert.False(Unobserved(write, 5, spilled: false));
    }

    // With a lane on, a first-lane read reads that lane; with none it reads lane 0.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFirstLaneRead_ReadsARunningLane_WhenExecIsNotZero(bool skipped)
    {
        Narrow();
        if (skipped)
        {
            Add(Branch(0, "SCbranchExecz", 5));
        }

        var write = Write(10);
        FirstLane(40, 10);

        Assert.Equal(skipped, Unobserved(write, 10));
        Assert.False(Unobserved(write, 10, spilled: false));
    }

    [Fact]
    public void AWaterfallLoop_RunsWithALaneOn()
    {
        Narrow();
        var skip = Add(Branch(0, "SCbranchExecz", 0));
        var write = Write(10);
        Save(20);
        Save(21);
        var head = FirstLane(40, 10);
        Add(Vopc(0, "VCmpxEqU32", S(40), 10));
        Write(11);
        Add(Sop2(0, "SAndn2B32", 21, S(21), S(Exec)));
        Restore(21);
        Add(Branch(0, "SCbranchScc1", checked((short)(((long)head - (_pc + 4)) / 4))));
        Restore(20);
        var end = _pc;
        _instructions[(int)(skip / 8)] = Branch(skip, "SCbranchExecz", checked((short)((end - (skip + 4)) / 4)));

        Assert.True(Unobserved(write, 10));

        // Without the branch on SCC's own mask nothing says a lane is left.
        var compare = _instructions.FindIndex(instruction => instruction.Opcode == "SAndn2B32");
        _instructions.Insert(compare + 2, Sopc(0, "SCmpLgU32", S(41), Operand(0)));
        for (var index = compare + 2; index < _instructions.Count; index++)
        {
            _instructions[index] = _instructions[index] with { Pc = (uint)index * 8 };
        }

        _pc += 8;
        var back = _instructions.FindIndex(instruction => instruction.Opcode == "SCbranchScc1");
        _instructions[back] = Branch((uint)back * 8, "SCbranchScc1", checked((short)(((long)head - ((back * 8) + 4)) / 4)));
        _instructions[(int)(skip / 8)] = Branch(skip, "SCbranchExecz", checked((short)((_pc - (skip + 4)) / 4)));
        Assert.False(Unobserved(write, 10));
    }

    [Fact]
    public void ARelativeRead_ReadsOnlyWhatM0CanReach()
    {
        Save(20);
        Narrow();
        var write = Write(10);
        Restore(20);
        var move = Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop1, "VMovrelsB32", [0u], [Gen5Operand.Vector(7), S(M0)], [Gen5Operand.Vector(8)], null));

        Assert.True(Unobserved(write, 10, offsets: new() { [move] = [0, 1, 2] }));
        Assert.False(Unobserved(write, 10, offsets: new() { [move] = [0, 3] }));
        Assert.False(Unobserved(write, 10));
    }
}
