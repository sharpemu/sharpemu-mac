// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

/// <summary>
/// The nested-mask rules of <see cref="Gen5LaneObservationAnalysis"/> (nestedMasks): which guarded writes under a
/// narrowed EXEC they free, and every condition under which a write keeps its guard with them on.
/// </summary>
public sealed class Gen5LaneObservationNestedMaskTests
{
    private const uint Exec = 126;
    private const uint Vcc = 106;

    private readonly List<Gen5ShaderInstruction> _instructions = [];
    private uint _pc;

    private uint Add(Gen5ShaderInstruction instruction)
    {
        var pc = _pc;
        _instructions.Add(instruction with { Pc = pc });
        _pc += 8;
        return pc;
    }

    // A one-word SOPP branch from the next pc to target (pcs are 8 apart, so the offset is odd).
    private uint BranchTo(string opcode, uint target) =>
        Add(Branch(0, opcode, checked((short)(((long)target - (_pc + 4)) / 4))));

    private Gen5VectorObservationPlan Analyze(bool nestedMasks)
    {
        var instructions = _instructions.Append(EndProgram(_pc)).ToArray();
        var plan = Gen5LaneObservationAnalysis.Analyze(Program(instructions), wave32: false, trackLaneSpills: true,
            trackWholeWave: true, nestedMasks);
        Assert.NotNull(plan);
        return plan;
    }

    private bool Unobserved(uint pc, uint register, bool nestedMasks = true) =>
        Analyze(nestedMasks).UnobservedWrites(pc).Contains(register);

    // The bounds check of a compute kernel: EXEC narrows and is never restored.
    private void NarrowForGood() => Add(Vopc(0, "VCmpxLeU32", Operand(40), 1));

    private void SaveExec(uint register) => Add(Sop1(0, "SMovB64", register, Gen5Operand.Scalar(Exec)));

    private void NarrowInner() => Add(Vopc(0, "VCmpxLeU32", Operand(20), 2));

    private void RestoreExec(uint register) => Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(register)));

    private uint Write(uint register, uint source = 2) => Add(Vop2(0, "VAddU32", register, Operand(1), Gen5Operand.Vector(source)));

    private void Read(uint register) => Add(Vop2(0, "VAddU32", 9, Operand(1), Gen5Operand.Vector(register)));

    // ---- Writes the rules free ----

    // An outer-region write whose register an inner if (save / narrow / restore) passes through: no lane the
    // bounds check turned off reads it, but the save of the inner if's mask used to turn the restore's tag
    // into "any lane".
    [Fact]
    public void AnOuterWriteAroundAnInnerIf_IsUnobserved_OnlyWithTheNestedRules()
    {
        NarrowForGood();
        var outer = Write(6);
        SaveExec(20);
        NarrowInner();
        Write(5);
        RestoreExec(20);
        Read(6);

        Assert.True(Unobserved(outer, 6));
        Assert.False(Unobserved(outer, 6, nestedMasks: false));
    }

    // The other ways a compiler copies EXEC (or a subset of it) before narrowing.
    [Theory]
    [InlineData("SAndB64", true)]
    [InlineData("SAndB64", false)]
    [InlineData("SAndn2B64", true)]
    [InlineData("SCselectB64", true)]
    public void ASaveOfASubsetOfExec_EndsTheRestoresTag(string opcode, bool execFirst)
    {
        NarrowForGood();
        var outer = Write(6);
        var exec = Gen5Operand.Scalar(Exec);
        var other = opcode == "SCselectB64" ? new Gen5Operand(Gen5OperandKind.EncodedConstant, 128) : Gen5Operand.Scalar(30);
        Add(Sop2(0, opcode, 20, execFirst ? exec : other, execFirst ? other : exec));
        NarrowInner();
        Write(5);
        RestoreExec(20);
        Read(6);

        Assert.True(Unobserved(outer, 6));
    }

    // An image instruction without implicit derivatives reads its address in its own lane only.
    [Theory]
    [InlineData("ImageLoad")]
    [InlineData("ImageSampleLz")]
    [InlineData("ImageSampleL")]
    [InlineData("ImageSampleCLz")]
    [InlineData("ImageSampleD")]
    [InlineData("ImageGather4Lz")]
    public void AnImageAddressWithoutDerivatives_IsReadByItsOwnLaneOnly(string opcode)
    {
        NarrowForGood();
        var address = Write(40);
        Add(Image(0, opcode, 8, samplerRegister: 12, dimension: 1, vectorAddress: 40));

        Assert.True(Unobserved(address, 40));
        Assert.False(Unobserved(address, 40, nestedMasks: false));
    }

    // THEN writes a temporary that ELSE writes again before reading it: the ELSE lanes never see THEN's value.
    [Fact]
    public void AThenTemporaryTheElseOverwrites_IsUnobserved()
    {
        NarrowForGood();
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        var then = Write(5);
        Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
        Write(5, source: 3);
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));
        Read(5);

        Assert.True(Unobserved(then, 5));
        Assert.False(Unobserved(then, 5, nestedMasks: false));
    }

    // ---- Writes that keep their guard with the rules on ----

    // Region exit: the lanes the inner if left out read the old value once EXEC is restored.
    [Fact]
    public void AValueReadAfterTheRegionExit_StaysObserved()
    {
        NarrowForGood();
        SaveExec(20);
        NarrowInner();
        var inner = Write(5);
        RestoreExec(20);
        Read(5);

        Assert.False(Unobserved(inner, 5));
    }

    // ELSE branch: the ELSE lanes read THEN's register before writing it.
    [Theory]
    [InlineData("SAndn2B64")]
    [InlineData("SXorB64")]
    public void AValueTheElseReads_StaysObserved(string elseOpcode)
    {
        NarrowForGood();
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        var then = Write(5);
        Add(Sop2(0, elseOpcode, Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
        Read(5);
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));

        Assert.False(Unobserved(then, 5));
    }

    // ELSE branch: THEN's value is read after the join by the THEN lanes, so the ELSE write keeps the guard.
    [Fact]
    public void AnElseWriteTheThenLanesReadAfterTheJoin_StaysObserved()
    {
        NarrowForGood();
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Write(5);
        Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
        var otherSide = Write(5, source: 3);
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));
        Read(5);

        Assert.False(Unobserved(otherSide, 5));
    }

    // Loop-carried register: a lane the inner if skips in one iteration reads the register at the top of the next.
    [Fact]
    public void ALoopCarriedRegister_StaysObserved()
    {
        NarrowForGood();
        var head = _pc;
        Read(5);
        SaveExec(20);
        NarrowInner();
        var inner = Write(5);
        RestoreExec(20);
        Add(Sopc(0, "SCmpLgU32", Gen5Operand.Scalar(30), Operand(0)));
        BranchTo("SCbranchScc1", head);

        Assert.False(Unobserved(inner, 5));
    }

    // Loop exit: lanes that left the loop in an earlier iteration read the register after EXEC is restored.
    [Fact]
    public void AValueReadAtTheLoopExit_StaysObserved()
    {
        NarrowForGood();
        SaveExec(20);
        var head = _pc;
        var body = Write(5);
        Add(Vopc(0, "VCmpEqU32", Operand(3), 5));
        Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(Vcc)));
        BranchTo("SCbranchExecnz", head);
        RestoreExec(20);
        Read(5);

        Assert.False(Unobserved(body, 5));
    }

    // Cross-lane reads: a DPP move or a sample with implicit derivatives reads other lanes' registers.
    [Fact]
    public void ADppReadOfTheRegister_StaysObserved()
    {
        NarrowForGood();
        SaveExec(20);
        NarrowInner();
        var inner = Write(5);
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop1, "VMovB32", [0u, 0u], [Gen5Operand.Vector(5)], [Gen5Operand.Vector(7)],
            new Gen5DppControl(0x111, false, false, 0, 0, 0xF, 0xF)));
        RestoreExec(20);

        Assert.False(Unobserved(inner, 5));
    }

    [Theory]
    [InlineData("ImageSample")]
    [InlineData("ImageSampleB")]
    [InlineData("ImageSampleCCl")]
    [InlineData("ImageGather4")]
    [InlineData("ImageGetLod")]
    public void AnImageAddressWithImplicitDerivatives_StaysObserved(string opcode)
    {
        NarrowForGood();
        var address = Write(40);
        Add(Image(0, opcode, 8, samplerRegister: 12, dimension: 1, vectorAddress: 40));

        Assert.False(Unobserved(address, 40));
    }

    // Mask restore: EXEC comes back from a pair saved before the bounds check, waking lanes it turned off.
    [Fact]
    public void ARestoreOfAMaskSavedBeforeTheNarrowing_StaysObserved()
    {
        SaveExec(20);
        NarrowForGood();
        var write = Write(5);
        RestoreExec(20);
        Read(5);

        Assert.False(Unobserved(write, 5));
    }

    // A pair that is not a subset of EXEC (here another mask, or EXEC with other lanes or'ed in) does not end
    // the tag; the lanes it bounds stay unknown.
    [Theory]
    [InlineData("SMovB64")]
    [InlineData("SOrB64")]
    [InlineData("SAndn2B64Reversed")]
    [InlineData("SCselectB64Other")]
    [InlineData("SAndB64NoExec")]
    [InlineData("SMovB64AllLanes")]
    public void AWriteOfThePairThatIsNotASubsetOfExec_KeepsTheTag(string form)
    {
        NarrowForGood();
        var outer = Write(6);
        var exec = Gen5Operand.Scalar(Exec);
        var other = Gen5Operand.Scalar(30);
        Add(form switch
        {
            "SMovB64" => Sop1(0, "SMovB64", 20, other),
            "SOrB64" => Sop2(0, "SOrB64", 20, exec, other),
            "SAndn2B64Reversed" => Sop2(0, "SAndn2B64", 20, other, exec),
            "SAndB64NoExec" => Sop2(0, "SAndB64", 20, other, Gen5Operand.Scalar(Vcc)),
            "SMovB64AllLanes" => Sop1(0, "SMovB64", 20, new Gen5Operand(Gen5OperandKind.EncodedConstant, 193)),
            _ => Sop2(0, "SCselectB64", 20, exec, other),
        });
        NarrowInner();
        Write(5);
        RestoreExec(20);
        Read(6);

        Assert.False(Unobserved(outer, 6));
    }

    // Two inner ifs in a row: lanes the first left out and the second left out too read the first's register
    // at the end, so the first's write keeps its guard. The second if's save ends its restore's tag; what its
    // lanes read must come back through Live at its narrowing, or the first restore never learns of it.
    [Fact]
    public void ASecondInnerIfPassesTheReadBackToTheFirst()
    {
        NarrowForGood();
        SaveExec(24);
        NarrowInner();
        var first = Write(5);
        RestoreExec(24);
        SaveExec(20);
        Add(Vopc(0, "VCmpxLeU32", Operand(30), 3));
        Write(5, source: 3);
        RestoreExec(20);
        Read(5);

        Assert.False(Unobserved(first, 5));
    }

    // A 32-bit copy of EXEC_LO in a wave64 is half a mask: no subset of EXEC.
    [Fact]
    public void AHalfWidthCopyOfExecInAWave64_KeepsTheTag()
    {
        NarrowForGood();
        var outer = Write(6);
        Add(Sop1(0, "SMovB32", 20, Gen5Operand.Scalar(Exec)));
        NarrowInner();
        Write(5);
        RestoreExec(20);
        Read(6);

        Assert.False(Unobserved(outer, 6));
    }

    // The save ends only its own pair's tag: a restore from another pair still wakes its lanes.
    [Fact]
    public void ASaveIntoAnotherPair_KeepsTheRestoresTag()
    {
        NarrowForGood();
        var outer = Write(6);
        SaveExec(22);
        NarrowInner();
        Write(5);
        RestoreExec(20);
        Read(6);

        Assert.False(Unobserved(outer, 6));
    }

    // An OR into EXEC (an ENDIF) is no ELSE: a tag on its source after it is about lanes that were off.
    [Fact]
    public void AnEndifIsNoElse()
    {
        NarrowForGood();
        SaveExec(20);
        NarrowInner();
        var inner = Write(5);
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));
        Read(5);

        Assert.False(Unobserved(inner, 5));
    }
}
