// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5MoveRelativeOffsetsTests
{
    private const uint M0 = 124;
    private const uint Five = 133;
    private const uint Seven = 135;

    private readonly List<Gen5ShaderInstruction> _program = [];
    private uint _pc;

    private uint Add(string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] destinations, Gen5Operand[] sources, uint word = 0)
    {
        var pc = _pc;
        _program.Add(new Gen5ShaderInstruction(pc, encoding, opcode, [word], sources, destinations, null));
        _pc += 4;
        return pc;
    }

    private uint Scalar(string opcode, uint destination, params Gen5Operand[] sources) =>
        Add(opcode, Gen5ShaderEncoding.Sop2, [Gen5Operand.Scalar(destination)], sources);

    private uint MoveRelative() =>
        Add("VMovrelsB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(40)], [Gen5Operand.Vector(4), Gen5Operand.Scalar(M0)]);

    private uint Branch(string opcode, uint targetPc) =>
        Add(opcode, Gen5ShaderEncoding.Sopp, [], [], 0xBF820000u | (ushort)(short)((int)(targetPc - _pc - 4) / 4));

    private IReadOnlyDictionary<uint, uint[]> Analyze(
        Func<uint, uint, bool>? writeCoversRead = null, bool selects = false, bool compares = false) =>
        Gen5MoveRelativeOffsets.Analyze(new Gen5ShaderProgram(0x1000, _program), writeCoversRead, selects, compares);

    private static Gen5Operand Constant(uint encoded) => new(Gen5OperandKind.EncodedConstant, encoded);

    private const uint Two = 130;
    private const uint Three = 131;
    private const uint Four = 132;

    private uint Vector(string opcode, uint destination, params Gen5Operand[] sources) =>
        Add(opcode, sources.Length == 3 ? Gen5ShaderEncoding.Vop3 : Gen5ShaderEncoding.Vop2, [Gen5Operand.Vector(destination)], sources);

    // v11 = 3 * bfe(v5, 4, 2), then a waterfall loop: M0 = readfirstlane(v11), V_CMPX narrows EXEC to the lanes with
    // that value, the relative move runs for them, and the loop repeats while lanes remain. Returns the move's pc.
    private uint WaterfallOverAPerLaneIndex(Action? body = null)
    {
        Vector("VBfeU32", 10, Gen5Operand.Vector(5), Constant(Four), Constant(Two));
        Vector("VMulU32U24", 11, Constant(Three), Gen5Operand.Vector(10));
        return Waterfall(body);
    }

    private uint Waterfall(Action? body = null)
    {
        Scalar("SMovB64", 2, Gen5Operand.Scalar(126));
        var head = Add("VReadfirstlaneB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Scalar(4)], [Gen5Operand.Vector(11)]);
        Add("VCmpxEqU32", Gen5ShaderEncoding.Vopc, [], [Gen5Operand.Scalar(4), Gen5Operand.Vector(11)]);
        Scalar("SMovB32", M0, Gen5Operand.Scalar(4));
        var move = MoveRelative();
        body?.Invoke();
        Scalar("SAndn2B64", 2, Gen5Operand.Scalar(2), Gen5Operand.Scalar(126));
        Scalar("SMovB64", 126, Gen5Operand.Scalar(2));
        var pc = _pc;
        Add("SCbranchScc1", Gen5ShaderEncoding.Sopp, [], [], 0xBF850000u | (ushort)(short)((int)(head - pc - 4) / 4));
        return move;
    }

    // if (s8 op bound) { m0 = 3 * s8; move }, or with the branch taken into the move; s8 comes from memory.
    private uint MoveAfterATest(string compare, bool registerFirst, uint bound, bool taken, Action? between = null)
    {
        Gen5Operand index = Gen5Operand.Scalar(8), constant = new(Gen5OperandKind.LiteralConstant, bound);
        Add(compare, Gen5ShaderEncoding.Sopc, [], registerFirst ? [index, constant] : [constant, index]);
        between?.Invoke();
        Branch(taken ? "SCbranchScc1" : "SCbranchScc0", _pc + (taken ? 8u : 16u));
        if (taken)
        {
            Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        }

        Scalar("SMulI32", 9, index, Constant(Three));
        Scalar("SMovB32", M0, Gen5Operand.Scalar(9));
        var move = MoveRelative();
        Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        return move;
    }

    [Theory]
    [InlineData("SCmpLtU32", true, 3u, false, 3)]
    [InlineData("SCmpLtU32", true, 3u, true, 3)]
    [InlineData("SCmpLeU32", true, 3u, false, 4)]
    [InlineData("SCmpGtU32", false, 3u, false, 3)]
    [InlineData("SCmpGeU32", false, 3u, false, 4)]
    // Nothing is below 0, and these leave the largest value open.
    [InlineData("SCmpLtU32", true, 0u, false, 0)]
    [InlineData("SCmpLtU32", true, 65u, false, 0)]
    [InlineData("SCmpGeU32", true, 3u, false, 0)]
    [InlineData("SCmpLtU32", false, 3u, false, 0)]
    [InlineData("SCmpLtI32", true, 3u, false, 0)]
    [InlineData("SCmpLgU32", true, 3u, false, 0)]
    public void ATestOfTheIndex_BoundsItWhereItHeld(string compare, bool registerFirst, uint bound, bool taken, int values)
    {
        var move = MoveAfterATest(compare, registerFirst, bound, taken);

        Assert.Empty(Analyze());
        var offsets = Analyze(compares: true);
        Assert.Equal(values != 0, offsets.ContainsKey(move));
        Assert.Equal(Enumerable.Range(0, values).Select(static value => 3u * (uint)value), offsets.GetValueOrDefault(move, []));
    }

    [Theory]
    [InlineData("SCmpGeU32")]
    [InlineData("SCmpGtU32")]
    public void ATestOfTheIndex_BoundsItWhereItFailed(string compare)
    {
        // if (s8 >= 3) or (s8 > 3): the move is in the else.
        Add(compare, Gen5ShaderEncoding.Sopc, [], [Gen5Operand.Scalar(8), Constant(Three)]);
        Branch("SCbranchScc1", _pc + 16);
        Scalar("SMulI32", 9, Gen5Operand.Scalar(8), Constant(Three));
        Scalar("SMovB32", M0, Gen5Operand.Scalar(9));
        var move = MoveRelative();
        Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);

        Assert.Equal(compare == "SCmpGeU32" ? [0u, 3, 6] : [0u, 3, 6, 9], Analyze(compares: true)[move]);
    }

    [Theory]
    [InlineData("the index is another number by the branch")]
    [InlineData("SCC is of another test by the branch")]
    [InlineData("another way leads to the branch")]
    [InlineData("another way leads to the move")]
    [InlineData("the index is another number by the move")]
    public void ATestThatSaysNothingOfTheIndexAtTheMove_DoesNotBoundIt(string because)
    {
        var rewrite = () => { Scalar("SMovB32", 8, Gen5Operand.Scalar(10)); };
        // A conditional branch to the one the test feeds, or to what follows that one.
        if (because.StartsWith("another way", StringComparison.Ordinal))
        {
            Branch("SCbranchVccz", _pc + (because.EndsWith("branch", StringComparison.Ordinal) ? 8u : 12u));
        }

        if (because == "the index is another number by the move")
        {
            Add("SCmpLtU32", Gen5ShaderEncoding.Sopc, [], [Gen5Operand.Scalar(8), Constant(Three)]);
            Branch("SCbranchScc0", _pc + 16);
            rewrite();
            Scalar("SMovB32", M0, Gen5Operand.Scalar(8));
            MoveRelative();
            Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        }
        else
        {
            MoveAfterATest("SCmpLtU32", registerFirst: true, 3, taken: false, because switch
            {
                "the index is another number by the branch" => rewrite,
                "SCC is of another test by the branch" => () => Add("SBitcmp1B32", Gen5ShaderEncoding.Sopc, [], [Gen5Operand.Scalar(8), Constant(Two)]),
                _ => null,
            });
        }

        Assert.Empty(Analyze(compares: true));
    }

    [Fact]
    public void AWaterfallOverAFullyWrittenIndex_GivesItsValues()
    {
        var move = WaterfallOverAPerLaneIndex();

        Assert.Equal(new uint[] { 0, 3, 6, 9 }, Analyze((_, _) => true)[move]);
    }

    // The cascade idiom: one bit per candidate, 8 always set and 1, 2 and 4 by three compares, the lowest set bit,
    // times three. v12 = vcc ? 9 : low, v13 = vcc ? 11 : 10, v12 = vcc ? v13 : v12, v14 = 4 | v12, v12 = vcc ? v14 : v12.
    private uint WaterfallOverASelectedIndex(Gen5Operand? low = null, uint select = 6, bool clamp = false, Action? between = null)
    {
        var sdwa = new Gen5SdwaControl(6, 0, 6, select, false, false, 0, 0, 0, clamp, null);
        void Pick(uint destination, Gen5Operand off, Gen5Operand on)
        {
            Add("VCmpNeU32", Gen5ShaderEncoding.Vopc, [], [Constant(128), Gen5Operand.Vector(5)]);
            _program.Add(new Gen5ShaderInstruction(_pc, Gen5ShaderEncoding.Vop2, "VCndmaskB32", [0u], [off, on], [Gen5Operand.Vector(destination)],
                off.Kind == Gen5OperandKind.VectorRegister ? null : sdwa));
            _pc += 4;
        }

        Pick(12, low ?? Constant(136), Constant(137));
        Pick(13, Constant(138), Constant(139));
        Pick(12, Gen5Operand.Vector(12), Gen5Operand.Vector(13));
        between?.Invoke();
        Vector("VOrB32", 14, Constant(Four), Gen5Operand.Vector(12));
        Pick(12, Gen5Operand.Vector(12), Gen5Operand.Vector(14));
        Vector("VFfblB32", 10, Gen5Operand.Vector(12));
        Vector("VLshlAddU32", 11, Gen5Operand.Vector(10), Constant(129), Gen5Operand.Vector(10));
        return Waterfall();
    }

    [Fact]
    public void ASelectedIndex_GivesItsValues_OnlyWithSelects()
    {
        var move = WaterfallOverASelectedIndex();

        Assert.Equal(new uint[] { 0, 3, 6, 9 }, Analyze((_, _) => true, selects: true)[move]);
        Assert.False(Analyze((_, _) => true).ContainsKey(move));
        Assert.False(Analyze(selects: true).ContainsKey(move));
    }

    [Fact]
    public void ASelectOfAnEmptyMask_CountsTheAllOnesResultToo()
    {
        // V_FFBL_B32 of 0 is -1, and -1 times three wraps. No mask has bit 3 alone, so there is no 9.
        var move = WaterfallOverASelectedIndex(low: Constant(128));

        Assert.Equal(new uint[] { 0, 3, 6, 0xFFFFFFFD }, Analyze((_, _) => true, selects: true)[move]);
    }

    [Theory]
    [InlineData(true, 6u, false)]  // one candidate comes from a register nothing bounds
    [InlineData(false, 5u, false)] // the select reads a half of its source
    [InlineData(false, 6u, true)]  // and clamps
    public void ASelectOfAnUnknownValue_StaysUnbounded(bool unknown, uint select, bool clamp)
    {
        var move = WaterfallOverASelectedIndex(low: unknown ? Gen5Operand.Vector(5) : null, select: select, clamp: clamp);

        Assert.False(Analyze((_, _) => true, selects: true).ContainsKey(move));
    }

    [Fact]
    public void ASelectWrittenWithAPartialExec_StaysUnbounded()
    {
        var move = WaterfallOverASelectedIndex();
        foreach (var write in _program.Where(instruction => instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister }] && instruction.Pc != move))
        {
            Assert.False(Analyze((pc, _) => pc != write.Pc, selects: true).ContainsKey(move), $"{write.Opcode} at {write.Pc}");
        }
    }

    // if (scc) { body } between two of the selects.
    private uint WaterfallOverAnIndexSelectedAcrossAnIf(Action body) => WaterfallOverASelectedIndex(between: () =>
    {
        var branch = _program.Count;
        Branch("SCbranchScc0", _pc);
        body();
        var pc = _program[branch].Pc;
        _program[branch] = _program[branch] with { Words = [0xBF820000u | (ushort)(short)((int)(_pc - pc - 4) / 4)] };
    });

    [Fact]
    public void ASelectAcrossAnIfThatLeavesTheMaskAlone_GivesItsValues()
    {
        var move = WaterfallOverAnIndexSelectedAcrossAnIf(() => Vector("VAddU32", 30, Gen5Operand.Vector(5), Gen5Operand.Vector(30)));

        Assert.Equal(new uint[] { 0, 3, 6, 9 }, Analyze((_, _) => true, selects: true)[move]);
    }

    [Fact]
    public void ASelectAcrossAnIfThatReplacesTheMask_GivesTheValuesOfBothPaths()
    {
        // 16 in the if: the lowest bit is then the fifth, or the third the later select adds.
        var move = WaterfallOverAnIndexSelectedAcrossAnIf(() => Vector("VMovB32", 12, Constant(144)));

        Assert.Equal(new uint[] { 0, 3, 6, 9, 12 }, Analyze((_, _) => true, selects: true)[move]);
    }

    [Fact]
    public void ASelectAcrossAnIfThatLoadsOrPartlyWritesTheMask_StaysUnbounded()
    {
        var write = 0u;
        var move = WaterfallOverAnIndexSelectedAcrossAnIf(() => write = Vector("VMovB32", 12, Constant(144)));
        Assert.False(Analyze((pc, _) => pc != write, selects: true).ContainsKey(move));

        _program.Clear();
        _pc = 0;
        move = WaterfallOverAnIndexSelectedAcrossAnIf(() => Vector("VMovB32", 12, Gen5Operand.Vector(5)));
        Assert.False(Analyze((_, _) => true, selects: true).ContainsKey(move));
    }

    [Fact]
    public void ASelectThatDependsOnItselfThroughALoop_StaysUnbounded()
    {
        // do { v12 = v12 + 1 } while (scc): every path brings another value.
        var move = WaterfallOverASelectedIndex(between: () =>
        {
            var head = Vector("VAddU32", 12, Constant(129), Gen5Operand.Vector(12));
            Branch("SCbranchScc1", head);
        });

        Assert.False(Analyze((_, _) => true, selects: true).ContainsKey(move));
    }

    [Fact]
    public void ASelectWhoseMaskIsRewrittenInBetween_StaysUnbounded()
    {
        var move = WaterfallOverASelectedIndex(between: () => Vector("VAddU32", 12, Gen5Operand.Vector(5), Gen5Operand.Vector(12)));

        Assert.False(Analyze((_, _) => true, selects: true).ContainsKey(move));
    }

    [Fact]
    public void AnIndexWrittenWithAPartialExec_StaysUnbounded()
    {
        var move = WaterfallOverAPerLaneIndex();
        var write = _program.Single(instruction => instruction.Opcode == "VMulU32U24").Pc;

        Assert.False(Analyze((pc, _) => pc != write).ContainsKey(move));
        Assert.False(Analyze().ContainsKey(move));
    }

    [Fact]
    public void AWaterfallUnderAPartialExec_GivesItsValuesWhenTheLoopOnlyNarrowsExec()
    {
        // An earlier V_CMPX leaves EXEC partial at the index write, but the loop only narrows EXEC from there, so
        // every lane the read sees wrote the index.
        Add("VCmpxLtF32", Gen5ShaderEncoding.Vopc, [], [Gen5Operand.Vector(0), Gen5Operand.Vector(1)]);
        var move = WaterfallOverAPerLaneIndex();
        var subsets = new Gen5ExecSubsetAnalysis(new Gen5ShaderProgram(0x1000, _program), wave32: false);

        Assert.Equal(new uint[] { 0, 3, 6, 9 }, Analyze(subsets.Covers)[move]);
    }

    [Fact]
    public void ALoopThatRewritesTheIndex_StaysUnbounded()
    {
        var move = WaterfallOverAPerLaneIndex(() => Vector("VAddU32", 11, Gen5Operand.Vector(11), Constant(Three)));

        Assert.False(Analyze((_, _) => true).ContainsKey(move));
    }

    [Fact]
    public void ARelativeWriteThatCanReachTheIndex_StaysUnbounded()
    {
        // V_MOVRELD writes v[8 + M0] with M0 in {0, 3, 6, 9}: v11 is one of them.
        var move = WaterfallOverAPerLaneIndex(() =>
            Add("VMovreldB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(8)], [Gen5Operand.Vector(40)]));

        Assert.False(Analyze((_, _) => true).ContainsKey(move));
    }

    [Fact]
    public void ARelativeWriteThatMissesTheIndex_KeepsItBounded()
    {
        // V_MOVRELD writes v[20 + M0], never v11, so both moves see the index's values.
        var write = 0u;
        var move = WaterfallOverAPerLaneIndex(() =>
            write = Add("VMovreldB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(20)], [Gen5Operand.Vector(40)]));

        var offsets = Analyze((_, _) => true);
        Assert.Equal(new uint[] { 0, 3, 6, 9 }, offsets[move]);
        Assert.Equal(new uint[] { 0, 3, 6, 9 }, offsets[write]);
    }

    [Fact]
    public void BitFieldTimesAConstant_GivesEveryMultiple()
    {
        Scalar("SBfeU32", 106, Gen5Operand.Scalar(32), new Gen5Operand(Gen5OperandKind.LiteralConstant, 0x0003000C));
        Scalar("SMulI32", 106, Gen5Operand.Scalar(106), Constant(Five));
        Scalar("SMovB32", M0, Gen5Operand.Scalar(106));
        var move = MoveRelative();

        Assert.Equal(new uint[] { 0, 5, 10, 15, 20, 25, 30, 35 }, Analyze()[move]);
    }

    [Fact]
    public void MaskedValues_AreTheSubsetsOfTheMask()
    {
        Scalar("SAndB32", 12, Gen5Operand.Scalar(32), Constant(Seven));
        Scalar("SMovB32", M0, Gen5Operand.Scalar(12));
        var move = MoveRelative();

        Assert.Equal(new uint[] { 0, 1, 2, 3, 4, 5, 6, 7 }, Analyze()[move]);
    }

    [Fact]
    public void UserDataOrLoadedValues_StayUnbounded()
    {
        Scalar("SMovB32", M0, Gen5Operand.Scalar(30));
        var move = MoveRelative();

        Assert.False(Analyze().ContainsKey(move));
    }

    [Fact]
    public void AVectorCompareInBetween_ClobbersVcc()
    {
        Scalar("SAndB32", 106, Gen5Operand.Scalar(32), Constant(Seven));
        Add("VCmpLtF32", Gen5ShaderEncoding.Vopc, [], [Gen5Operand.Vector(0), Gen5Operand.Vector(1)]);
        Scalar("SMovB32", M0, Gen5Operand.Scalar(106));
        var move = MoveRelative();

        Assert.False(Analyze().ContainsKey(move));
    }

    [Fact]
    public void AJoinReachedFromOneBranchOnly_FollowsThatBranch()
    {
        Scalar("SAndB32", 106, Gen5Operand.Scalar(32), Constant(Seven));
        var branchIndex = _program.Count;
        Branch("SCbranchScc0", 0); // patched below
        Scalar("SMovB32", 106, Gen5Operand.Scalar(40));
        Branch("SBranch", 0); // patched below
        var join = _pc;
        Scalar("SMovB32", M0, Gen5Operand.Scalar(106));
        var move = MoveRelative();
        var original = _program[branchIndex];
        var offset = (ushort)(short)((int)(join - original.Pc - 4) / 4);
        _program[branchIndex] = original with { Opcode = "SCbranchScc0", Words = [0xBF840000u | offset] };
        // The unconditional branch skips the join, so only the conditional one reaches it.
        var skip = _program[branchIndex + 2];
        _program[branchIndex + 2] = skip with { Words = [0xBF820000u | (ushort)(short)((int)(move + 4 - skip.Pc - 4) / 4)] };

        Assert.Equal(new uint[] { 0, 1, 2, 3, 4, 5, 6, 7 }, Analyze()[move]);
    }

    [Fact]
    public void AJoinWithAFallThrough_StaysUnbounded()
    {
        Scalar("SAndB32", 106, Gen5Operand.Scalar(32), Constant(Seven));
        var branch = _program.Count;
        Branch("SCbranchScc0", 0);
        Scalar("SMovB32", 106, Gen5Operand.Scalar(40));
        var join = _pc;
        Scalar("SMovB32", M0, Gen5Operand.Scalar(106));
        var move = MoveRelative();
        var original = _program[branch];
        _program[branch] = original with { Words = [0xBF840000u | (ushort)(short)((int)(join - original.Pc - 4) / 4)] };

        Assert.False(Analyze().ContainsKey(move));
    }
}
