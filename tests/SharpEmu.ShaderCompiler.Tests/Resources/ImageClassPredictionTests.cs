// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

// The numeric class of an image predicted from what the program does with its texels (Gen5ImageLoadClassAnalysis). The image
// helper loads to v4..v7.
public sealed class ImageClassPredictionTests
{
    private readonly List<Gen5ShaderInstruction> _instructions = [];

    private uint Pc => (uint)_instructions.Count * 8;

    private void Add(Func<uint, Gen5ShaderInstruction> instruction) => _instructions.Add(instruction(Pc));

    // The T# at a table offset, loaded to s[16:23], and one access of it.
    private void Load(int tableOffset, string opcode = "ImageLoad", uint dmask = 1, uint dimension = 1)
    {
        Add(pc => ScalarLoad(pc, 0, 16, 8, tableOffset));
        Add(pc => Image(pc, opcode, 16, 24, dimension: dimension, dmask: dmask));
    }

    private ImageNumericClass[] Predicted()
    {
        Add(EndProgram);
        var plan = Extract(Program([.. _instructions]), userDataCount: 2);
        return [.. ResourceSpecialization.Predict(plan).Images.Select(static image => image.NumericClass)];
    }

    [Theory]
    [InlineData("VAndB32", ImageNumericClass.Uint)]
    [InlineData("VLshrrevB32", ImageNumericClass.Uint)]
    [InlineData("VAddU32", ImageNumericClass.Uint)]
    [InlineData("VMulLoI32", ImageNumericClass.Uint)]
    [InlineData("VMaxI32", ImageNumericClass.Sint)]
    [InlineData("VAshrrevI32", ImageNumericClass.Sint)]
    [InlineData("VMulF32", ImageNumericClass.Float)]
    [InlineData("VMaxF32", ImageNumericClass.Float)]
    public void TheInstructionThatReadsATexelNamesItsClass(string opcode, ImageNumericClass expected)
    {
        Load(0);
        Add(pc => Vop2(pc, opcode, 8, Operand(3), Gen5Operand.Vector(4)));
        Assert.Equal([expected], Predicted());
    }

    [Theory]
    [InlineData("VCvtF32U32", ImageNumericClass.Uint)]
    [InlineData("VCvtF32Ubyte1", ImageNumericClass.Uint)]
    [InlineData("VCvtF32I32", ImageNumericClass.Sint)]
    [InlineData("VCvtU32F32", ImageNumericClass.Float)]
    public void AConversionReadsWhatItConvertsFrom(string opcode, ImageNumericClass expected)
    {
        Load(0);
        Add(pc => Vop1(pc, opcode, 8, Gen5Operand.Vector(4)));
        Assert.Equal([expected], Predicted());
    }

    // The value is followed through moves and to the scalar registers a waterfall or a tile loop reads it into.
    [Fact]
    public void ACopiedTexelKeepsItsImage()
    {
        Load(0);
        Add(pc => Vop1(pc, "VMovB32", 9, Gen5Operand.Vector(4)));
        Add(pc => Vop1(pc, "VMovB32", 4, Operand(0)));
        Add(pc => ReadFirstLane(pc, 30, 9));
        Add(pc => Sop2(pc, "SAndB32", 31, Gen5Operand.Scalar(30), Operand(1)));
        Assert.Equal([ImageNumericClass.Uint], Predicted());
    }

    [Fact]
    public void AnOverwrittenRegisterIsNoTexelAnyMore()
    {
        Load(0);
        Add(pc => Vop1(pc, "VMovB32", 4, Operand(1)));
        Add(pc => Vop2(pc, "VAndB32", 8, Operand(3), Gen5Operand.Vector(4)));
        Assert.Equal([ImageNumericClass.Float], Predicted());
    }

    // Two images, each judged by its own texels: the second load replaces the first one's registers.
    [Fact]
    public void EveryImageHasItsOwnClass()
    {
        Load(0);
        Add(pc => Vop2(pc, "VLshlrevB32", 8, Operand(3), Gen5Operand.Vector(4)));
        Load(32, dmask: 15);
        Add(pc => Vop2(pc, "VMulF32", 9, Gen5Operand.Vector(8), Gen5Operand.Vector(7)));
        Assert.Equal([ImageNumericClass.Uint, ImageNumericClass.Float], Predicted());
    }

    // A float is masked as well (its sign, its halves), so a draw is a float.
    [Fact]
    public void ATexelUsedAsBothIsAFloat()
    {
        Load(0);
        Add(pc => Vop2(pc, "VAndB32", 8, Operand(3), Gen5Operand.Vector(4)));
        Add(pc => Vop2(pc, "VMulF32", 9, Operand(3), Gen5Operand.Vector(4)));
        Assert.Equal([ImageNumericClass.Float], Predicted());
    }

    // The texel is used behind a branch and in a loop that comes back to the load's use.
    [Fact]
    public void ATexelIsFollowedAcrossBranches()
    {
        Load(0);
        // To the add two instructions on: 8 bytes each, from the word after the branch.
        Add(pc => Branch(pc, "SCbranchScc0", 3));
        Add(pc => Vop1(pc, "VMovB32", 9, Operand(1)));
        Add(pc => Vop2(pc, "VOrB32", 8, Operand(3), Gen5Operand.Vector(4)));
        // Back to the move.
        Add(pc => Branch(pc, "SCbranchScc1", -5));
        Assert.Equal([ImageNumericClass.Uint], Predicted());
    }

    // Its mask names the one component all four are.
    [Fact]
    public void AGatherFillsFourRegisters()
    {
        Load(0, "ImageGather4Lz", dmask: 1);
        Add(pc => Vop2(pc, "VAndB32", 8, Operand(3), Gen5Operand.Vector(7)));
        Assert.Equal([ImageNumericClass.Uint], Predicted());
    }

    [Fact]
    public void ACompareSaysNothingAboutTheFormat()
    {
        Load(0, "ImageSampleCLz", dmask: 1);
        Add(pc => Vop2(pc, "VAndB32", 8, Operand(3), Gen5Operand.Vector(4)));
        Assert.All(Predicted(), static image => Assert.Equal(ImageNumericClass.Float, image));
    }
}
