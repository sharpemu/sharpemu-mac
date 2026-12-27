// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

// An image is own-pixel when the program only loads from and stores to it at the fragment's own pixel, so a host can
// order those accesses per pixel (raster order groups) instead of ending the render pass between draws. The plan
// gives each MIMG access its own image, in program order; the host matches the images they resolve to at run time.
public sealed class Gen5OwnPixelImageAnalysisTests
{
    private const uint Vcc = 106;
    private const uint Exec = 126;
    private const uint FirstImage = 8;
    private const uint SecondImage = 16;
    // POS_X_FLOAT and POS_Y_FLOAT alone: the position arrives in v0 and v1.
    private const uint PositionOnly = (1u << 8) | (1u << 9);
    // PERSP_SAMPLE as well: the position is the sample's, in v2 and v3.
    private const uint PerSample = (1u << 0) | PositionOnly;
    // LINEAR_SAMPLE as well: the same registers.
    private const uint LinearPerSample = (1u << 4) | PositionOnly;

    private static readonly Gen5Operand MinusHalf = Gen5Operand.Source(241);
    private static readonly Gen5Operand Half = Gen5Operand.Source(240);

    private readonly List<Gen5ShaderInstruction> _instructions = [];
    private uint _pc;

    private void Add(Gen5ShaderInstruction instruction)
    {
        _instructions.Add(instruction with { Pc = _pc });
        _pc += 8;
    }

    private bool[] Analyze(uint inputs = PositionOnly) => Gen5OwnPixelImageAnalysis.Analyze(Request(inputs));

    private ShaderCompileRequest Request(uint inputs = PositionOnly)
    {
        Add(EndProgram(0));
        var program = Program([.. _instructions]);
        var (plan, resources, layout) = Prepare(program, ShaderStage.Pixel, userDataCount: 24);
        return new ShaderCompileRequest(plan, resources, layout)
        {
            PixelInputAddress = inputs,
            PixelInputEnable = inputs,
        };
    }

    // The pixel of the position in v0, v1 into v2, v3.
    private void PixelOf(string convert = "VCvtU32F32", uint x = 0, uint y = 1)
    {
        Add(Vop1(0, convert, 2, Gen5Operand.Vector(x)));
        Add(Vop1(0, convert, 3, Gen5Operand.Vector(y)));
    }

    private void ReadModifyWrite(uint image)
    {
        Add(Image(0, "ImageLoad", image, vectorAddress: 2));
        Add(Image(0, "ImageStore", image, vectorAddress: 2));
    }

    [Theory]
    [InlineData("VCvtU32F32")]
    [InlineData("VCvtI32F32")]
    [InlineData("VCvtFlrI32F32")]
    public void ALoadAndStoreAtTheConvertedPositionAreOwnPixel(string convert)
    {
        PixelOf(convert);
        ReadModifyWrite(FirstImage);

        Assert.Equal([true, true], Analyze());
    }

    [Fact]
    public void TheCentreMinusAHalfIsThePixel()
    {
        Add(Vop2(0, "VAddF32", 4, MinusHalf, Gen5Operand.Vector(0)));
        Add(Vop2(0, "VSubF32", 5, Gen5Operand.Vector(1), Half));
        PixelOf(x: 4, y: 5);
        ReadModifyWrite(FirstImage);

        Assert.Equal([true, true], Analyze());
    }

    // A sample position is anywhere inside the pixel: less a half it may fall in the pixel to the left.
    [Fact]
    public void ASamplePositionMinusAHalfIsNotThePixel()
    {
        Add(Vop2(0, "VAddF32", 4, MinusHalf, Gen5Operand.Vector(2)));
        Add(Vop2(0, "VAddF32", 5, MinusHalf, Gen5Operand.Vector(3)));
        PixelOf(x: 4, y: 5);
        ReadModifyWrite(FirstImage);

        Assert.Equal([false, false], Analyze(PerSample));
    }

    // Under per-sample shading (PERSP_SAMPLE or LINEAR_SAMPLE, which the translator declares sample_perspective and
    // sample_no_perspective) raster order groups order fragments per sample, not per pixel (MSL 5.2.1.2): two samples
    // of one pixel would read-modify-write the same texel unordered, though the position truncates to the pixel.
    [Theory]
    [InlineData(PerSample)]
    [InlineData(LinearPerSample)]
    public void APerSampleProgramIsNeverOwnPixel(uint inputs)
    {
        PixelOf(x: 2, y: 3);
        ReadModifyWrite(FirstImage);

        Assert.Equal([false, false], Analyze(inputs));
    }

    [Fact]
    public void AnAddressWhoseXIsThePixelButYIsNotIsNotOwnPixel()
    {
        Add(Vop1(0, "VCvtU32F32", 2, Gen5Operand.Vector(0)));
        Add(Vop1(0, "VCvtU32F32", 3, Gen5Operand.Vector(0)));
        ReadModifyWrite(FirstImage);

        Assert.Equal([false, false], Analyze());
    }

    [Fact]
    public void ALoadAtAnotherCoordinateIsNotOwnPixelWhileTheStoreIs()
    {
        PixelOf();
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));
        Add(Vop2(0, "VAddU32", 2, Operand(1), Gen5Operand.Vector(2)));
        Add(Image(0, "ImageLoad", FirstImage, vectorAddress: 2));

        Assert.Equal([true, false], Analyze());
    }

    [Fact]
    public void ASampleOfTheImageIsNotOwnPixelWhileTheStoreIs()
    {
        PixelOf();
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));
        Add(Image(0, "ImageSample", FirstImage, samplerRegister: 20, vectorAddress: 2));

        Assert.Equal([true, false], Analyze());
    }

    [Fact]
    public void AnImageOnlyStoredAtOwnPixelIsOwnPixelAndAnotherIsJudgedApart()
    {
        PixelOf();
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));
        Add(Image(0, "ImageStore", SecondImage, vectorAddress: 5));

        Assert.Equal([true, false], Analyze());
    }

    // The then side overwrites x in its own lanes; the else side's lanes still hold the pixel, and only they store
    // to the first image.
    [Fact]
    public void AnElseSideStoreAtCoordinatesTheThenSideOverwroteIsOwnPixel()
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        Add(Image(0, "ImageStore", SecondImage, vectorAddress: 2));
        Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));

        // The then side's store, then the else side's.
        Assert.Equal([false, true], Analyze());
    }

    // After the if joins, x holds the pixel only in the else lanes; a store under the full EXEC is not own-pixel.
    [Fact]
    public void AStoreAfterTheJoinAtAnOverwrittenCoordinateIsNotOwnPixel()
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));
        ReadModifyWrite(FirstImage);

        Assert.Equal([false, false], Analyze());
    }

    // A compare in a loop runs once per iteration, each time over other lanes; one atom for all of them would say the
    // lanes the last iteration's compare held are the lanes every iteration's held. Here a lane whose compare held in
    // an earlier iteration but not in the last has x = 7, yet stores after the loop.
    [Fact]
    public void ACompareInsideALoopMakesNoImageOwnPixel()
    {
        PixelOf();
        var loop = _pc;
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));
        BranchTo("SCbranchScc1", loop);
        Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(Vcc)));
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([false], Analyze());
    }

    // A loop whose EXEC never changes keeps what the registers hold.
    [Fact]
    public void AUniformLoopKeepsTheStoreOwnPixel()
    {
        PixelOf();
        var loop = _pc;
        Add(MoveVector(0, 5, 7));
        Add(Sopc(0, "SCmpLgU32", Gen5Operand.Scalar(4), Operand(0)));
        BranchTo("SCbranchScc1", loop);
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([true], Analyze());
    }

    // V_WRITELANE_B32 writes its lane whatever EXEC holds: the else side's lanes may have lost the pixel.
    [Fact]
    public void AWritelaneOnTheThenSideMakesTheElseSideStoreNotOwnPixel()
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(WriteLane(0, 2, 5, 0));
        Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));

        Assert.Equal([false], Analyze());
    }

    // In wave64 a 32-bit write to EXEC_LO or EXEC_HI changes half of EXEC, and a 32-bit copy of a mask holds half of
    // it: the then side's lanes (x = 7) in the other half may still run the store.
    [Theory]
    [InlineData("exec_lo")]
    [InlineData("exec_hi")]
    [InlineData("half_copy")]
    public void AHalfWriteOfExecInWave64MakesNoStoreOwnPixel(string form)
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        switch (form)
        {
            case "exec_lo":
                // s24 = the else lanes; exec_lo = their low half, exec_hi keeps the then lanes.
                Add(Sop2(0, "SAndn2B64", 24, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
                Add(Sop1(0, "SMovB32", Exec, Gen5Operand.Scalar(24)));
                break;
            case "exec_hi":
                // EXEC = the else lanes, then every high lane, then lanes among them ran the then side.
                Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
                Add(Sop1(0, "SMovB32", Exec + 1, Gen5Operand.Source(193)));
                break;
            default:
                // s24 = the low half of the else lanes, s25 whatever it held; EXEC = s[24:25].
                Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
                Add(Sop1(0, "SMovB32", 24, Gen5Operand.Scalar(Exec)));
                Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(24)));
                break;
        }

        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([false], Analyze());
    }

    // The same else side through a 64-bit EXEC write is own-pixel: the refusals above are about half writes only.
    [Fact]
    public void AFullWriteOfExecInWave64KeepsTheElseSideStoreOwnPixel()
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        Add(Sop2(0, "SAndn2B64", 24, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
        Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(24)));
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([true], Analyze());
    }

    // S_ANDN2_WREXEC_B64 writes the lanes of its source that EXEC lacks to EXEC as well as to its destination. After the
    // then side (x = 7) that is the else side, whose lanes hold the pixel; a second one is back in the then lanes.
    [Theory]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void AMaskWriteThatAlsoNarrowsExecIsFollowed(int writes, bool ownPixel)
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        for (var write = 0; write < writes; write++)
        {
            Add(Sop1(0, "SAndn2WrexecB64", 24, Gen5Operand.Scalar(20)));
        }

        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([ownPixel], Analyze());
    }

    // S_ANDN1_WREXEC_B64 keeps the lanes of EXEC its source lacks: behind the join, those the compare did not hold in.
    [Fact]
    public void AMaskWriteThatRemovesTheThenLanesFromExecIsFollowed()
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(20)));
        Add(Image(0, "ImageStore", SecondImage, vectorAddress: 2));
        Add(Sop1(0, "SAndn1WrexecB64", 24, Gen5Operand.Scalar(Vcc)));
        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([false, true], Analyze());
    }

    // Every pixel of a column of the target addresses the same texel of a one-dimensional image.
    [Theory]
    [InlineData(0u)]
    [InlineData(4u)]
    public void AOneDimensionalImageIsNotOwnPixel(uint dimension)
    {
        PixelOf();
        Add(Image(0, "ImageLoad", FirstImage, dimension: dimension, vectorAddress: 2));
        Add(Image(0, "ImageStore", FirstImage, dimension: dimension, vectorAddress: 2));

        Assert.Equal([false, false], Analyze());
    }

    // A relative scalar move writes SGPR[destination + M0], not the register it names: it may overwrite the saved
    // else mask (M0 = 2 from s22) or EXEC itself (M0 = 6 from s120), so the then lanes holding x = 7 may store.
    [Theory]
    [InlineData("SMovreldB64", "saved_mask")]
    [InlineData("SMovreldB32", "saved_mask")]
    [InlineData("SMovrelsd2B32", "saved_mask")]
    [InlineData("SMovreldB64", "exec")]
    public void ARelativeScalarMoveMakesNoStoreOwnPixel(string opcode, string form)
    {
        PixelOf();
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 2, 7));
        if (form == "saved_mask")
        {
            Add(Sop2(0, "SAndn2B64", 24, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
            Add(Sop1(0, opcode, 22, Gen5Operand.Scalar(0)));
            Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(24)));
        }
        else
        {
            Add(Sop2(0, "SAndn2B64", Exec, Gen5Operand.Scalar(20), Gen5Operand.Scalar(Exec)));
            Add(Sop1(0, opcode, 120, Gen5Operand.Scalar(0)));
        }

        Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));

        Assert.Equal([false], Analyze());
    }

    // More compares that narrow EXEC than the analysis keeps lanes for: it gives up on them.
    private void ManyCompares()
    {
        for (var compare = 0u; compare < 40; compare++)
        {
            Add(Vopc(0, "VCmpGtF32", Operand(0), 7 + (compare % 3)));
            Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
            Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(20)));
        }
    }

    [Fact]
    public void ManyComparesKeepAnAddressSetOnceAtTheTopOwnPixel()
    {
        PixelOf();
        ManyCompares();
        Add(Sop1(0, "SAndSaveexecB64", 22, Gen5Operand.Scalar(Vcc)));
        ReadModifyWrite(FirstImage);

        Assert.Equal([true, true], Analyze());
    }

    [Fact]
    public void AComparingLoopThatLeavesTheAddressAloneKeepsItOwnPixel()
    {
        PixelOf();
        var loop = _pc;
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 20, Gen5Operand.Scalar(Vcc)));
        Add(MoveVector(0, 5, 7));
        ReadModifyWrite(FirstImage);
        Add(Sop2(0, "SOrB64", Exec, Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(20)));
        BranchTo("SCbranchScc1", loop);
        Add(Image(0, "ImageStore", SecondImage, vectorAddress: 2));

        Assert.Equal([true, true, true], Analyze());
    }

    // Any later write of the address, wherever it stands, ends what the registers hold for good.
    [Theory]
    [InlineData("before")]
    [InlineData("after")]
    [InlineData("load")]
    [InlineData("relative")]
    [InlineData("quad")]
    public void ALaterWriteOfTheAddressBehindManyComparesIsNotOwnPixel(string form)
    {
        PixelOf();
        ManyCompares();
        switch (form)
        {
            case "before":
                Add(MoveVector(0, 3, 7));
                ReadModifyWrite(FirstImage);
                break;
            case "after":
                ReadModifyWrite(FirstImage);
                Add(MoveVector(0, 3, 7));
                break;
            case "load":
                // The load's result is the address of the store.
                var load = Image(0, "ImageLoad", FirstImage, vectorAddress: 2);
                Add(load with { Control = (Gen5ImageControl)load.Control! with { VectorData = 2 } });
                Add(Image(0, "ImageStore", FirstImage, vectorAddress: 2));
                break;
            case "quad":
                // Writes v0 to v3, of which the instruction names v0.
                Add(Vop3(0, "VMqsadU32U8", 0, Gen5Operand.Vector(8), Gen5Operand.Vector(10), Gen5Operand.Vector(12)));
                ReadModifyWrite(FirstImage);
                break;
            default:
                Add(Vop1(0, "VMovreldB32", 5, Gen5Operand.Vector(7)));
                ReadModifyWrite(FirstImage);
                break;
        }

        Assert.Equal([false, false], Analyze());
    }

    // The conversion ran only in the lanes of the first compare; the store runs in others too.
    [Fact]
    public void AnAddressSetInSomeLanesBehindManyComparesIsNotOwnPixel()
    {
        Add(Vopc(0, "VCmpGtF32", Operand(0), 7));
        Add(Sop1(0, "SAndSaveexecB64", 24, Gen5Operand.Scalar(Vcc)));
        PixelOf();
        Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(24)));
        ManyCompares();
        ReadModifyWrite(FirstImage);

        Assert.Equal([false, false], Analyze());
    }

    // The conversion stands behind a branch: a lane may reach the store without it.
    [Fact]
    public void AnAddressSetBehindABranchAndManyComparesIsNotOwnPixel()
    {
        var skip = _pc + 32;
        Add(Sopc(0, "SCmpLgU32", Gen5Operand.Scalar(4), Operand(0)));
        BranchTo("SCbranchScc1", skip);
        PixelOf();
        ManyCompares();
        ReadModifyWrite(FirstImage);

        Assert.Equal([false, false], Analyze());
    }

    // What the translator orders and the program info marks OwnPixel is one predicate: own-pixel images whose binding
    // class holds no atomic image.
    [Fact]
    public void TheRasterOrderedImagesAreTheOwnPixelImagesOfClassesWithoutAtomics()
    {
        PixelOf();
        ReadModifyWrite(FirstImage);
        Add(Image(0, "ImageSample", SecondImage, samplerRegister: 20, vectorAddress: 2));
        var request = Request();

        Assert.Equal([true, true, false], Gen5OwnPixelImageAnalysis.Analyze(request));
        Assert.Equal([true, true, false], Gen5OwnPixelImageAnalysis.RasterOrderedImages(request));
    }

    // A branch from the next instruction's pc to the target pc.
    private void BranchTo(string opcode, uint target) =>
        Add(Branch(0, opcode, checked((short)(((long)target - (_pc + 4)) / 4))));
}
