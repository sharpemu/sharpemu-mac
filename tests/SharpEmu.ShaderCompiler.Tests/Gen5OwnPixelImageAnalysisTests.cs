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

    private static readonly Gen5Operand MinusHalf = Gen5Operand.Source(241);
    private static readonly Gen5Operand Half = Gen5Operand.Source(240);

    private readonly List<Gen5ShaderInstruction> _instructions = [];
    private uint _pc;

    private void Add(Gen5ShaderInstruction instruction)
    {
        _instructions.Add(instruction with { Pc = _pc });
        _pc += 8;
    }

    private bool[] Analyze(uint inputs = PositionOnly)
    {
        Add(EndProgram(0));
        var program = Program([.. _instructions]);
        var (plan, resources, layout) = Prepare(program, ShaderStage.Pixel, userDataCount: 24);
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            PixelInputAddress = inputs,
            PixelInputEnable = inputs,
        };
        return Gen5OwnPixelImageAnalysis.Analyze(request);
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

    [Fact]
    public void ASamplePositionTruncatesToThePixel()
    {
        PixelOf(x: 2, y: 3);
        ReadModifyWrite(FirstImage);

        Assert.Equal([true, true], Analyze(PerSample));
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
}
