// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// A pixel program that loads an image at its own pixel and stores it back declares the image's texture class in
// raster order group 0, so the accesses of overlapping fragments of later draws wait for it inside one render pass
// (MSL 5.2.1.2). Any other image, stage or address keeps the plain declaration.
public sealed class MslRasterOrderedImageTests
{
    private const string RasterOrder = "raster_order_group(0)";
    // POS_X_FLOAT and POS_Y_FLOAT: the position arrives in v0 and v1.
    private const uint Position = (1u << 8) | (1u << 9);

    // v0, v1 = the fragment's pixel, the address the fixture's MIMG instructions read.
    private static readonly Gen5ShaderInstruction[] PixelAddress =
    [
        new(0, Gen5ShaderEncoding.Vop1, "VCvtU32F32", [0u], [Gen5Operand.Vector(0)], [Gen5Operand.Vector(0)], null),
        new(0, Gen5ShaderEncoding.Vop1, "VCvtU32F32", [0u], [Gen5Operand.Vector(1)], [Gen5Operand.Vector(1)], null),
    ];

    private static string Compile(ShaderStage stage, Gen5ShaderInstruction[]? prologue, string followingOpcode = "ImageStore", uint pixelInputs = Position)
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile("ImageLoad", Gen5ImageFixtures.ImageType2D, out var shader, out var error,
                stage: stage, followingOpcode: followingOpcode, pixelInputs: pixelInputs, prologue: prologue),
            error);
        return shader!.Source;
    }

    [Fact]
    public void AnOwnPixelReadModifyWriteIsRasterOrdered()
    {
        Assert.Contains(RasterOrder, Compile(ShaderStage.Pixel, PixelAddress));
    }

    // A long program: more compares narrow EXEC than the analysis follows lanes for, behind an address set once at the top.
    [Fact]
    public void AnOwnPixelReadModifyWriteBehindManyComparesIsRasterOrdered()
    {
        var compares = Enumerable.Range(0, 40).SelectMany(static compare => new Gen5ShaderInstruction[]
        {
            new(0, Gen5ShaderEncoding.Vopc, "VCmpGtF32", [0u], [Gen5Operand.Source(128), Gen5Operand.Vector((uint)(2 + (compare % 2)))], [], null),
            new(0, Gen5ShaderEncoding.Sop1, "SAndSaveexecB64", [0u], [Gen5Operand.Scalar(106)], [Gen5Operand.Scalar(40)], null),
            new(0, Gen5ShaderEncoding.Sop1, "SMovB64", [0u], [Gen5Operand.Scalar(40)], [Gen5Operand.Scalar(126)], null),
        });

        Assert.Contains(RasterOrder, Compile(ShaderStage.Pixel, [.. PixelAddress, .. compares]));
    }

    [Fact]
    public void AnAddressThatIsNotThePixelIsNotRasterOrdered()
    {
        // v0 and v1 hold the float position itself, not the pixel it falls in.
        Assert.DoesNotContain(RasterOrder, Compile(ShaderStage.Pixel, prologue: null));
    }

    [Fact]
    public void AComputeProgramIsNotRasterOrdered()
    {
        Assert.DoesNotContain(RasterOrder, Compile(ShaderStage.Compute, PixelAddress));
    }

    // The own-pixel load is ordered; the atomic's class is not (its accesses are no own-pixel load or store, and the
    // recorder ends the pass for a plain read of atomically written bytes).
    [Fact]
    public void AnAtomicImageIsNotRasterOrdered()
    {
        var declarations = Compile(ShaderStage.Pixel, PixelAddress, followingOpcode: "ImageAtomicAdd")
            .Split('\n').Where(static line => line.Contains("[[id(", StringComparison.Ordinal)).ToList();

        Assert.DoesNotContain(RasterOrder, Assert.Single(declarations, static line => line.Contains("atomic_", StringComparison.Ordinal) &&
            line.Contains("texture", StringComparison.Ordinal)));
        Assert.Contains(RasterOrder, Assert.Single(declarations, static line => line.Contains("sampled_", StringComparison.Ordinal)));
    }

    // Under per-sample shading (PERSP_SAMPLE: sample_perspective) the groups order per sample, and two samples of one
    // pixel would read-modify-write its texel unordered: the position, in v2 and v3, truncated to the pixel is no proof.
    [Fact]
    public void APerSampleProgramIsNotRasterOrdered()
    {
        Gen5ShaderInstruction[] samplePixel =
        [
            new(0, Gen5ShaderEncoding.Vop1, "VCvtU32F32", [0u], [Gen5Operand.Vector(2)], [Gen5Operand.Vector(0)], null),
            new(0, Gen5ShaderEncoding.Vop1, "VCvtU32F32", [0u], [Gen5Operand.Vector(3)], [Gen5Operand.Vector(1)], null),
        ];

        Assert.DoesNotContain(RasterOrder, Compile(ShaderStage.Pixel, samplePixel, pixelInputs: Position | 1u));
    }
}
