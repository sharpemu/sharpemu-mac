// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5PixelInputMappingTests
{
    [Fact]
    public void PerVertexParameterMask_NamesTheParamsOfSlotsReadPerVertex()
    {
        // Slot 0 interpolates normally, slot 1 reads P10 and P0 by hand, slot 2 reads only
        // P0 (a flat input) and slot 3 reads P20; the masks are by SPI_PS_INPUT_CNTL.OFFSET.
        var program = Program(
            Interpolation("VInterpP1F32", 0, 0),
            Interpolation("VInterpMovF32", 1, 2),
            Interpolation("VInterpMovF32", 1, 0),
            Interpolation("VInterpMovF32", 2, 2),
            Interpolation("VInterpMovF32", 3, 1));
        uint[] controls = [0, 0x405, 0x406];

        // Slot 3 is past the programmed controls, so it reads param 3.
        Assert.Equal((1u << 5) | (1u << 3), Gen5PixelInputMapping.PerVertexParameterMask(program, controls));
    }

    [Theory]
    [InlineData("VInterpP1llF16", 0u, 0u)]
    [InlineData("VInterpP2F16", 0u, 0u)]
    [InlineData("VInterpP1F32", 0u, 2u)]
    [InlineData("VInterpP1F32", 2u, 0u)]
    public void PerVertexParameterMask_IncludesHalfAndModifiedBarycentricReads(string opcode, uint negate, uint absolute)
    {
        var instruction = Interpolation(opcode, 1, 0) with
        {
            Control = new Gen5InterpolationControl(1, 0)
            {
                Modifiers = negate != 0 || absolute != 0 ? new Gen5Vop3Control(absolute, negate, 0, false, 0, null) : null,
            },
        };
        var program = Program(instruction);
        Assert.Equal(1u << 4, Gen5PixelInputMapping.PerVertexParameterMask(program, [0, 4]));
    }

    [Fact]
    public void PerVertexParameterMask_IsEmptyForOrdinaryInterpolation()
    {
        var program = Program(Interpolation("VInterpP1F32", 1, 0), Interpolation("VInterpP2F32", 1, 0));
        Assert.Equal(0u, Gen5PixelInputMapping.PerVertexParameterMask(program, [0, 1]));
    }

    [Fact]
    public void AParameterASmoothAndAFlatSlotReadNeedsItsVertices()
    {
        // Slots 0 and 3 interpolate param 0, slot 1 is a FLAT_SHADE slot of it; slot 2 reads param 2 alone.
        var program = Program(
            Interpolation("VInterpP1F32", 0, 0), Interpolation("VInterpP2F32", 0, 0),
            Interpolation("VInterpMovF32", 1, 2),
            Interpolation("VInterpP1F32", 2, 0), Interpolation("VInterpP2F32", 2, 0),
            Interpolation("VInterpP1F32", 3, 0), Interpolation("VInterpP2F32", 3, 0));
        uint[] controls = [0, 0x400, 2, 0];
        var (read, provokingOnly) = Gen5PixelInputMapping.ReadSlots(program);
        Assert.Equal((0b1111u, 0b0010u), (read, provokingOnly));
        Assert.Equal(0b1001u, Gen5PixelInputMapping.SmoothSlotsSharingFlatParameter(read, provokingOnly, controls));
        Assert.Equal(1u, Gen5PixelInputMapping.PerVertexParameterMask(program, controls));

        // A P0 move is flat without FLAT_SHADE as well; a flat slot of another param, or of a default value, shares nothing.
        Assert.Equal(1u, Gen5PixelInputMapping.PerVertexParameterMask(program, [0, 0, 2, 0]));
        Assert.Equal(0u, Gen5PixelInputMapping.PerVertexParameterMask(program, [0, 0x401, 2, 0]));
        Assert.Equal(0u, Gen5PixelInputMapping.PerVertexParameterMask(program, [0, 0x20, 2, 0]));
    }

    [Theory]
    [InlineData(1u << 1, 0u, 1)]
    [InlineData(1u << 1, 1u, 1)]
    [InlineData((1u << 1) | (1u << 5), 2u, 5)]
    [InlineData((1u << 3) | (1u << 6), 3u, 6)]
    [InlineData(1u << 1, 2u, null)]
    public void BarycentricOfRegister_FollowsTheEnabledInputs(uint inputAddress, uint register, int? barycentric) =>
        Assert.Equal(barycentric, Gen5PixelInputMapping.BarycentricOfRegister(inputAddress, register));

    // SPI_PS_INPUT_CNTL: OFFSET bit 5 without FLAT_SHADE (10) is "no parameter", with it the passthrough read of a
    // custom-interpolated parameter. DEFAULT_VAL is bits 8-9 (0000, 0001, 1110, 1111). With
    // FP16_INTERP_MODE (bit 19) the high halves have their own USE_DEFAULT_ATTR1 (20) and DEFAULT_VAL_ATTR1 (21-22) once
    // both ATTR0_VALID and ATTR1_VALID (24-25) are set.
    [Theory]
    [InlineData(0x305u, 0u, 0u, 0u)]
    [InlineData(0x420u, 3u, 0u, 0u)]
    [InlineData(0x721u, 3u, 0u, 0u)]
    [InlineData(0x020u, 3u, 0xFFFFFFFFu, 0u)]
    [InlineData(0x120u, 0u, 0xFFFFFFFFu, 0u)]
    [InlineData(0x120u, 3u, 0xFFFFFFFFu, 0x3F800000u)]
    [InlineData(0x220u, 2u, 0xFFFFFFFFu, 0x3F800000u)]
    [InlineData(0x220u, 3u, 0xFFFFFFFFu, 0u)]
    [InlineData(0x3780120u, 3u, 0xFFFFFFFFu, 0x3C003C00u)]
    [InlineData(0x3080320u, 0u, 0x0000FFFFu, 0x00003C00u)]
    [InlineData(0x3580005u, 0u, 0xFFFF0000u, 0x3C000000u)]
    [InlineData(0x1180005u, 0u, 0u, 0u)]
    [InlineData(0x2680320u, 0u, 0xFFFFFFFFu, 0x3C003C00u)]
    public void DefaultChannel_ReadsTheDefaultFieldsOfTheSlot(uint control, uint channel, uint mask, uint bits) =>
        Assert.Equal((mask, bits), Gen5PixelInputMapping.DefaultChannel(control, channel));

    [Fact]
    public void ASlotWithoutAParameterNeedsNoneFromTheVertexStage()
    {
        // Slot 1 reads every vertex and slot 2 halves, both of a default value over OFFSET 0.
        var program = Program(Interpolation("VInterpP1F32", 0, 0), Interpolation("VInterpMovF32", 1, 0),
            Interpolation("VInterpP1llF16", 2, 0));
        uint[] controls = [0, 0x120, 0x3180020];
        Assert.Equal(0u, Gen5PixelInputMapping.PerVertexParameterMask(program, controls));
        Assert.Equal(0u, Gen5PixelInputMapping.PackedLocations(program, controls));
        Assert.False(Gen5PixelInputMapping.ReadsVertexOrder(program, controls, 0));
        Assert.Null(Gen5ManualInterpolation.Analyze(program, controls, 0, 2, wave32: false, out var reason));
        Assert.Equal("no per-vertex input", reason);
    }

    // The slots of Demon's Souls' custom-interpolated inputs: 0x42n names parameter n.
    [Fact]
    public void APassthroughSlotReadsTheVerticesOfItsParameter()
    {
        var program = Program(Interpolation("VInterpP1F32", 0, 0), Interpolation("VInterpMovF32", 1, 0),
            Interpolation("VInterpMovF32", 2, 0));
        Assert.Equal(0b110u, Gen5PixelInputMapping.PerVertexParameterMask(program, [0, 0x421, 0x422]));
        Assert.True(Gen5PixelInputMapping.ReadsVertexOrder(program, [0, 0x421, 0x422], 0b110));
    }

    // RenderExecutor.RoutesForVertexOrderRewrite reads its CPU path only for a last-provoking draw whose pixel program
    // reads something the rotation of a primitive's vertices changes; a smooth-only program must stay on the GPU path.
    [Fact]
    public void ReadsVertexOrder_IsFalseForSmoothInterpolationOnly()
    {
        var program = Program(Interpolation("VInterpP1F32", 0, 0), Interpolation("VInterpP2F32", 0, 0),
            Interpolation("VInterpP1F32", 1, 0), Interpolation("VInterpP2F32", 1, 0));
        Assert.False(Gen5PixelInputMapping.ReadsVertexOrder(program, [0, 1], 0));
        Assert.False(Gen5PixelInputMapping.ReadsVertexOrder(Program(), [], 0));
    }

    [Fact]
    public void ReadsVertexOrder_IsTrueForAFlatShadedSlot()
    {
        // FLAT_SHADE (bit 10) on the slot attribute 1 reads; the program itself interpolates normally.
        var program = Program(Interpolation("VInterpP1F32", 0, 0), Interpolation("VInterpP1F32", 1, 0));
        Assert.True(Gen5PixelInputMapping.ReadsVertexOrder(program, [0, 0x401], 0));
        // The same bit on a slot the program does not read changes nothing.
        Assert.False(Gen5PixelInputMapping.ReadsVertexOrder(program, [0, 1, 0x402], 0));
    }

    [Fact]
    public void ReadsVertexOrder_IsTrueForACustomInterpolatedSlot()
    {
        var program = Program(Interpolation("VInterpP1F32", 2, 0));
        Assert.True(Gen5PixelInputMapping.ReadsVertexOrder(program, [0, 1, 2], 1u << 2));
        Assert.False(Gen5PixelInputMapping.ReadsVertexOrder(program, [0, 1, 2], 1u << 1));
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(2u)]
    public void ReadsVertexOrder_IsTrueForAnyInterpMove(uint parameter)
    {
        // P0 only is a flat input, P10/P20 per-vertex ones: every V_INTERP_MOV selector follows the vertex order.
        Assert.True(Gen5PixelInputMapping.ReadsVertexOrder(Program(Interpolation("VInterpMovF32", 0, parameter)), [0], 0));
    }

    [Theory]
    [InlineData("VInterpP1llF16", 0u, 0u)]
    [InlineData("VInterpP2F16", 0u, 0u)]
    [InlineData("VInterpP1F32", 0u, 2u)]
    [InlineData("VInterpP1F32", 4u, 0u)]
    public void ReadsVertexOrder_IsTrueForHalfAndModifiedBarycentricReads(string opcode, uint negate, uint absolute)
    {
        var instruction = Interpolation(opcode, 1, 0) with
        {
            Control = new Gen5InterpolationControl(1, 0)
            {
                Modifiers = negate != 0 || absolute != 0 ? new Gen5Vop3Control(absolute, negate, 0, false, 0, null) : null,
            },
        };
        Assert.True(Gen5PixelInputMapping.ReadsVertexOrder(Program(instruction), [0, 4], 0));
    }

    [Fact]
    public void ReadsVertexOrder_IsTrueForAnF32SlotSharingAPackedLocation()
    {
        // Attribute 0 reads location 3 with an f16 interpolation in FP16_INTERP_MODE (bit 19), which packs location 3;
        // attribute 1 reads location 3 as a plain f32 slot, which the translator then declares flat as well.
        var program = Program(Interpolation("VInterpP1llF16", 0, 0), Interpolation("VInterpP1F32", 1, 0));
        Assert.False(Gen5PixelInputMapping.ReadsVertexOrder(Program(Interpolation("VInterpP1F32", 1, 0)), [(1u << 19) | 3u, 3u], 0));
        Assert.True(Gen5PixelInputMapping.ReadsVertexOrder(program, [(1u << 19) | 3u, 3u], 0));
    }

    private static Gen5ShaderInstruction Interpolation(string opcode, uint attribute, uint parameter) =>
        new(0, Gen5ShaderEncoding.Vintrp, opcode, [0], [Gen5Operand.Vector(0)], [Gen5Operand.Vector(4)],
            new Gen5InterpolationControl(attribute, 0) { Parameter = parameter });

    private static Gen5ShaderProgram Program(params Gen5ShaderInstruction[] instructions) =>
        new(0, instructions);

    [Fact]
    public void ResolveLocations_PreservesUniqueMappings()
    {
        uint[] controls = [5, 7, 9];
        uint[] activeInputs = [0, 1, 2];

        Assert.Equal(
            [5u, 7u, 9u],
            Gen5PixelInputMapping.ResolveLocations(controls, activeInputs));
    }

    [Fact]
    public void ResolveLocations_RelocatesDuplicateMappings()
    {
        uint[] controls = [0, 0, 0];
        uint[] activeInputs = [0, 1, 2];

        Assert.Equal(
            [0u, 1u, 2u],
            Gen5PixelInputMapping.ResolveLocations(controls, activeInputs));
    }

    [Fact]
    public void ResolveLocations_SkipsOccupiedFallbackLocations()
    {
        uint[] controls = [1, 1, 2];
        uint[] activeInputs = [0, 1, 2];

        Assert.Equal(
            [1u, 2u, 3u],
            Gen5PixelInputMapping.ResolveLocations(controls, activeInputs));
    }

    [Fact]
    public void ResolveLocations_UsesIdentityBeyondProgrammedControls()
    {
        uint[] controls = [0x407];
        uint[] activeInputs = [0, 2, 5];

        Assert.Equal(
            [7u, 2u, 5u],
            Gen5PixelInputMapping.ResolveLocations(controls, activeInputs));
    }

    [Fact]
    public void ResolveLocations_RejectsFallbackPastLastLocation()
    {
        var controls = new uint[32];
        controls[0] = 31;
        controls[31] = 31;
        uint[] activeInputs = [0, 31];

        Assert.Throws<InvalidOperationException>(() =>
            Gen5PixelInputMapping.ResolveLocations(controls, activeInputs));
    }
}
