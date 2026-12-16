// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Gen5MslPixelVertexOrder decides whether Metal rewrites a last-provoking pipeline's draws (MetalRenderHost.PrimitiveRewriteOf);
// the executor decides from the guest program (Gen5PixelInputMapping.ReadsVertexOrder) which draws it reads on the CPU for
// that rewrite. A draw the executor leaves on the GPU must never have a pixel program the host would rewrite for, so the
// guest-program answer has to cover the translated one.
public sealed class MslPixelVertexOrderTests
{
    private static uint[] Words(params uint[] interpolations) =>
    [
        0xBEFC0300, // s_mov_b32 m0, s0
        .. interpolations,
        .. Gen5MslPixelInputTests.ExportAndEnd(2, 3, 2, 3),
    ];

    // P1/P2 of attribute 0 into v2, of attribute 1 into v3.
    private static readonly uint[] Smooth = Words(
        Gen5MslPixelInputTests.Interp(2, 0, 0, 0, 0), Gen5MslPixelInputTests.Interp(2, 1, 0, 0, 1),
        Gen5MslPixelInputTests.Interp(3, 0, 1, 0, 0), Gen5MslPixelInputTests.Interp(3, 1, 1, 0, 1));

    // V_INTERP_MOV of attribute 1, selector P0 (2) or P10 (0), next to a smooth attribute 0.
    private static uint[] Move(uint selector) => Words(
        Gen5MslPixelInputTests.Interp(2, 0, 0, 0, 0), Gen5MslPixelInputTests.Interp(2, 1, 0, 0, 1),
        Gen5MslPixelInputTests.Interp(3, 2, 1, 0, selector));

    // (name, program, SPI_PS_INPUT_CNTL words, custom mask, per-vertex inputs supported, translated answer, guest answer).
    // The guest-program test may say yes where the translation does not (a custom slot read only through P1/P2 is
    // interpolated by the host; P10 without per-vertex inputs is approximated): such a draw only takes the CPU path.
    public static TheoryData<string, uint[], uint[], uint, bool, bool, bool> Cases() => new()
    {
        { "smooth", Smooth, [0u, 3u], 0u, true, false, false },
        { "smooth without per-vertex inputs", Smooth, [0u, 3u], 0u, false, false, false },
        { "flat shade", Smooth, [0x400u, 3u], 0u, true, true, true },
        { "flat shade on the second slot", Smooth, [0u, 3u | 0x400u], 0u, false, true, true },
        { "custom interpolation", Smooth, [0u, 3u], 1u << 1, true, false, true },
        { "mov P0", Move(2), [0u, 3u], 0u, true, true, true },
        { "mov P10", Move(0), [0u, 3u], 0u, true, true, true },
        { "mov P10 without per-vertex inputs", Move(0), [0u, 3u], 0u, false, false, true },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void TheGuestProgramAnswerCoversTheTranslatedOne(string name, uint[] words, uint[] cntl, uint customMask,
        bool supportsPerVertex, bool expectedTranslated, bool expectedGuest)
    {
        var pixel = Gen5MslPixelInputTests.Compile(words, Gen5MslPixelInputTests.PerspCenter, cntl: cntl, customMask: customMask,
            supportsPerVertex: supportsPerVertex, provokingVertexLast: true);
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("vertex-order", words, 0, 0));
        var translated = Gen5MslPixelVertexOrder.ReadsVertexOrder(pixel);
        var guest = Gen5PixelInputMapping.ReadsVertexOrder(program, cntl, customMask);

        Assert.True(!translated || guest, $"{name}: the translation reads the vertex order but the guest-program test says no");
        Assert.True(expectedTranslated == translated, $"{name}: the translated program reads the vertex order = {translated}");
        Assert.Equal(expectedGuest, guest);
    }

    private static Gen5MslShader Translated() =>
        Gen5MslPixelInputTests.Compile(Smooth, Gen5MslPixelInputTests.PerspCenter, cntl: [0u, 3u]);

    [Fact]
    public void OnlyAPixelProgramIsAsked()
    {
        var vertex = Translated() with { Stage = Gen5MslStage.Vertex };
        Assert.Throws<ArgumentException>(() => Gen5MslPixelVertexOrder.ReadsVertexOrder(vertex));
    }

    [Theory]
    [InlineData("    float4 attr0 [[user(locn0), flat]];", true)]
    [InlineData("    float4 attr0 [[user(locn0),flat]];", true)]
    [InlineData("    vertex_value<float4> attr1 [[user(locn1)]];", true)]
    [InlineData("    float3 sharpemu_bary_persp [[barycentric_coord, center_perspective]];", true)]
    [InlineData("    float4 attr2_v1 [[user(p2_v1)]];", true)]
    [InlineData("    float4 attr0 [[user(locn0)]];", false)]
    [InlineData("    float4 attr0 [[user(locn0), center_no_perspective]];", false)]
    public void TheStageInputsDecide(string member, bool expected)
    {
        var pixel = Translated() with { Source = $"struct Gen5PsIn\n{{\n{member}\n}};\nfloat4 flat_unrelated;" };
        Assert.Equal(expected, Gen5MslPixelVertexOrder.ReadsVertexOrder(pixel));
    }
}
