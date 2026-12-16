// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Twins of upstream Gen5InterpolationParameterTests.LastProvokingVertex_FlatP10UsesTheNativeFlatInput and
// SampleRateBarycentrics_ReadTheSampleIdUnlessTheDrawShadesOncePerPixel.
public sealed partial class Gen5MslPixelInputTests
{
    // With last-vertex flat shading the guest's P10 (V_INTERP_MOV selector 0) holds the flat value of a FLAT_SHADE slot:
    // the input is a native flat input, with no per-vertex values and no vertex difference.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LastProvokingVertex_FlatP10UsesTheNativeFlatInput(bool supportsPerVertex)
    {
        var shader = Compile([Interp(4, 2, 1, 0, 0), .. ExportAndEnd(4, 4, 4, 4)], PerspCenter,
            cntl: [0, 0x401], supportsPerVertex: supportsPerVertex, provokingVertexLast: true);
        Assert.False(shader.UsesPerVertexInputs);
        Assert.Contains("float4 attr1 [[user(locn1), flat]];", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("vertex_value", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("attr1_v", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    // Upstream's refusals in last provoking vertex mode (Gen5SpirvTranslator.Interpolation.cs:81): any other V_INTERP_MOV
    // of a FLAT_SHADE slot (P0, P20) would need the flat slot's vertex values, whose order is not defined there, so the
    // shader is refused instead of reading the first vertex.
    [Theory]
    [InlineData(2u, true)]
    [InlineData(2u, false)]
    [InlineData(1u, true)]
    [InlineData(1u, false)]
    public void LastProvokingVertex_AFlatSlotsOtherMovesAreRefused(uint selector, bool supportsPerVertex)
    {
        var failure = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => Compile(
            [Interp(4, 2, 1, 0, selector), .. ExportAndEnd(4, 4, 4, 4)], PerspCenter,
            cntl: [0, 0x401], supportsPerVertex: supportsPerVertex, provokingVertexLast: true));
        Assert.Contains("last provoking vertex mode", failure.Message, StringComparison.Ordinal);
    }

    // Upstream's liveFirst refusal (Gen5SpirvTranslator.Interpolation.cs:76-82): a custom-interpolated FLAT_SHADE slot whose
    // V_INTERP_P1 is observed on its own (here exported, no P2 completes it) reads the slot's vertices, whose order is
    // not defined in last-vertex mode. A P1 that a P2 completes, a first-vertex draw, or a non-custom slot compiles.
    [Theory]
    [InlineData(true, false, true, 2u, true)]
    [InlineData(false, false, true, 2u, true)]
    [InlineData(true, true, true, 2u, false)]
    [InlineData(true, false, false, 2u, false)]
    [InlineData(true, false, true, 0u, false)]
    public void LastProvokingVertex_ALiveFirstPhaseOfACustomFlatSlotIsRefused(
        bool supportsPerVertex, bool completed, bool provokingVertexLast, uint customMask, bool refused)
    {
        uint[] words = completed
            ? [Interp(4, 0, 1, 0, 0), Interp(4, 1, 1, 0, 1), .. ExportAndEnd(4, 4, 4, 4)]
            : [Interp(4, 0, 1, 0, 0), .. ExportAndEnd(4, 4, 4, 4)];
        Gen5MslShader Run() => Compile(words, PerspCenter, cntl: [0, 0x401], customMask: customMask,
            supportsPerVertex: supportsPerVertex, provokingVertexLast: provokingVertexLast);
        if (refused)
        {
            var failure = Assert.ThrowsAny<Xunit.Sdk.XunitException>(Run);
            Assert.Contains("VInterpP1F32 requires unsupported explicit per-vertex reads of flat attribute 1",
                failure.Message, StringComparison.Ordinal);
        }
        else
        {
            AssertCompiles(Run());
        }
    }

    // The rule is only for flat slots in last-vertex mode: a smooth slot's P10 stays a vertex difference, and with the
    // first vertex provoking a flat slot's P10 keeps its per-vertex read.
    [Theory]
    [InlineData(0x1u, true)]
    [InlineData(0x401u, false)]
    public void LastProvokingVertex_OnlyAFlatSlotInLastVertexModeReadsTheFlatInput(uint cntl, bool provokingVertexLast)
    {
        var shader = Compile([Interp(4, 2, 1, 0, 0), .. ExportAndEnd(4, 4, 4, 4)], PerspCenter,
            cntl: [0, cntl], supportsPerVertex: true, provokingVertexLast: provokingVertexLast);
        Assert.True(shader.UsesPerVertexInputs);
        AssertCompiles(shader);
    }

    // PERSP_SAMPLE (bit 0) and LINEAR_SAMPLE (bit 4) are sample-rate locations: unless the draw shades once per pixel
    // they take Metal's sample qualifiers (the sample id upstream reads); once per pixel they read the pixel centre and
    // no sample qualifier makes Metal shade per sample. PERSP_CENTER (bit 1) is never sample rate.
    [Theory]
    [InlineData(0x3u, 0u, false, "float4 attr0 [[user(locn0), sample_perspective]];")]
    [InlineData(0x3u, 0u, true, "float4 attr0 [[user(locn0)]];")]
    [InlineData(0x12u, 2u, false, "float4 attr0 [[user(locn0), sample_no_perspective]];")]
    [InlineData(0x12u, 2u, true, "float4 attr0 [[user(locn0), center_no_perspective]];")]
    [InlineData(0x12u, 0u, false, "float4 attr0 [[user(locn0)]];")]
    [InlineData(0x12u, 0u, true, "float4 attr0 [[user(locn0)]];")]
    public void SampleRateBarycentrics_UseSampleQualifiersUnlessTheDrawShadesOncePerPixel(
        uint inputs, uint firstVgpr, bool perPixel, string declaration)
    {
        var shader = Compile(
            [Interp(4, 0, 0, 0, firstVgpr), Interp(4, 1, 0, 0, firstVgpr + 1), .. ExportAndEnd(4, 4, 4, 4)],
            inputs, cntl: [0], supportsPerVertex: false, perPixelSampleInputs: perPixel);
        Assert.Contains(declaration, shader.Source, StringComparison.Ordinal);
        if (perPixel)
        {
            Assert.DoesNotContain("sample_", shader.Source.Replace("sharpemu_sample", string.Empty, StringComparison.Ordinal),
                StringComparison.Ordinal);
        }

        AssertCompiles(shader);
    }
}
