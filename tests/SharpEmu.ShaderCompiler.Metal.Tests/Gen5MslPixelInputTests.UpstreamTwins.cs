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
