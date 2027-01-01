// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Sample-rate pixel inputs (upstream ad3cecef7): with ShaderCompileRequest.PixelSampleZeroState PERSP_SAMPLE and
/// LINEAR_SAMPLE interpolate at sample 0's programmed location (PixelSampleZero) and, with its PositionFlag, POS_X/Y_FLOAT
/// sit there too; with PixelPerPixelSampleInputs (DrawSampleShading.Mixed) they read the pixel centre with no sample-rate
/// qualifier. The device tests render a gradient through a one-sample pass (the case the state is for: the guest declares
/// more samples than the host rasterizes) and compare with a CPU evaluation at the expected point. Twin of the SPIR-V side's
/// PixelSampleZeroTests at the translation level.
/// </summary>
public sealed partial class Gen5MslPixelInputTests
{
    private const uint PerspSample = 1u << 0;
    private const uint LinearSample = 1u << 4;
    private const uint PosX = 1u << 8;
    private const uint PosY = 1u << 9;
    // SPI_BARYC_CNTL.POS_FLOAT_LOCATION = 2: the position inputs are at the iterated sample.
    private const uint PositionAtSample = 2u << 16;

    // PA_SC_AA_SAMPLE_LOCS words with sample 0 of X0Y0, X1Y0, X0Y1 and X1Y1 in the low bytes of words 0, 4, 8 and 12.
    private static uint[] Locations(byte x0y0, byte x1y0, byte x0y1, byte x1y1)
    {
        var words = new uint[16];
        // The other samples' bytes must not leak into the state.
        Array.Fill(words, 0x77777700u);
        words[0] |= x0y0;
        words[4] |= x1y0;
        words[8] |= x0y1;
        words[12] |= x1y1;
        return words;
    }

    // A different location per quad position, including both nibble extremes (-8/16 and +7/16).
    private static readonly uint[] MixedLocations = Locations(0xEA, 0x54, 0x78, 0x87);
    // The standard 4x pattern's sample 0, (-2, -6)/16, at every quad position.
    private static readonly uint[] StandardLocations = Locations(0xAE, 0xAE, 0xAE, 0xAE);

    public static TheoryData<string, uint> SampleZeroLocationSets => new()
    {
        { "mixed", 0 },
        { "standard", 1 },
    };

    private static uint[] LocationSet(uint index) => index == 0 ? MixedLocations : StandardLocations;

    private static ulong SampleZeroState(uint[] locations, uint inputs, uint barycentricControl = 0) =>
        PixelSampleZero.Create(true, locations, inputs, inputs, barycentricControl);

    // P1/P2 of attr0 channel 0 over v0/v1, exported to every channel.
    private static readonly uint[] InterpolateAttributeZero =
        [Interp(4, 0, 0, 0, 0), Interp(4, 1, 0, 0, 1), .. ExportAndEnd(4, 4, 4, 4)];

    // ---- translation ----

    [Theory]
    [InlineData(PerspSample, "interpolant<float4, interpolation::perspective> attr0 [[user(locn0)]];")]
    [InlineData(LinearSample, "interpolant<float4, interpolation::no_perspective> attr0 [[user(locn0)]];")]
    public void SampleZero_DeclaresAnInterpolantReadAtTheOffset(uint inputs, string declaration)
    {
        var shader = Compile(InterpolateAttributeZero, inputs, cntl: [0], supportsPerVertex: false,
            sampleZeroState: SampleZeroState(MixedLocations, inputs));
        Assert.Contains(declaration, shader.Source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_in.attr0.interpolate_at_offset(sharpemu_s0_point + 0.5f)", shader.Source, StringComparison.Ordinal);
        // The barycentrics that tell where sample 0 lies outside the triangle do not make the program follow the vertex order.
        Assert.Contains("float3 sharpemu_s0_edge [[barycentric_coord, center_no_perspective]];", shader.Source, StringComparison.Ordinal);
        Assert.False(Gen5MslPixelVertexOrder.ReadsVertexOrder(shader));
        // X0Y0 = (-6, -2)/16, X1Y0 = (4, 5)/16, X0Y1 = (-8, 7)/16, X1Y1 = (7, -8)/16.
        Assert.Contains("sharpemu_s0_quad == 3u ? float2(0.4375f, -0.5f) : sharpemu_s0_quad == 2u ? float2(-0.5f, 0.4375f) : " +
            "sharpemu_s0_quad == 1u ? float2(0.25f, 0.3125f) : float2(-0.375f, -0.125f);", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sample_perspective", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sample_no_perspective", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sample_id", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    [Fact]
    public void SampleZero_LeavesCenterAndCentroidInputsAlone()
    {
        // PERSP_SAMPLE is enabled (so the state moves barycentrics), but the slot reads PERSP_CENTER (v2/v3).
        var inputs = PerspSample | PerspCenter;
        var shader = Compile([Interp(4, 0, 0, 0, 2), Interp(4, 1, 0, 0, 3), .. ExportAndEnd(4, 4, 4, 4)], inputs, cntl: [0],
            supportsPerVertex: false, sampleZeroState: SampleZeroState(MixedLocations, inputs));
        Assert.Contains("float4 attr0 [[user(locn0)]];", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("interpolate_at_offset", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    [Theory]
    [InlineData(PerspSample, "float4 attr0 [[user(locn0)]];")]
    [InlineData(LinearSample, "float4 attr0 [[user(locn0), center_no_perspective]];")]
    public void PerPixelSampleInputs_ReadTheCenterWithoutSampleRateShading(uint inputs, string declaration)
    {
        var shader = Compile(InterpolateAttributeZero, inputs, cntl: [0], supportsPerVertex: false, perPixelSampleInputs: true);
        Assert.Contains(declaration, shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sample_", shader.Source.Replace("sharpemu_sample", string.Empty, StringComparison.Ordinal),
            StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    [Fact]
    public void PerPixelSampleInputs_WithSampleZero_StillReadSampleZero()
    {
        var shader = Compile(InterpolateAttributeZero, PerspSample, cntl: [0], supportsPerVertex: false,
            sampleZeroState: SampleZeroState(StandardLocations, PerspSample), perPixelSampleInputs: true);
        Assert.Contains("interpolant<float4, interpolation::perspective> attr0", shader.Source, StringComparison.Ordinal);
        Assert.Contains("float2(-0.125f, -0.375f)", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    [Fact]
    public void SampleZeroPosition_MovesOnlyTheFloatPosition()
    {
        var inputs = PerspCenter | PosX | PosY;
        var state = SampleZeroState(MixedLocations, inputs, PositionAtSample);
        Assert.True(PixelSampleZero.MovesPosition(state));
        Assert.False(PixelSampleZero.InterpolatesBarycentrics(state));
        var shader = Compile([.. ExportAndEnd(2, 3, 2, 3)], inputs, cntl: [0], supportsPerVertex: false, sampleZeroState: state);
        Assert.Contains("as_type<uint>(sharpemu_in.sharpemu_frag_coord.x + sharpemu_s0_offset.x)", shader.Source, StringComparison.Ordinal);
        Assert.Contains("as_type<uint>(sharpemu_in.sharpemu_frag_coord.y + sharpemu_s0_offset.y)", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("interpolate_at_offset", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("barycentric_coord", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    [Fact]
    public void SampleZero_MovesThePerVertexBarycentricRegisters()
    {
        // attr0 read per vertex (P10/P20 make it a vertex_value input) and P1/P2 over PERSP_SAMPLE's I/J and LINEAR_SAMPLE's.
        var inputs = PerspSample | LinearSample;
        uint[] words = [Interp(5, 2, 0, 0, 0), Interp(6, 0, 0, 0, 0), Interp(6, 1, 0, 0, 1), Interp(7, 0, 0, 0, 2),
            Interp(7, 1, 0, 0, 3), .. ExportAndEnd(5, 6, 7, 7)];
        var shader = Compile(words, inputs, cntl: [0], sampleZeroState: SampleZeroState(MixedLocations, inputs));
        Assert.True(shader.UsesPerVertexInputs);
        Assert.Contains("v0 = as_type<uint>(sharpemu_s0_bary_persp.y);", shader.Source, StringComparison.Ordinal);
        Assert.Contains("v2 = as_type<uint>(sharpemu_s0_bary_linear.y);", shader.Source, StringComparison.Ordinal);
        Assert.Contains("[[barycentric_coord, center_perspective]]", shader.Source, StringComparison.Ordinal);
        // Its own barycentrics tell the side of the edges, and it follows the vertex order as before.
        Assert.DoesNotContain("sharpemu_s0_edge", shader.Source, StringComparison.Ordinal);
        Assert.True(Gen5MslPixelVertexOrder.ReadsVertexOrder(shader));
        AssertCompiles(shader);
    }

    // The derivative step the translator applies to [[barycentric_coord]] (which takes only center qualifiers), checked
    // on its own on any Apple7+ GPU: vertex_value inputs, which the per-vertex render test needs, read garbage before
    // Apple10, but the barycentrics themselves do not.
    [Theory]
    [InlineData(true, -0.375f, -0.125f)]
    [InlineData(true, 0.4375f, -0.5f)]
    [InlineData(false, -0.5f, 0.4375f)]
    [InlineData(false, 0.25f, 0.3125f)]
    public void BarycentricDerivativeStep_ReadsTheOffsetPoint(bool perspective, float offsetX, float offsetY)
    {
        if (SkipWithoutMetalDevice("the barycentric derivative render test")) return;

        string F(float value) => value.ToString("0.0######", System.Globalization.CultureInfo.InvariantCulture) + "f";
        var offset = $"float2({F(offsetX)}, {F(offsetY)})";
        var moved = perspective
            ? $$"""
                const float3 q = in.bary * in.position.w;
                float3 b = q + dfdx(q) * {{offset}}.x + dfdy(q) * {{offset}}.y;
                b /= dot(b, float3(1.0f));
                """
            : $"const float3 b = in.bary + dfdx(in.bary) * {offset}.x + dfdy(in.bary) * {offset}.y;";
        var fragment = $$"""
            #include <metal_stdlib>
            using namespace metal;
            struct PsIn
            {
                float4 position [[position]];
                float3 bary [[barycentric_coord, {{(perspective ? "center_perspective" : "center_no_perspective")}}]];
            };
            fragment float4 bary_fs(PsIn in [[stage_in]])
            {
                {{moved}}
                return float4(dot(b, float3(10.0f, 20.0f, 40.0f)));
            }
            """;
        Assert.True(MetalNative.TryCompileLibrary(SampleZeroVertexSource, out var vertexLibrary, out var error), error);
        Assert.True(MetalNative.TryCompileLibrary(fragment, out var fragmentLibrary, out error), $"{error}\n{fragment}");
        Assert.True(MetalNative.TryRenderTriangles(vertexLibrary, "sample_zero_vs", fragmentLibrary, "bary_fs", 3, TargetWidth,
            TargetHeight, MetalNative.Rgba32FloatPixelFormat, out var texels, out error), error);
        foreach (var (x, y) in SampleZeroPixels)
        {
            var expected = Gradient(x + 0.5 + offsetX, y + 0.5 + offsetY, perspective);
            var actual = BitConverter.UInt32BitsToSingle(texels[(((y * TargetWidth) + x) * 4)]);
            Assert.True(Math.Abs(actual - expected) < 2e-3, $"({x},{y}): {actual} != {expected}");
        }
    }

    // A state of zero (no sample input moves) and the inputs a state does not touch keep the source of a build without
    // the sample-zero translation, so shader and binary-archive caches keyed on the source stay valid.
    [Theory]
    // Digests of the source the translator emitted before the sample-zero translation (210a92fa1), renewed when the
    // shared prelude changes.
    [InlineData("persp-sample", "DF56237DB5C8CB0744AD4B69EE12EAE46B8EED5B5B368825FB898FAE975CF5FA")]
    [InlineData("linear-sample", "B2897A6DBEB4C2C10F56C5E37E0167E363ADC36002E8737CC562D3956D3A1E8D")]
    [InlineData("per-vertex", "0CA15A0674259F0E699E27D36A8995F273595BC0E4C29F5FB7A03258618D76B6")]
    [InlineData("position", "0FF68EA9CBA5F76D318F408BD9FBA479C484B1094515F59EACA0CB1A3EB15D41")]
    public void WithoutState_SourceIsByteIdentical(string program, string expectedDigest)
    {
        // The digests are of the wave form, which none of these programs needs (Gen5SingleLaneAnalysis), with the
        // SIMD-group as the wave, of the guest's float rules in the shared prelude and of the three run tests there.
        var ballots = new Gen5MslCodegenOptions
        {
            SinglePixelLanes = false, PixelLaneBits = false, NativeFloatEdges = false, RotatedRunTests = false, QuadWaves = false,
        };
        var shader = program switch
        {
            "persp-sample" => Compile(InterpolateAttributeZero, PerspSample, cntl: [0], supportsPerVertex: false, options: ballots),
            "linear-sample" => Compile(InterpolateAttributeZero, LinearSample, cntl: [0], supportsPerVertex: false, options: ballots),
            "per-vertex" => Compile([Interp(5, 2, 0, 0, 0), Interp(6, 0, 0, 0, 0), Interp(6, 1, 0, 0, 1),
                .. ExportAndEnd(5, 6, 6, 6)], PerspSample | LinearSample, cntl: [0], options: ballots),
            _ => Compile([.. ExportAndEnd(2, 3, 2, 3)], PerspCenter | PosX | PosY, cntl: [0], supportsPerVertex: false, options: ballots),
        };
        // These programs never write EXEC, so their exports are now known to be made with the mask the fragment began
        // with (Gen5MslTranslator.EntryExec.cs). That line is put back: nothing else may differ.
        var assignment = new Regex("(?<!bool )pixel_valid_mask_active = true;");
        Assert.Single(assignment.Matches(shader.Source));
        var source = assignment.Replace(shader.Source, "pixel_valid_mask_active = exec;");
        var digest = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(source)));
        output.WriteLine($"{program}: {digest}");
        Assert.Equal(expectedDigest, digest);
    }

    // ---- device ----

    // One triangle over the target whose vertices have W 1, 2 and 4 (so perspective and linear interpolation differ) and
    // param0.x 10, 20 and 40.
    private const string SampleZeroVertexSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct VsOut
        {
            float4 position [[position]];
            float4 param0 [[user(locn0)]];
        };
        vertex VsOut sample_zero_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
            const float ws[3] = { 1.0, 2.0, 4.0 };
            const float values[3] = { 10.0, 20.0, 40.0 };
            VsOut out;
            out.position = float4(corners[id] * ws[id], 0.5 * ws[id], ws[id]);
            out.param0 = float4(values[id], 0.0, 0.0, 1.0);
            return out;
        }
        """;

    private static readonly (double X, double Y)[] SampleZeroVertices =
        [(0, TargetHeight * 1.0), (0, -TargetHeight * 1.0), (TargetWidth * 2.0, TargetHeight * 1.0)];
    private static readonly double[] SampleZeroValues = [10, 20, 40];
    private static readonly double[] SampleZeroWs = [1, 2, 4];

    // The CPU reference: the attribute at window point (x, y), perspective-correct or screen-linear.
    private static double Gradient(double x, double y, bool perspective)
    {
        var v = SampleZeroVertices;
        double Edge((double X, double Y) a, (double X, double Y) b) => ((b.X - a.X) * (y - a.Y)) - ((b.Y - a.Y) * (x - a.X));
        var area = ((v[1].X - v[0].X) * (v[2].Y - v[0].Y)) - ((v[1].Y - v[0].Y) * (v[2].X - v[0].X));
        double[] b = [Edge(v[1], v[2]) / area, Edge(v[2], v[0]) / area, Edge(v[0], v[1]) / area];
        if (!perspective)
        {
            return (b[0] * SampleZeroValues[0]) + (b[1] * SampleZeroValues[1]) + (b[2] * SampleZeroValues[2]);
        }

        var weights = b.Select((weight, index) => weight / SampleZeroWs[index]).ToArray();
        return weights.Select((weight, index) => weight * SampleZeroValues[index]).Sum() / weights.Sum();
    }

    private static readonly (uint X, uint Y)[] SampleZeroPixels = [(2, 2), (3, 2), (2, 3), (3, 3), (9, 4), (12, 7), (13, 1)];

    private void AssertGradient(uint[] texels, ulong state, bool perspective, int component = 0)
    {
        foreach (var (x, y) in SampleZeroPixels)
        {
            var (offsetX, offsetY) = PixelSampleZero.Offset(state, (int)x, (int)y);
            var expected = Gradient(x + 0.5 + offsetX, y + 0.5 + offsetY, perspective);
            var centre = Gradient(x + 0.5, y + 0.5, perspective);
            var actual = BitConverter.UInt32BitsToSingle(texels[(((y * TargetWidth) + x) * 4) + component]);
            Assert.True(Math.Abs(actual - expected) < 2e-3,
                $"({x},{y}) offset ({offsetX}, {offsetY}): {actual} != {expected} (centre {centre})");
            if (state != 0)
            {
                Assert.True(Math.Abs(expected - centre) > 0.02, "the test point must differ from the centre");
            }
        }
    }

    [Theory]
    [MemberData(nameof(SampleZeroLocationSets))]
    public void SampleZero_InterpolatedInputs_ReadSampleZerosLocation(string name, uint set)
    {
        if (SkipWithoutMetalDevice($"the sample-zero interpolation render test ({name})")) return;

        foreach (var (inputs, perspective) in new[] { (PerspSample, true), (LinearSample, false) })
        {
            var state = SampleZeroState(LocationSet(set), inputs);
            var texels = Render(SampleZeroVertexSource, "sample_zero_vs", 3, InterpolateAttributeZero, inputs,
                Gen5PixelOutputKind.Float, languageVersion: null, cntl: [0], sampleZeroState: state, supportsPerVertex: false);
            AssertGradient(texels, state, perspective);
        }
    }

    [Fact]
    public void WithoutState_InterpolatedInputs_ReadTheCenter()
    {
        if (SkipWithoutMetalDevice("the centre interpolation render test")) return;

        foreach (var (inputs, perspective) in new[] { (PerspSample, true), (LinearSample, false) })
        {
            var texels = Render(SampleZeroVertexSource, "sample_zero_vs", 3, InterpolateAttributeZero, inputs,
                Gen5PixelOutputKind.Float, languageVersion: null, cntl: [0], supportsPerVertex: false);
            AssertGradient(texels, 0, perspective);
        }
    }

    [Theory]
    [MemberData(nameof(SampleZeroLocationSets))]
    public void SampleZero_PositionInputs_SitAtSampleZero(string name, uint set)
    {
        if (SkipWithoutMetalDevice($"the sample-zero position render test ({name})")) return;

        var inputs = PerspCenter | PosX | PosY;
        foreach (var state in new[] { SampleZeroState(LocationSet(set), inputs, PositionAtSample), 0ul })
        {
            // v0/v1 PERSP_CENTER, v2 POS_X_FLOAT, v3 POS_Y_FLOAT.
            var texels = Render(SampleZeroVertexSource, "sample_zero_vs", 3, [.. ExportAndEnd(2, 3, 2, 3)], inputs,
                Gen5PixelOutputKind.Float, languageVersion: null, cntl: [0], sampleZeroState: state, supportsPerVertex: false);
            foreach (var (x, y) in SampleZeroPixels)
            {
                var (offsetX, offsetY) = PixelSampleZero.Offset(state, (int)x, (int)y);
                float Component(int component) => BitConverter.UInt32BitsToSingle(texels[(((y * TargetWidth) + x) * 4) + component]);
                Assert.Equal(x + 0.5f + offsetX, Component(0));
                Assert.Equal(y + 0.5f + offsetY, Component(1));
            }
        }
    }

    [Theory]
    [MemberData(nameof(SampleZeroLocationSets))]
    public void SampleZero_PerVertexBarycentrics_ReadSampleZerosLocation(string name, uint set)
    {
        if (SkipWithoutMetalDevice($"the sample-zero per-vertex render test ({name})")) return;
        if (!MetalNative.SupportsPerVertexPixelInputs)
        {
            output.WriteLine("Per-vertex pixel inputs need MSL 4.0 on an Apple10 GPU; the render test skipped.");
            return;
        }

        // v0/v1 PERSP_SAMPLE, v2/v3 LINEAR_SAMPLE; P10 into v5 makes attr0 per vertex; P1/P2 over each pair.
        var inputs = PerspSample | LinearSample;
        uint[] words = [Interp(5, 2, 0, 0, 0), Interp(6, 0, 0, 0, 0), Interp(6, 1, 0, 0, 1), Interp(7, 0, 0, 0, 2),
            Interp(7, 1, 0, 0, 3), .. ExportAndEnd(5, 6, 7, 7)];
        foreach (var state in new[] { SampleZeroState(LocationSet(set), inputs), 0ul })
        {
            var texels = Render(SampleZeroVertexSource, "sample_zero_vs", 3, words, inputs, Gen5PixelOutputKind.Float,
                Gen5MslShader.PerVertexInputsLanguageVersion, cntl: [0], sampleZeroState: state);
            AssertGradient(texels, state, perspective: true, component: 1);
            AssertGradient(texels, state, perspective: false, component: 2);
        }
    }

    // A one-sample pass is the case the state is for; on a 4x pass the same program reads the same point (per-pixel
    // shading, the offset is not a sample index), which the resolve averages back to that value.
    [Fact]
    public void SampleZero_OnAMultisamplePass_StillShadesOncePerPixelAtSampleZero()
    {
        if (SkipWithoutMetalDevice("the 4x sample-zero render test")) return;

        var state = SampleZeroState(MixedLocations, LinearSample);
        var texels = Render(SampleZeroVertexSource, "sample_zero_vs", 3, InterpolateAttributeZero, LinearSample,
            Gen5PixelOutputKind.Float, languageVersion: null, cntl: [0], sampleZeroState: state, supportsPerVertex: false,
            sampleCount: 4);
        AssertGradient(texels, state, perspective: false);
    }

    // ---- the locations as draw state ----

    // A checkerboard's two frames: every location mirrored.
    private static uint[] Mirrored(uint[] locations) =>
        locations.Select(static word => (word & ~0xFFu) | (((0x10u - (word & 0xFu)) & 0xFu) | ((0x100u - (word & 0xF0u)) & 0xF0u))).ToArray();

    // float2[4], as MetalRenderHost.BindSampleOffsets fills it.
    private static float[] OffsetsOf(uint[] locations)
    {
        var packed = PixelSampleZero.PackLocations(locations);
        return [.. Enumerable.Range(0, 4).SelectMany(quad =>
        {
            var (x, y) = PixelSampleZero.Offset(packed, quad & 1, quad >> 1);
            return new[] { x, y };
        })];
    }

    // What reads the location in a pixel program: the varyings of both interpolations, the position, and both at once.
    public static TheoryData<string> SampleZeroReaders => ["perspective", "linear", "position", "varying and position"];

    private static (uint[] Words, uint Inputs, uint BarycentricControl) SampleZeroReader(string reader) => reader switch
    {
        "perspective" => (InterpolateAttributeZero, PerspSample, 0),
        "linear" => (InterpolateAttributeZero, LinearSample, 0),
        "position" => ([.. ExportAndEnd(2, 3, 2, 3)], PerspCenter | PosX | PosY, PositionAtSample),
        // v0/v1 PERSP_SAMPLE, v2 POS_X_FLOAT, v3 POS_Y_FLOAT.
        _ => ([Interp(4, 0, 0, 0, 0), Interp(4, 1, 0, 0, 1), .. ExportAndEnd(4, 2, 3, 4)], PerspSample | PosX | PosY, PositionAtSample),
    };

    [Theory]
    [MemberData(nameof(SampleZeroReaders))]
    public void SampleZero_AsDrawState_IsOneProgramForBothFramesOfACheckerboard(string reader)
    {
        var (words, inputs, control) = SampleZeroReader(reader);
        Gen5MslShader Of(uint[] locations, bool perDraw)
        {
            var state = SampleZeroState(locations, inputs, control);
            return Compile(words, inputs, cntl: [0], supportsPerVertex: false,
                sampleZeroState: perDraw ? PixelSampleZero.WithLocationsPerDraw(state) : state);
        }

        Assert.NotEqual(Of(MixedLocations, false).Source, Of(Mirrored(MixedLocations), false).Source);
        var shader = Of(MixedLocations, true);
        Assert.Equal(shader.Source, Of(Mirrored(MixedLocations), true).Source);
        Assert.True(shader.ReadsSampleOffsets);
        Assert.False(Of(MixedLocations, false).ReadsSampleOffsets);
        AssertCompiles(shader);
    }

    // Bit for bit: the numbers are the same, and only their way into the shader differs.
    [Theory]
    [MemberData(nameof(SampleZeroReaders))]
    public void SampleZero_AsDrawState_DrawsTheSameBitsAsTheConstants(string reader)
    {
        if (SkipWithoutMetalDevice($"the per-draw sample-zero render test ({reader})")) return;

        var (words, inputs, control) = SampleZeroReader(reader);
        foreach (var locations in new[] { MixedLocations, Mirrored(MixedLocations), StandardLocations, Mirrored(StandardLocations), Locations(4, 4, 12, 12), Locations(12, 12, 4, 4) })
        {
            var state = SampleZeroState(locations, inputs, control);
            uint[] Draw(ulong of, float[]? offsets) => Render(SampleZeroVertexSource, "sample_zero_vs", 3, words, inputs,
                Gen5PixelOutputKind.Float, languageVersion: null, cntl: [0], sampleZeroState: of, supportsPerVertex: false, sampleOffsets: offsets);
            var constants = Draw(state, null);
            Assert.Equal(constants, Draw(PixelSampleZero.WithLocationsPerDraw(state), OffsetsOf(locations)));
            Assert.Contains(constants, static word => word != 0);
        }
    }

    [Fact]
    public void SampleZero_AsDrawState_PerVertexBarycentricsDrawTheSameBits()
    {
        if (SkipWithoutMetalDevice("the per-draw sample-zero per-vertex render test")) return;
        if (!MetalNative.SupportsPerVertexPixelInputs)
        {
            output.WriteLine("Per-vertex pixel inputs need MSL 4.0 on an Apple10 GPU; the render test skipped.");
            return;
        }

        var inputs = PerspSample | LinearSample;
        uint[] words = [Interp(5, 2, 0, 0, 0), Interp(6, 0, 0, 0, 0), Interp(6, 1, 0, 0, 1), Interp(7, 0, 0, 0, 2),
            Interp(7, 1, 0, 0, 3), .. ExportAndEnd(5, 6, 7, 7)];
        foreach (var locations in new[] { MixedLocations, Mirrored(MixedLocations) })
        {
            var state = SampleZeroState(locations, inputs);
            uint[] Draw(ulong of, float[]? offsets) => Render(SampleZeroVertexSource, "sample_zero_vs", 3, words, inputs, Gen5PixelOutputKind.Float,
                Gen5MslShader.PerVertexInputsLanguageVersion, cntl: [0], sampleZeroState: of, sampleOffsets: offsets);
            Assert.Equal(Draw(state, null), Draw(PixelSampleZero.WithLocationsPerDraw(state), OffsetsOf(locations)));
        }
    }
}
