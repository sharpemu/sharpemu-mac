// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// One VS parameter read by a smooth and by a flat input slot (Gen5PixelInputMapping.SmoothSlotsSharingFlatParameter):
/// one title's hair strands export coverage beside the strand and segment number, and the vertex stage writes it once.
/// </summary>
public sealed partial class Gen5MslPixelInputTests
{
    // Slot 0 interpolates param 0's x, slot 1 (FLAT_SHADE, the same param) reads its y through P0.
    private static readonly uint[] SmoothAndFlat =
    [
        Interp(4, 0, 0, 0, 0),
        Interp(5, 2, 1, 1, 2),
        Interp(4, 1, 0, 0, 1),
        .. ExportAndEnd(4, 5, 5, 5),
    ];

    private static readonly uint[] SmoothAndFlatControls = [0, 0x400];

    [Fact]
    public void SmoothSlotSharingAFlatParameter_ReadsItsVertices()
    {
        var shader = Compile(SmoothAndFlat, PerspCenter, cntl: SmoothAndFlatControls);
        Assert.True(shader.UsesPerVertexInputs);
        Assert.Contains("vertex_value<float4> attr0 [[user(locn0)]];", shader.Source, StringComparison.Ordinal);
        // No input at a location of its own, which the vertex stage never writes.
        Assert.DoesNotContain("attr1", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("locn1", shader.Source, StringComparison.Ordinal);
        Assert.Contains("v5 = as_type<uint>(sharpemu_in.attr0.get(vertex_index::first)[1]);", shader.Source, StringComparison.Ordinal);
        Assert.Equal(1u, shader.InputLocationMask);
        AssertCompiles(shader);
    }

    [Fact]
    public void SmoothAndFlatSlotsOfDifferentParameters_StayHostInterpolated()
    {
        var shader = Compile(SmoothAndFlat, PerspCenter, cntl: [0, 0x401]);
        Assert.False(shader.UsesPerVertexInputs);
        Assert.Contains("float4 attr0 [[user(locn0)]];", shader.Source, StringComparison.Ordinal);
        Assert.Contains("float4 attr1 [[user(locn1), flat]];", shader.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void SmoothSlotSharingAFlatParameter_ReadsTheVertexCopiesOfThePrimitive()
    {
        var shader = Compile(SmoothAndFlat, PerspCenter, cntl: SmoothAndFlatControls, supportsPerVertex: false, fromPrimitive: true);
        Assert.False(shader.UsesPerVertexInputs);
        Assert.Contains("float4 attr0_v2 [[user(locn0_v2)]];", shader.Source, StringComparison.Ordinal);
        Assert.Contains("v5 = as_type<uint>(sharpemu_in.attr0_v0[1]);", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    [Fact]
    public void SmoothSlotSharingAFlatParameter_TakesTheHostsCopyWithoutPerVertexInputs()
    {
        var shader = Compile(SmoothAndFlat, PerspCenter, cntl: SmoothAndFlatControls, supportsPerVertex: false,
            manualInterpolation: true);
        Assert.False(shader.UsesPerVertexInputs);
        Assert.Contains("float4 attr0 [[user(locn0), flat]];", shader.Source, StringComparison.Ordinal);
        Assert.Contains("float4 interp0_0 [[user(locn0_i0)]];", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("locn1", shader.Source, StringComparison.Ordinal);
        AssertCompiles(shader);
    }

    // One triangle: param0.x is 10, 20 and 40 at its vertices, param0.y a number packed as the strands' is (the strand in
    // the top nine bits), so its float forms include a denormal and a NaN, and differ per vertex in the low bits.
    private const string StrandVertexSource = """
        #include <metal_stdlib>
        using namespace metal;
        struct VsOut
        {
            float4 position [[position]];
            float4 param0 [[user(locn0)]];
            float4 param1 [[user(locn1)]];
            float4 interp0_0 [[user(locn0_i0)]];
        };
        vertex VsOut strand_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
            const float values[3] = { 10.0, 20.0, 40.0 };
            VsOut out = {};
            out.position = float4(corners[id], 0.5, 1.0);
            out.param0 = float4(values[id], as_type<float>((STRANDu << 23) | (0x123u + id)), 0.0, 1.0);
            out.interp0_0 = out.param0;
            return out;
        }
        """;

    [Theory]
    [InlineData(0u, false)]
    [InlineData(5u, false)]
    [InlineData(255u, false)]
    [InlineData(511u, false)]
    [InlineData(0u, true)]
    [InlineData(5u, true)]
    [InlineData(255u, true)]
    public void SmoothAndFlatSlotsOfOneParameterRenderBothValues(uint strand, bool manualInterpolation)
    {
        if (SkipWithoutMetalDevice("the smooth and flat slot render test")) return;
        if (!manualInterpolation && !MetalNative.SupportsPerVertexPixelInputs)
        {
            output.WriteLine("Per-vertex pixel inputs need MSL 4.0 on an Apple10 GPU; the render test skipped.");
            return;
        }

        var texels = Render(StrandVertexSource.Replace("STRAND", strand.ToString(System.Globalization.CultureInfo.InvariantCulture)),
            "strand_vs", 3, SmoothAndFlat, PerspCenter, Gen5PixelOutputKind.Uint,
            languageVersion: manualInterpolation ? null : Gen5MslShader.PerVertexInputsLanguageVersion, cntl: SmoothAndFlatControls,
            manualInterpolation: manualInterpolation);

        var vertices = new (double X, double Y)[] { (0, TargetHeight * 1.0), (0, -TargetHeight * 1.0), (TargetWidth * 2.0, TargetHeight * 1.0) };
        double[] values = [10, 20, 40];
        foreach (var (x, y) in new (uint, uint)[] { (1, 1), (7, 3), (12, 6) })
        {
            var texel = ((y * TargetWidth) + x) * 4;
            var actual = BitConverter.UInt32BitsToSingle(texels[texel]);
            var expected = Interpolate(vertices, values, x + 0.5, y + 0.5);
            Assert.True(Math.Abs(actual - expected) < 1e-3, $"({x},{y}): {actual} != {expected}");
            Assert.Equal((strand << 23) | 0x123u, texels[texel + 1]);
        }
    }

    // The same param from a mesh function, as one title's layered ground gets it: a primitive shader runs as one.
    private const string SharedSlotMeshSource = """

        struct SharedSlotMeshVertex
        {
            float4 position [[position]];
            float4 param0 [[user(locn0)]];
        };
        using SharedSlotMesh = metal::mesh<SharedSlotMeshVertex, void, 3, 1, metal::topology::triangle>;
        [[mesh, max_total_threads_per_threadgroup(1)]] void shared_slot_mesh(SharedSlotMesh output)
        {
            const float2 corners[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
            const float values[3] = { 10.0, 20.0, 40.0 };
            output.set_primitive_count(1);
            for (uint id = 0; id < 3; id++)
            {
                SharedSlotMeshVertex corner;
                corner.position = float4(corners[id], 0.5, 1.0);
                corner.param0 = float4(values[id], 100.0 + float(id), 0.0, 1.0);
                output.set_vertex(id, corner);
                output.set_index(id, uchar(id));
            }
        }
        """;

    [Fact]
    public void SmoothAndFlatSlotsOfAMeshParameterRenderBothValues()
    {
        if (SkipWithoutMetalDevice("the smooth and flat slot mesh render test")) return;
        if (!MetalNative.SupportsPerVertexPixelInputs)
        {
            output.WriteLine("Per-vertex pixel inputs need MSL 4.0 on an Apple10 GPU; the render test skipped.");
            return;
        }

        var shader = Compile(SmoothAndFlat, PerspCenter, cntl: SmoothAndFlatControls);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source + SharedSlotMeshSource,
            Gen5MslShader.PerVertexInputsLanguageVersion, out var library, out var error), error);
        Assert.True(MetalNative.TryRenderMesh(library, "shared_slot_mesh", shader.EntryPoint, [], 1, 1,
            TargetWidth, TargetHeight, out var pixels, out error), error);

        var vertices = new (double X, double Y)[] { (0, TargetHeight * 1.0), (0, -TargetHeight * 1.0), (TargetWidth * 2.0, TargetHeight * 1.0) };
        double[] values = [10, 20, 40];
        foreach (var (x, y) in new (uint, uint)[] { (1, 1), (7, 3), (12, 6) })
        {
            var texel = ((y * TargetWidth) + x) * 4;
            Assert.Equal(Interpolate(vertices, values, x + 0.5, y + 0.5), pixels[texel], 3);
            Assert.Equal(100f, pixels[texel + 1]);
        }
    }
}
