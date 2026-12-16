// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Pins down what Metal's interpolant&lt;T, P&gt;::interpolate_at_offset measures its offset from, in which units and with
/// which y direction, on a 1-sample and a 4x multisampled target. A no_perspective varying carries the window
/// coordinates, so the value read back minus the pixel's integer corner is the point the hardware evaluated at.
/// The sample-zero translation (PixelSampleZero) converts the guest's offsets from the pixel centre with this finding.
/// </summary>
public sealed class MetalInterpolateAtOffsetProbeTests(ITestOutputHelper output)
{
    private const uint Width = 8;
    private const uint Height = 4;

    private static string Source(float offsetX, float offsetY) => $$"""
        #include <metal_stdlib>
        using namespace metal;
        struct VsOut
        {
            float4 position [[position]];
            float2 window [[user(locn0)]];
        };
        vertex VsOut probe_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
            VsOut out;
            out.position = float4(corners[id], 0.5, 1.0);
            out.window = float2((corners[id].x + 1.0) * 0.5 * {{Width}}.0, (1.0 - corners[id].y) * 0.5 * {{Height}}.0);
            return out;
        }
        struct PsIn
        {
            float4 position [[position]];
            interpolant<float2, interpolation::no_perspective> window [[user(locn0)]];
        };
        fragment float4 probe_fs(PsIn in [[stage_in]])
        {
            const float2 corner = floor(in.position.xy);
            return float4(in.window.interpolate_at_offset(float2({{F(offsetX)}}, {{F(offsetY)}})) - corner,
                in.window.interpolate_at_center() - corner);
        }
        """;

    private static string F(float value) => value.ToString("0.0######", CultureInfo.InvariantCulture) + "f";

    // The offset Metal takes and where it evaluates inside the pixel (fraction from the pixel's upper-left corner,
    // y down): the finding the sample-zero translation relies on.
    [Theory]
    [InlineData(1u, 0.0f, 0.0f, 0.0f, 0.0f)]
    [InlineData(1u, 0.5f, 0.5f, 0.5f, 0.5f)]
    [InlineData(1u, 0.25f, 0.75f, 0.25f, 0.75f)]
    [InlineData(1u, 0.9375f, 0.0625f, 0.9375f, 0.0625f)]
    [InlineData(1u, 0.4375f, 0.1875f, 0.4375f, 0.1875f)]
    [InlineData(4u, 0.0f, 0.0f, 0.0f, 0.0f)]
    [InlineData(4u, 0.25f, 0.75f, 0.25f, 0.75f)]
    [InlineData(4u, 0.9375f, 0.0625f, 0.9375f, 0.0625f)]
    public void InterpolateAtOffset_MeasuresFromThePixelsUpperLeftCorner(
        uint samples, float offsetX, float offsetY, float expectedX, float expectedY)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the interpolate_at_offset probe without a Metal device.");
            output.WriteLine("No Metal device on this host; the probe skipped.");
            return;
        }

        var (atX, atY, centerX, centerY) = Probe(samples, offsetX, offsetY);
        output.WriteLine(FormattableString.Invariant(
            $"{samples}x offset ({offsetX}, {offsetY}) -> evaluated at ({atX}, {atY}); centre ({centerX}, {centerY})"));
        Assert.Equal(0.5f, centerX, 1e-4f);
        Assert.Equal(0.5f, centerY, 1e-4f);
        Assert.Equal(expectedX, atX, 1e-4f);
        Assert.Equal(expectedY, atY, 1e-4f);
    }

    private static (float AtX, float AtY, float CenterX, float CenterY) Probe(uint samples, float offsetX, float offsetY)
    {
        var source = Source(offsetX, offsetY);
        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var error), $"{error}\n{source}");
        Assert.True(
            MetalNative.TryRenderTriangles(library, "probe_vs", library, "probe_fs", 3, Width, Height,
                MetalNative.Rgba32FloatPixelFormat, out var texels, out error, sampleCount: samples),
            error);
        // Every pixel must agree; report the one at (5, 2).
        float Texel(uint x, uint y, int component) => BitConverter.UInt32BitsToSingle(texels[(((y * Width) + x) * 4) + component]);
        for (var y = 0u; y < Height; y++)
        {
            for (var x = 0u; x < Width; x++)
            {
                for (var component = 0; component < 4; component++)
                {
                    Assert.Equal(Texel(5, 2, component), Texel(x, y, component), 1e-4f);
                }
            }
        }

        return (Texel(5, 2, 0), Texel(5, 2, 1), Texel(5, 2, 2), Texel(5, 2, 3));
    }
}
