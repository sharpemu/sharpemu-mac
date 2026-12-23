// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The guest computes P0 + I(P1 - P0) + J(P2 - P0), so three equal vertex values come back bit for bit whatever I and J
/// round to. A plain smooth slot is an interpolated stage input here: this pins down that Metal's perspective
/// interpolation keeps that property at every interpolation location, clipped triangles included, so those slots stay on
/// the interpolator. A linear (no_perspective) one keeps it until the triangle is clipped, then drifts by a few ulp.
/// </summary>
public sealed class MetalInterpolationExactnessProbeTests(ITestOutputHelper output)
{
    private const uint Size = 128;
    private const uint Triangles = 4096;

    // The most a linear input of a clipped triangle was seen to move (Apple9): 4.
    private const float LinearClippedUlp = 4f;

    // Triangle t gives its three vertices the same four values (three of any exponent, one phase k/64) and hands them to
    // the pixel program a second time through a flat input. Only a pixel whose interpolated bits differ is written.
    private static string Source(string qualifier, bool perspective, string clip) => $$"""
        #include <metal_stdlib>
        using namespace metal;
        static uint hash(uint value)
        {
            value ^= value >> 16; value *= 0x85EBCA6Bu; value ^= value >> 13; value *= 0xC2B2AE35u;
            return value ^ (value >> 16);
        }
        static float unit(uint seed) { return float(hash(seed) & 0xFFFFFFu) / 16777216.0f; }
        struct VsOut
        {
            float4 position [[position]];
            float4 smooth_value [[user(locn0){{qualifier}}]];
            float4 flat_value [[user(locn1), flat]];
        };
        vertex VsOut probe_vs(uint id [[vertex_id]])
        {
            const uint triangle = id / 3u;
            const uint seed = triangle * 64u + 1u;
            const float2 origin = float2(unit(seed), unit(seed + 1u)) * 2.0f - 1.0f;
            const float reach = {{(clip == "xy" ? "9.0f" : "0.6f")}};
            const float2 corner = {{(clip == "fullscreen"
                ? "float2(id % 3u == 1u ? 3.0f : -1.0f, id % 3u == 2u ? 3.0f : -1.0f)"
                : "origin + (float2(unit(seed + 2u + id), unit(seed + 90001u + id)) - 0.5f) * reach")}};
            const float w = {{(perspective ? "exp2(unit(seed + 180001u + id) * 12.0f - 4.0f)" : "1.0f")}};
            VsOut out;
            const float depth = {{(clip == "z" ? "unit(seed + 270001u + id) * 3.0f - 1.0f" : "0.5f")}};
            out.position = {{(clip == "w"
                ? "float4(corner, 0.5f, 1.0f) * w - float4(0.0f, 0.0f, 0.0f, id % 3u == 0u ? 4.0f : 0.0f)"
                : "float4(corner * w, depth * w, w)")}};
            const uint3 bits = uint3(hash(seed + 7u), hash(seed + 8u), hash(seed + 9u));
            const float3 any = as_type<float3>((bits & 0x807FFFFFu) | ((100u + (bits >> 8) % 54u) << 23));
            out.flat_value = out.smooth_value = float4(any, float(hash(seed + 10u) % 64u) / 64.0f);
            return out;
        }
        fragment float4 probe_fs(VsOut in [[stage_in]])
        {
            const uint4 interpolated = as_type<uint4>(in.smooth_value), exact = as_type<uint4>(in.flat_value);
            const uint4 distance = select(exact - interpolated, interpolated - exact, interpolated > exact);
            const uint most = max(max(distance.x, distance.y), max(distance.z, distance.w));
            if (most == 0u) discard_fragment();
            return float4(1.0f, float(most), any(distance.w != 0u), 1.0f);
        }
        """;

    [Theory]
    [InlineData("", false, "none", 1u)]
    [InlineData("", false, "fullscreen", 1u)]
    [InlineData(", center_no_perspective", false, "fullscreen", 1u)]
    [InlineData(", center_no_perspective", true, "fullscreen", 1u)]
    [InlineData("", false, "xy", 1u)]
    [InlineData("", false, "z", 1u)]
    [InlineData("", false, "w", 1u)]
    [InlineData("", true, "none", 1u)]
    [InlineData("", true, "xy", 1u)]
    [InlineData("", true, "z", 1u)]
    [InlineData("", true, "w", 1u)]
    [InlineData(", center_no_perspective", false, "none", 1u)]
    [InlineData(", center_no_perspective", false, "xy", 1u)]
    [InlineData(", center_no_perspective", false, "z", 1u)]
    [InlineData(", center_no_perspective", false, "w", 1u)]
    [InlineData(", center_no_perspective", true, "none", 1u)]
    [InlineData(", center_no_perspective", true, "xy", 1u)]
    [InlineData(", center_no_perspective", true, "z", 1u)]
    [InlineData(", center_no_perspective", true, "w", 1u)]
    [InlineData(", centroid_perspective", true, "xy", 4u)]
    [InlineData(", centroid_perspective", true, "z", 4u)]
    [InlineData(", centroid_perspective", true, "w", 4u)]
    [InlineData(", sample_perspective", true, "xy", 4u)]
    [InlineData(", sample_perspective", true, "z", 4u)]
    [InlineData(", sample_perspective", true, "w", 4u)]
    [InlineData(", centroid_no_perspective", true, "xy", 4u)]
    [InlineData(", centroid_no_perspective", true, "z", 4u)]
    [InlineData(", centroid_no_perspective", true, "w", 4u)]
    [InlineData(", sample_no_perspective", true, "xy", 4u)]
    [InlineData(", sample_no_perspective", true, "z", 4u)]
    [InlineData(", sample_no_perspective", true, "w", 4u)]
    public void EqualVertexValues_ComeBackAsTheTranslatorAssumes(string qualifier, bool perspective, string clip, uint samples)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the interpolation exactness probe without a Metal device.");
            output.WriteLine("No Metal device on this host; the probe skipped.");
            return;
        }

        var source = Source(qualifier, perspective, clip);
        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var error), $"{error}\n{source}");
        Assert.True(
            MetalNative.TryRenderTriangles(library, "probe_vs", library, "probe_fs", Triangles * 3, Size, Size,
                MetalNative.Rgba32FloatPixelFormat, out var texels, out error, sampleCount: samples),
            error);
        var written = 0;
        var most = 0f;
        var phases = 0;
        for (var texel = 0; texel < texels.Length; texel += 4)
        {
            if (texels[texel] == 0) continue;
            written++;
            most = Math.Max(most, BitConverter.UInt32BitsToSingle(texels[texel + 1]));
            phases += texels[texel + 2] != 0 ? 1 : 0;
        }

        output.WriteLine($"'{qualifier}' perspective={perspective} clip={clip} {samples}x: {written} of {Size * Size} pixels differ, " +
            $"up to {most} ulp, {phases} in the phase");
        if (qualifier.Contains("no_perspective", StringComparison.Ordinal) && clip != "none")
        {
            Assert.InRange(most, 0f, LinearClippedUlp);
        }
        else
        {
            Assert.Equal(0, written);
        }
    }
}
