// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// What Gen5InterpolantPacking rests on: a component of a stage input is interpolated to the same bits whatever vector and
/// component it lies in, and a half to the same number in a half4 as in a float4, at every interpolation location, with
/// clipped triangles and any W.
/// </summary>
public sealed class MetalPackedInterpolantProbeTests(ITestOutputHelper output)
{
    private const uint Size = 128;
    private const uint Triangles = 4096;

    private static string Source(string qualifier, string position) => $$"""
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
            float4 full_a [[user(full_a){{qualifier}}]];
            half4 half_a [[user(half_a){{qualifier}}]];
            half4 half_b [[user(half_b){{qualifier}}]];
            float4 full_b [[user(full_b){{qualifier}}]];
        };
        vertex VsOut probe_vs(uint id [[vertex_id]])
        {
            const uint seed = (id / 3u) * 64u + 1u;
            const float2 corner = float2(unit(seed), unit(seed + 1u)) * 2.0f - 1.0f +
                (float2(unit(seed + 2u + id), unit(seed + 90001u + id)) - 0.5f) * 0.6f;
            const float w = exp2(unit(seed + 180001u + id) * 4.0f - 2.0f);
            const float full = unit(seed + 5u + id) * 20.0f - 10.0f;
            const half value = half(unit(seed + 7001u + id) * 3.0f - 1.0f);
            VsOut out;
            out.position = {{position}};
            out.full_a = float4(full, 1.0f, 2.0f, 3.0f);
            out.half_a = half4(value, 1.0h, 2.0h, 3.0h);
            out.half_b = half4(5.0h, 6.0h, 7.0h, value);
            out.full_b = float4(9.0f, float(value), full, 8.0f);
            return out;
        }
        // Flags and not bits: the resolve of a multisampled target averages, and an average of flags is 0 only for none.
        fragment float4 probe_fs(VsOut in [[stage_in]])
        {
            return float4(as_type<uint>(in.full_a[0]) != as_type<uint>(in.full_b[2]) ? 1.0f : 0.0f,
                as_type<uint>(float(in.half_a[0])) != as_type<uint>(float(in.half_b[3])) ? 1.0f : 0.0f,
                as_type<uint>(float(in.half_a[0])) != as_type<uint>(in.full_b[1]) ? 1.0f : 0.0f, in.full_a[0]);
        }
        """;

    public static TheoryData<string, string, uint> Cases()
    {
        var cases = new TheoryData<string, string, uint>();
        foreach (var position in new[]
                 {
                     "float4(corner * w, 0.5f * w, w)",
                     "float4(corner * w, (unit(seed + 270001u + id) * 3.0f - 1.0f) * w, w)",
                     "float4(corner * w, 0.5f * w, w) - float4(0.0f, 0.0f, 0.0f, id % 3u == 0u ? 4.0f : 0.0f)",
                 })
        {
            cases.Add("", position, 1);
            cases.Add(", center_no_perspective", position, 1);
            foreach (var qualifier in new[] { "centroid_perspective", "sample_perspective", "centroid_no_perspective", "sample_no_perspective" })
            {
                cases.Add(", " + qualifier, position, 4);
            }
        }

        return cases;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void AComponentHasItsBitsWhereverItLies(string qualifier, string position, uint samples)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the packed interpolant probe without a Metal device.");
            output.WriteLine("No Metal device on this host; the probe skipped.");
            return;
        }

        var source = Source(qualifier, position);
        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var error), $"{error}\n{source}");
        Assert.True(MetalNative.TryRenderTriangles(library, "probe_vs", library, "probe_fs", Triangles * 3, Size, Size,
            MetalNative.Rgba32FloatPixelFormat, out var texels, out error, sampleCount: samples), error);

        var values = new HashSet<uint>();
        for (var texel = 0; texel < texels.Length; texel += 4)
        {
            Assert.Equal((0u, 0u, 0u), (texels[texel], texels[texel + 1], texels[texel + 2]));
            values.Add(texels[texel + 3]);
        }

        Assert.True(values.Count > 1000, $"only {values.Count} values drawn");
    }
}
