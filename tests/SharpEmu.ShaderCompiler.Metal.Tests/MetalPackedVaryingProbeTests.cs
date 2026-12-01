// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Whether a packed FP16 pair (two f16 bit patterns in one dword) survives a Metal varying. The vertex function
/// writes the dwords into a float4 varying (as the MSL translator exported every param before packed parameters had
/// their own type) and into a uint4 one; the fragment function reads them back as bits. The patterns are the ones a
/// float varying is at risk with: f32 NaNs with payloads, signalling NaNs and f32 denormals (a pair whose high half
/// is +0, -0 or an f16 subnormal, which is every pair that only uses its low half).
/// </summary>
public sealed class MetalPackedVaryingProbeTests(ITestOutputHelper output)
{
    private const uint Size = 4;

    internal static readonly uint[] Patterns =
    [
        0x7FC00001, // f32 quiet NaN with a payload; halves 0x7FC0 (f16 NaN) and 0x0001 (f16 subnormal)
        0x7F800001, // f32 signalling NaN; halves 0x7F80 (f16 NaN) and 0x0001
        0x00003C00, // f32 denormal; halves +0 and 1.0
        0x80003C00, // f32 negative denormal; halves -0 and 1.0
        0xFFFF7E00, // f32 NaN; halves 0xFFFF and 0x7E00, both f16 NaNs
        0x7C00FC00, // halves +Inf and -Inf
        0x00010000, // f32 denormal; halves 0x0001 (f16 subnormal) and +0
        0x03FF8001, // halves 0x03FF and 0x8001, both f16 subnormals
    ];

    private static string Source(string type, string qualifier) => $$"""
        #include <metal_stdlib>
        using namespace metal;

        struct ProbeVsOut
        {
            float4 position [[position]];
            {{type}} a [[user(locn0)]];
            {{type}} b [[user(locn1)]];
        };

        struct ProbePsIn
        {
            {{type}} a [[user(locn0){{qualifier}}]];
            {{type}} b [[user(locn1){{qualifier}}]];
        };

        vertex ProbeVsOut probe_vs(uint id [[vertex_id]], constant uint* bits [[buffer(1)]])
        {
            const float2 corners[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
            ProbeVsOut out;
            out.position = float4(corners[id], 0.0f, 1.0f);
            out.a = as_type<{{type}}>(uint4(bits[0], bits[1], bits[2], bits[3]));
            out.b = as_type<{{type}}>(uint4(bits[4], bits[5], bits[6], bits[7]));
            return out;
        }

        fragment uint4 probe_fs(ProbePsIn in [[stage_in]], float4 xy [[position]])
        {
            return ((uint)xy.x & 1u) == 0u ? as_type<uint4>(in.a) : as_type<uint4>(in.b);
        }
        """;

    /// <summary>The bits each probe read back, by texel: even columns hold the first four patterns.</summary>
    private uint[] Render(string type, string qualifier)
    {
        Assert.True(MetalNative.TryCompileLibrary(Source(type, qualifier), out var library, out var error), error);
        var bits = new byte[Patterns.Length * sizeof(uint)];
        Buffer.BlockCopy(Patterns, 0, bits, 0, bits.Length);
        float[] unused = [0f];
        var dummy = new byte[sizeof(float)];
        Buffer.BlockCopy(unused, 0, dummy, 0, dummy.Length);
        Assert.True(
            MetalNative.TryRenderTriangles(
                library, "probe_vs", "probe_fs", [(dummy, 0), (bits, 1)], [], 3, Size, Size,
                MetalNative.Rgba32UintPixelFormat, out var texels, out error),
            error);
        var result = new uint[texels.Length / sizeof(uint)];
        Buffer.BlockCopy(texels, 0, result, 0, texels.Length);
        return result;
    }

    private int Mismatches(uint[] texels, string label)
    {
        var mismatches = 0;
        for (var texel = 0; texel < Size * Size; texel++)
        {
            var first = (texel % Size & 1) == 0 ? 0 : 4;
            for (var channel = 0; channel < 4; channel++)
            {
                var actual = texels[(texel * 4) + channel];
                var expected = Patterns[first + channel];
                if (actual != expected)
                {
                    if (mismatches++ < 8)
                    {
                        output.WriteLine($"{label}: texel {texel} channel {channel}: 0x{actual:X8} != 0x{expected:X8}");
                    }
                }
            }
        }

        output.WriteLine($"{label}: {mismatches} of {Size * Size * 4} components changed");
        return mismatches;
    }

    [Fact]
    public void AFlatUintVaryingCarriesEveryPairExactly()
    {
        if (SkipWithoutMetalDevice("the packed varying probe")) return;
        Assert.Equal(0, Mismatches(Render("uint4", ", flat"), "uint4 flat"));
    }

    /// <summary>
    /// A float4 varying, flat or smooth with the same value at every vertex: reported, not asserted, since what a
    /// float varying does to these bits is the device's and compiler's choice (a smooth one is interpolated, which
    /// is arithmetic). The translator gives packed parameters a uint varying either way.
    /// </summary>
    [Theory]
    [InlineData(", flat")]
    [InlineData("")]
    public void AFloatVaryingIsReported(string qualifier)
    {
        if (SkipWithoutMetalDevice("the packed varying probe")) return;
        Mismatches(Render("float4", qualifier), qualifier.Length == 0 ? "float4 smooth" : "float4 flat");
    }

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
