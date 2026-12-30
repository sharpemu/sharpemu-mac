// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>V_CVT_PKRTZ_F16_F32 as half() and a step back (Gen5MslCodegenOptions.PackHalfStep).</summary>
public sealed class MslPackHalfTests
{
    private const int Threads = 1024;

    // Every sign, exponent and upper 13 bits of the mantissa, with 32 patterns of the lower ten that a half drops (each
    // single bit, all but one, all, none): against integers alone, since the reference must not round.
    private const string Kernel = """
        #include <metal_stdlib>
        using namespace metal;
        static uint toward_zero(uint bits)
        {
            const uint sign = (bits >> 16) & 0x8000u, magnitude = bits & 0x7FFFFFFFu;
            if (magnitude > 0x7F800000u) return 0x7E00u;
            if (magnitude == 0x7F800000u) return sign | 0x7C00u;
            if (magnitude >= 0x477FE000u) return sign | 0x7BFFu;
            if (magnitude >= 0x38800000u) return sign | ((magnitude - 0x38000000u) >> 13);
            if (magnitude < 0x33800000u) return sign;
            return sign | (((magnitude & 0x7FFFFFu) | 0x800000u) >> (126u - (magnitude >> 23)));
        }
        kernel void pack_half_test(device uint* b [[buffer(0)]], uint t [[thread_position_in_threadgroup]])
        {
            uint wrong = 0u, first = 0u;
            for (uint i = 0u; i < 0x20000u; i++)
            {
                const uint pattern = i & 31u;
                const uint low = pattern < 10u ? 1u << pattern : pattern < 20u ? 0x3FFu ^ (1u << (pattern - 10u)) :
                    pattern == 20u ? 0u : pattern == 21u ? 0x3FFu : (pattern * 0x9E37u) & 0x3FFu;
                const uint bits = (t << 22) | ((i >> 5) << 10) | low;
                const float value = as_type<float>(bits);
                const half nearest = half(value);
                uint packed = uint(EXPRESSION);
                packed = (packed & 0x7FFFu) > 0x7C00u ? 0x7E00u : packed;
                if (packed != toward_zero(bits)) { wrong++; first = bits; }
            }
            b[t * 2u] = wrong;
            b[t * 2u + 1u] = first;
        }
        """;

    private static string Source(Gen5MslCodegenOptions options)
    {
        var instruction = new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop2, "VCvtPkrtzF16F32", [0u],
            [Gen5Operand.Vector(0), Gen5Operand.Vector(1)], [Gen5Operand.Vector(2)], null);
        var request = Gen5ComputeFixtures.RequestOrThrow(new Gen5ShaderProgram(0x1000, [instruction]), ShaderStage.Compute, localSizeX: 1);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader.Source;
    }

    [Fact]
    public void ThePackStepsBackFromTheNearestHalf()
    {
        var source = Source(new Gen5MslCodegenOptions());
        Assert.DoesNotContain("65504.0f", source, StringComparison.Ordinal);
        Assert.Equal(2, Expression.Matches(source).Count);
        foreach (var native in new[] { false, true })
        {
            var before = Source(new Gen5MslCodegenOptions { PackHalfStep = false, NativeFloatEdges = native });
            Assert.Contains("65504.0f", before, StringComparison.Ordinal);
            Assert.Empty(Expression.Matches(before));
        }
    }

    [Theory]
    [InlineData(0)] // safe
    [InlineData(1)] // relaxed, what the host compiles with
    [InlineData(2)] // fast
    public void TheStepRoundsEveryValueTowardZero(int mathMode)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the pack test without a Metal device.");
            return;
        }

        // The translator's own text, on the kernel's names.
        var match = Expression.Match(Source(new Gen5MslCodegenOptions()));
        Assert.True(match.Success);
        var expression = match.Value.Replace(match.Groups["half"].Value, "nearest").Replace(match.Groups["value"].Value, "value");
        Assert.True(MetalNative.TryCompileLibrary(Kernel.Replace("EXPRESSION", expression), out var library, out var error, (nuint)mathMode), error);
        Assert.True(MetalNative.TryExecuteOnBuffer(library, "pack_half_test", new byte[Threads * 2 * sizeof(uint)], Threads,
            out var bytes, out error), error);
        var result = new uint[Threads * 2];
        Buffer.BlockCopy(bytes, 0, result, 0, bytes.Length);
        for (var thread = 0; thread < Threads; thread++)
        {
            Assert.True(result[thread * 2] == 0u, $"{result[thread * 2]} values wrong, one is 0x{result[thread * 2 + 1]:X8}");
        }
    }

    private static readonly Regex Expression =
        new(@"ushort\(as_type<ushort>\((?<half>t\d+)\) - ushort\(abs\(float\(\k<half>\)\) > abs\((?<value>t\d+)\)\)\)", RegexOptions.CultureInvariant);
}
