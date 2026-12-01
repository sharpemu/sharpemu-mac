// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Packed FP16 interpolants (upstream 8c32abf9dd): a param the pixel program reads as two f16 halves per dword is
/// exported as uint4 (ShaderCompileRequest.PackedParameterMask) and read as uint4 (Gen5PixelInputMapping
/// .PackedLocations), never through a float varying (MetalPackedVaryingProbeTests). The device tests run the
/// translated vertex program against a reader of its raw param bits, and a param of NaN, Inf and subnormal halves
/// through the translated pixel program's V_INTERP_*_F16 reads, compared with the CPU reference.
/// </summary>
public sealed class Gen5MslPackedInterpolantTests(ITestOutputHelper output)
{
    private const uint Size = 4;
    private const uint Fp16InterpMode = 1u << 19;
    private const uint FlatShade = 0x400;
    private const uint PerspCenter = 1u << 1;
    private const uint OpP1llF16 = 0x342, OpP2F16 = 0x35A;
    private const uint V0 = 256, V1 = 257;
    private const uint KeptHigh = 0xABCD0000;

    // One dword per channel: halves (low, high) = (f16 subnormal, NaN), (-Inf, +Inf), (1.0, -subnormal), (NaN, +0).
    // The first is an f32 NaN with a payload and the last an f32 denormal.
    private static readonly uint[] Pairs = [0x7FC00001, 0x7C00FC00, 0x83FF3C00, 0x0000FFFF];

    private static uint[] Vop3Interp(uint opcode, uint vdst, uint attribute, uint channel, uint src1, uint src2 = 0,
        bool high = false) =>
    [
        0xD4000000u | (opcode << 16) | vdst,
        attribute | (channel << 6) | (high ? 0x100u : 0u) | (src1 << 9) | (src2 << 18),
    ];

    // A full-screen triangle from the vertex index in v5, then exp param0 of the four pairs.
    private static uint[] VertexWords(bool compressed = false) =>
    [
        0x36140A81,             // v_and_b32 v10, 1, v5
        0x7E160D0A,             // v_cvt_f32_u32 v11, v10
        0x101616F6,             // v_mul_f32 v11, 4.0, v11
        0x061616F3,             // v_add_f32 v11, -1.0, v11
        0x2C180A81,             // v_lshrrev_b32 v12, 1, v5
        0x7E1A0D0C,             // v_cvt_f32_u32 v13, v12
        0x101A1AF6,             // v_mul_f32 v13, 4.0, v13
        0x061A1AF3,             // v_add_f32 v13, -1.0, v13
        0x7E280280,             // v_mov_b32 v20, 0
        0x7E2A02F2,             // v_mov_b32 v21, 1.0
        0xF80008CF, 0x15140D0B, // exp pos0 v11, v13, v20, v21 done
        0x7E0202FF, Pairs[0],   // v_mov_b32 v1, pair 0
        0x7E0402FF, Pairs[1],   // v_mov_b32 v2, pair 1
        0x7E0602FF, Pairs[2],   // v_mov_b32 v3, pair 2
        0x7E0802FF, Pairs[3],   // v_mov_b32 v4, pair 3
        compressed ? 0xF800060F : 0xF800020F, 0x04030201, // exp param0 v1, v2, v3, v4 (compr)
        0xBF810000,             // s_endpgm
    ];

    private static bool TryCompileVertex(uint packedMask, bool compressed, out Gen5MslShader shader, out string error)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("packed-vs", VertexWords(compressed), 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Vertex, requiredVertexOutputCount: 1,
            packedParameterMask: packedMask);
        return Gen5MslTranslator.TryCompileProgram(request, out shader, out error);
    }

    private static Gen5MslShader CompileVertex(uint packedMask)
    {
        Assert.True(TryCompileVertex(packedMask, compressed: false, out var shader, out var error), error);
        return shader;
    }

    // Channel c of param 0: v4 = V_INTERP_MOV P0 (the raw dword), v5 / v6 = V_INTERP_P1LL_F16 of the low / high
    // half, v7 = V_INTERP_P2_F16 over v6 into v7's low half (its high half preset to KeptHigh).
    private static uint[] PixelWords(uint channel) =>
    [
        0x7E0E02FF, KeptHigh,                           // v_mov_b32 v7, KeptHigh
        Gen5MslPixelInputTests.Interp(4, 2, 0, channel, 2),
        .. Vop3Interp(OpP1llF16, 5, 0, channel, V0),
        .. Vop3Interp(OpP1llF16, 6, 0, channel, V0, high: true),
        .. Vop3Interp(OpP2F16, 7, 0, channel, V1, 262),
        .. Gen5MslPixelInputTests.ExportAndEnd(4, 5, 6, 7),
    ];

    [Fact]
    public void APackedParamIsExportedAsItsBits()
    {
        var packed = CompileVertex(packedMask: 1).Source;
        Assert.Contains("    uint4 param0 [[user(locn0)]];", packed, StringComparison.Ordinal);
        Assert.Matches(@"uint4\(v\[?1\]?, v\[?2\]?, v\[?3\]?, v\[?4\]?\)", packed);

        var plain = CompileVertex(packedMask: 0).Source;
        Assert.Contains("    float4 param0 [[user(locn0)]];", plain, StringComparison.Ordinal);
    }

    [Fact]
    public void ACompressedPackedExportIsRefused()
    {
        Assert.False(TryCompileVertex(packedMask: 1, compressed: true, out _, out var error));
        Assert.Contains("packed FP16", error, StringComparison.Ordinal);
    }

    [Fact]
    public void APackedSlotIsAUintInputOfEveryKind()
    {
        uint[] words = PixelWords(0);

        var perVertex = Gen5MslPixelInputTests.Compile(words, PerspCenter, cntl: [Fp16InterpMode],
            outputKind: Gen5PixelOutputKind.Uint);
        Assert.Contains("vertex_value<uint4> attr0 [[user(locn0)]];", perVertex.Source, StringComparison.Ordinal);

        var fromPrimitive = Gen5MslPixelInputTests.Compile(words, PerspCenter, cntl: [Fp16InterpMode],
            supportsPerVertex: false, fromPrimitive: true, outputKind: Gen5PixelOutputKind.Uint);
        Assert.Contains("uint4 attr0_v0 [[user(locn0_v0)]];", fromPrimitive.Source, StringComparison.Ordinal);

        var flat = Gen5MslPixelInputTests.Compile(words, PerspCenter, cntl: [Fp16InterpMode | FlatShade],
            supportsPerVertex: false, outputKind: Gen5PixelOutputKind.Uint);
        Assert.Contains("uint4 attr0 [[user(locn0), flat]];", flat.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void APackedSlotWithoutVertexValuesIsRefused()
    {
        // Neither per-vertex inputs nor the primitive's copies, and not FLAT_SHADE: the P1/P2 halves cannot be formed.
        Assert.ThrowsAny<Exception>(() => Gen5MslPixelInputTests.Compile(PixelWords(0), PerspCenter,
            cntl: [Fp16InterpMode], supportsPerVertex: false, outputKind: Gen5PixelOutputKind.Uint));
    }

    [Fact]
    public void TheVertexStageExportsEveryPairExactly()
    {
        if (SkipWithoutMetalDevice("the packed param export draw")) return;

        var shader = CompileVertex(packedMask: 1);
        var source = shader.Source + """

            struct PackedReaderIn
            {
                uint4 param0 [[user(locn0), flat]];
            };

            fragment uint4 packed_reader_fs(PackedReaderIn in [[stage_in]])
            {
                return in.param0;
            }
            """;
        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var error), $"{error}\n{source}");
        var resources = new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 256)];
        Assert.True(
            MetalNative.TryRenderTriangles(
                library, shader.EntryPoint, "packed_reader_fs",
                [(resources, (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)], [], 3, Size, Size,
                MetalNative.Rgba32UintPixelFormat, out var texels, out error),
            error);
        for (var texel = 0; texel < Size * Size; texel++)
        {
            for (var channel = 0; channel < 4; channel++)
            {
                Assert.Equal(Pairs[channel], BitConverter.ToUInt32(texels, (texel * 16) + (channel * 4)));
            }
        }
    }

    private static readonly string PackedVertexSource = $$"""
        #include <metal_stdlib>
        using namespace metal;
        struct PackedVsOut
        {
            float4 position [[position]];
            uint4 param0 [[user(locn0)]];
        };
        vertex PackedVsOut packed_vs(uint id [[vertex_id]])
        {
            const float2 corners[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
            PackedVsOut out;
            out.position = float4(corners[id], 0.0f, 1.0f);
            out.param0 = uint4({{Pairs[0]}}u, {{Pairs[1]}}u, {{Pairs[2]}}u, {{Pairs[3]}}u);
            return out;
        }
        """;

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(2u)]
    [InlineData(3u)]
    public void TheHalfReadsOfAFlatPackedSlotMatchTheReference(uint channel)
    {
        if (SkipWithoutMetalDevice("the packed FP16 interpolation draw")) return;

        var shader = Gen5MslPixelInputTests.Compile(PixelWords(channel), PerspCenter, cntl: [Fp16InterpMode | FlatShade],
            supportsPerVertex: false, outputKind: Gen5PixelOutputKind.Uint);
        Assert.True(MetalNative.TryCompileLibrary(PackedVertexSource, out var vertexLibrary, out var error), error);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var fragmentLibrary, out error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryRenderTriangles(
                vertexLibrary, "packed_vs", fragmentLibrary, shader.EntryPoint, 3, Size, Size,
                MetalNative.Rgba32UintPixelFormat, out var texels, out error),
            $"{error}\n{shader.Source}");

        var pair = Pairs[channel];
        var low = (ushort)pair;
        var high = (ushort)(pair >> 16);
        for (var texel = 0; texel < Size * Size; texel++)
        {
            uint Read(int component) => texels[(texel * 4) + component];

            // V_INTERP_MOV P0: the dword, NaN payload and denormal included.
            Assert.Equal(pair, Read(0));
            // FLAT_SHADE: P10 = 0, so P1LL is the half widened to f32 exactly.
            AssertWidened(low, Read(1));
            AssertWidened(high, Read(2));
            // P20 = 0, so P2 narrows the f32 P1 result back to the same half and keeps the high half.
            var result = Read(3);
            Assert.Equal(KeptHigh >> 16, result >> 16);
            AssertSameHalf(high, (ushort)result);
        }
    }

    private static bool IsHalfNaN(ushort bits) => (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0;

    private static void AssertWidened(ushort half, uint actual)
    {
        var expected = (float)BitConverter.UInt16BitsToHalf(half);
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(BitConverter.UInt32BitsToSingle(actual)), $"0x{half:X4} widened to 0x{actual:X8}");
            return;
        }

        Assert.Equal(BitConverter.SingleToUInt32Bits(expected), actual);
    }

    private static void AssertSameHalf(ushort expected, ushort actual)
    {
        if (IsHalfNaN(expected))
        {
            Assert.True(IsHalfNaN(actual), $"0x{expected:X4} narrowed to 0x{actual:X4}");
            return;
        }

        Assert.Equal(expected, actual);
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
