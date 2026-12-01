// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The device fact the Metal host's NonUniformSampledImageIndexingEnabled answer rests on: an argument buffer's array of
/// textures read at an element that differs between the lanes of one SIMD group returns, in every lane, the texture
/// that lane named - exactly what one case per element (the translator's path without the answer) returns. Both forms
/// are the shapes Gen5MslTranslator emits (TryIndexImageCandidates: a runtime element of the class array; otherwise one
/// `if (selector == N)` per candidate).
/// </summary>
public sealed class MetalNonUniformTextureIndexTests(ITestOutputHelper output)
{
    private const int Candidates = 8;
    private const int Lanes = 64;

    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;
        struct Candidates { array<texture2d<float>, 8> textures; };
        // A per-lane element: lanes of one SIMD group name different textures, and some name none.
        static uint element_of(uint lane) { return (lane * 5u + (lane >> 3)) % 9u; }
        kernel void indexed(constant Candidates& candidates [[buffer(0)]], device float4* out [[buffer(1)]],
            uint lane [[thread_position_in_grid]])
        {
            uint element = element_of(lane);
            float4 texel = float4(-1.0f);
            if (element < 8u) { texel = candidates.textures[element].read(uint2(lane & 3u, 0u)); }
            out[lane] = texel;
        }
        kernel void cases(constant Candidates& candidates [[buffer(0)]], device float4* out [[buffer(1)]],
            uint lane [[thread_position_in_grid]])
        {
            uint element = element_of(lane);
            float4 texel = float4(-1.0f);
            if (element == 0u) { texel = candidates.textures[0].read(uint2(lane & 3u, 0u)); }
            if (element == 1u) { texel = candidates.textures[1].read(uint2(lane & 3u, 0u)); }
            if (element == 2u) { texel = candidates.textures[2].read(uint2(lane & 3u, 0u)); }
            if (element == 3u) { texel = candidates.textures[3].read(uint2(lane & 3u, 0u)); }
            if (element == 4u) { texel = candidates.textures[4].read(uint2(lane & 3u, 0u)); }
            if (element == 5u) { texel = candidates.textures[5].read(uint2(lane & 3u, 0u)); }
            if (element == 6u) { texel = candidates.textures[6].read(uint2(lane & 3u, 0u)); }
            if (element == 7u) { texel = candidates.textures[7].read(uint2(lane & 3u, 0u)); }
            out[lane] = texel;
        }
        """;

    [Fact]
    public void ADivergentTextureElementReadsEachLanesOwnTextureAsTheCasesDo()
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the texture index test without a Metal device.");
            output.WriteLine("No Metal device on this host; the texture index test skipped.");
            return;
        }

        // Texture t, texel x holds (t, x, t + x, 1) in RGBA32Float.
        var textures = new nint[Candidates];
        for (var texture = 0; texture < Candidates; texture++)
        {
            var bytes = new byte[4 * 16];
            for (var x = 0; x < 4; x++)
            {
                float[] texel = [texture, x, texture + x, 1f];
                Buffer.BlockCopy(texel, 0, bytes, x * 16, 16);
            }

            textures[texture] = MetalNative.CreateTexture(125, 4, 1, 16, bytes, 1);
        }

        Assert.True(MetalNative.TryCompileLibrary(Source, out var library, out var error), error);
        Assert.True(MetalNative.TryRunOverTextureHandles(library, "indexed", textures, Lanes * 16, Lanes, out var indexed, out error), error);
        Assert.True(MetalNative.TryRunOverTextureHandles(library, "cases", textures, Lanes * 16, Lanes, out var cases, out error), error);

        var expected = new float[Lanes * 4];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var element = (lane * 5 + (lane >> 3)) % 9;
            float[] texel = element < Candidates ? [element, lane & 3, element + (lane & 3), 1f] : [-1f, -1f, -1f, -1f];
            texel.CopyTo(expected, lane * 4);
        }

        Assert.Equal(expected, Floats(cases));
        Assert.Equal(expected, Floats(indexed));
    }

    private static float[] Floats(byte[] bytes)
    {
        var values = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
