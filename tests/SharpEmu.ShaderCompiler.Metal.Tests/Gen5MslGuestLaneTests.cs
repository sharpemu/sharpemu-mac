// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A wave64 graphics shader runs as 32-wide waves (a vertex shader as one lane) and spills to lanes past 31: each guest lane
/// keeps its own value, whether Gen5LaneSpillAnalysis covers the reload or not, by constant or by register
/// (Gen5MslTranslator.GuestLaneSlots; upstream's SpillLaneMask).
/// </summary>
public sealed class Gen5MslGuestLaneTests
{
    private const uint TargetSize = 8;

    // Lanes 20 and 52 of v9 hold s2 = 0x1111 and s3 = 0x2222: read back into s4 and s5 from their copies, then, after
    // v_mov_b32 v9, v9 (which ends the copies and changes nothing), into s6 and s7, and lane 52 through s8 into s10. Then
    // 77 is written to lane 52 through s8 and read into s11.
    private static readonly uint[] Spills =
    [
        0xBE8203FF, 0x00001111, 0xBE8303FF, 0x00002222, 0xD7610009, 0x02012802, 0xD7610009, 0x02016803,
        0xD7600004, 0x02012909, 0xD7600005, 0x02016909, 0x7E120309, 0xD7600006, 0x02012909, 0xD7600007,
        0x02016909, 0xBE8803B4, 0xD760000A, 0x02001109, 0xD7610009, 0x020010FF, 0x0000004D, 0xD760000B,
        0x02016909,
    ];

    // v_mov_b32 v0..v3 from four scalars; exp mrt0 v0, v1, v2, v3 done vm; s_endpgm
    private static uint[] Pixel(uint red, uint green, uint blue, uint alpha) =>
    [
        .. Spills, 0x7E000200 | red, 0x7E020200 | green, 0x7E040200 | blue, 0x7E060200 | alpha, 0xF800180F, 0x03020100, 0xBF810000,
    ];

    [Fact]
    public void OnlyTheFirstTwoReloadsAreCovered()
    {
        var plan = Gen5LaneSpillAnalysis.Analyze(Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("guest-lanes", Pixel(4, 5, 6, 7), 0, 0)));
        Assert.Equal([0x20u, 0x28u], plan!.CopyReads.Keys.Order());
    }

    // One pixel leaves most of its simdgroup's lanes without a thread; the whole target fills them.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EachGuestLaneOfAPixelWaveKeepsItsSpill(bool onePixel)
    {
        uint[] covered = Render(Pixel(4, 5, 6, 7), onePixel);
        uint[] indexed = Render(Pixel(10, 11, 6, 7), onePixel);
        for (var texel = 0; texel < covered.Length; texel += 4)
        {
            if (onePixel && texel != (int)((TargetSize + 1) * 4))
            {
                continue;
            }

            Assert.Equal([0x1111u, 0x2222u, 0x1111u, 0x2222u], covered[texel..(texel + 4)]);
            Assert.Equal([0x2222u, 77u, 0x1111u, 0x2222u], indexed[texel..(texel + 4)]);
        }
    }

    // A single-lane stage has no lane but the first; every other one is a slot.
    [Fact]
    public void AVertexProgramKeepsTheLanesItDoesNotRun()
    {
        // exp pos0 v0, v1, v2, v3 done; exp param0 v0, v1, v2, v3
        uint[] words = [.. Pixel(6, 7, 10, 11)[..^3], 0xF80008CF, 0x03020100, 0xF800020F, 0x03020100, 0xBF810000];
        var source = Gen5ComputeFixtures.CompileStageRequestOrThrow(words, ShaderStage.Vertex, requiredVertexOutputCount: 1).Source;
        Assert.Contains("sharpemu_lane_slot0 = ", source, StringComparison.Ordinal);
        Assert.Contains("s6 = sharpemu_lane_slot0;", source, StringComparison.Ordinal);
        Assert.Contains("s7 = sharpemu_lane_slot1;", source, StringComparison.Ordinal);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.CompilesOnDevice(source, out var error), error + source);
    }

    // A program whose reloads are all covered needs no slot: its text is what it was.
    [Fact]
    public void CoveredReloadsNeedNoSlot()
    {
        uint[] words = [.. Spills[..12], .. Pixel(4, 5, 4, 5)[Spills.Length..]];
        var source = Gen5ComputeFixtures.CompileStageRequestOrThrow(words, ShaderStage.Pixel).Source;
        Assert.DoesNotContain("sharpemu_lane_slot", source, StringComparison.Ordinal);
    }

    private static uint[] Render(uint[] words, bool onePixel)
    {
        var request = Gen5ComputeFixtures.RequestOrThrow(
            Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("guest-lanes", words, 0, 0)), ShaderStage.Pixel,
            pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Uint)], enableGraphicsSubgroupOperations: true);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return [];
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        const string Vertex = """

            struct GuestLaneVertex { float4 position [[position]]; };

            vertex GuestLaneVertex guest_lane_vs(uint id [[vertex_id]], constant float2* positions [[buffer(0)]])
            {
                return { float4(positions[id], 0.0f, 1.0f) };
            }
            """;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source + Vertex, out var library, out error), error + shader.Source);
        float[] triangle = onePixel ? [-0.8f, 0.8f, -0.4f, 0.8f, -0.8f, 0.4f] : [-1f, -1f, 3f, -1f, -1f, 3f];
        var positions = new byte[triangle.Length * sizeof(float)];
        Buffer.BlockCopy(triangle, 0, positions, 0, positions.Length);
        var resources = new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 256)];
        Assert.True(MetalNative.TryRenderTriangles(library, "guest_lane_vs", shader.EntryPoint, [(positions, 0)],
            [(resources, (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)], 3, TargetSize, TargetSize,
            MetalNative.Rgba32UintPixelFormat, out var texels, out error), error);
        var values = new uint[texels.Length / 4];
        Buffer.BlockCopy(texels, 0, values, 0, texels.Length);
        return values;
    }
}
