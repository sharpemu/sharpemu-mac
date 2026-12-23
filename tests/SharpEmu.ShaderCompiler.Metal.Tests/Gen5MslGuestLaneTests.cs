// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A wave64 graphics shader runs as 32-wide waves (a vertex shader as one lane) and spills to lanes past 31: each guest lane
/// keeps its own value, whether Gen5LaneSpillAnalysis covers the reload or not, by constant or by register
/// (Gen5MslTranslator.GuestLaneSlots; upstream's SpillLaneMask). A lane chosen at run time is kept as well, and whole-wave
/// code that writes the register replaces what its lanes held.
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

    // v_mov_b32 v9, 0; s_mov_b32 s2, 0x1111; s_mov_b32 s8, lane; v_writelane_b32 v9, s2, s8; v_readlane_b32 s4, v9, s8
    [Theory]
    [InlineData(8u, true)]
    [InlineData(8u, false)]
    [InlineData(40u, true)]
    [InlineData(40u, false)]
    public void ASpillToALaneChosenAtRunTimeIsReadBack(uint lane, bool onePixel) => AssertPixels(
        [0x7E120280, 0xBE8203FF, 0x00001111, 0xBE880380 + lane, 0xD7610009, 0x02001002, 0xD7600004, 0x02001109, .. ExportS4],
        0x1111u, onePixel);

    // s_mov_b32 s2, 0x1111; v_writelane_b32 v9, s2, 52; s_mov_b64 s[12:13], exec; s_mov_b64 exec, -1 (or 0x0F, which leaves
    // lane 52 off); v_mov_b32 v9, 5; s_mov_b64 exec, s[12:13]; v_readlane_b32 s4, v9, 52
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void AWriteReplacesWhatAGuestLaneHeldWhereExecHasIt(bool wholeWave, bool onePixel) => AssertPixels(
        [
            0xBE8203FF, 0x00001111, 0xD7610009, 0x02016802, 0xBE8C047E, wholeWave ? 0xBEFE04C1 : 0xBEFE048F, 0x7E120285,
            0xBEFE040C, 0xD7600004, 0x02016909, .. ExportS4,
        ],
        wholeWave ? 5u : 0x1111u, onePixel);

    // The same in a stage of one lane, whose guest EXEC is kept only for the slots.
    [Fact]
    public void AVertexProgramReleasesALaneAWholeWaveWriteReplaced()
    {
        uint[] words =
        [
            0xBE8203FF, 0x00001111, 0xD7610009, 0x02016802, 0xBE8C047E, 0xBEFE04C1, 0x7E120285, 0xBEFE040C, 0xD7600004, 0x02016909,
            .. ExportS4[..4], 0xF80008CF, 0x03020100, 0xF800020F, 0x03020100, 0xBF810000,
        ];
        var source = Gen5ComputeFixtures.CompileStageRequestOrThrow(words, ShaderStage.Vertex, requiredVertexOutputCount: 1).Source;
        var release = source.IndexOf("sharpemu_lanes_held_v9 &= ~sharpemu_guest_exec;", StringComparison.Ordinal);
        Assert.InRange(source.LastIndexOf("sharpemu_guest_exec = ", release, StringComparison.Ordinal),
            source.IndexOf("sharpemu_lanes_held_v9 |= 4503599627370496ul;", StringComparison.Ordinal), release);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.CompilesOnDevice(source, out var error), error + source);
    }

    // v_mov_b32 v0..v3, s4; exp mrt0 v0, v1, v2, v3 done vm; s_endpgm
    private static readonly uint[] ExportS4 = [0x7E000204, 0x7E020204, 0x7E040204, 0x7E060204, 0xF800180F, 0x03020100, 0xBF810000];

    private static void AssertPixels(uint[] words, uint expected, bool onePixel)
    {
        var texels = Render(words, onePixel);
        if (texels.Length == 0) return;
        const int First = (int)(TargetSize + 1) * 4;
        Assert.Equal([expected], (onePixel ? texels[First..(First + 4)] : texels).Distinct());
    }

    // A single-lane stage has no lane but the first; every other one is a slot: one for each lane constants name, or, once a
    // V_WRITELANE takes its lane from a register, one for every lane.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AVertexProgramKeepsTheLanesItDoesNotRun(bool runTimeLane)
    {
        // exp pos0 v0, v1, v2, v3 done; exp param0 v0, v1, v2, v3
        uint[] words =
        [
            .. runTimeLane ? Spills : Spills[..^5], .. Pixel(6, 7, 10, runTimeLane ? 11u : 6u)[Spills.Length..^3],
            0xF80008CF, 0x03020100, 0xF800020F, 0x03020100, 0xBF810000,
        ];
        var source = Gen5ComputeFixtures.CompileStageRequestOrThrow(words, ShaderStage.Vertex, requiredVertexOutputCount: 1).Source;
        Assert.Contains(runTimeLane ? "uint sharpemu_lane_slots_v9[64];" : "uint sharpemu_lane_slot1 = 0u;", source, StringComparison.Ordinal);
        Assert.Contains(runTimeLane ? "? sharpemu_lane_slots_v9[" : "(sharpemu_lanes_held_v9 & 1048576ul) != 0ul) ? sharpemu_lane_slot0 : (",
            source, StringComparison.Ordinal);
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
