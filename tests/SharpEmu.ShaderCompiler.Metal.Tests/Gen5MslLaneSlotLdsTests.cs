// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A graphics-stage program whose only LDS accesses are DS_WRITE_ADDTID_B32 and
/// DS_READ_ADDTID_B32 under a constant M0 (the guest compiler's VGPR spills) keeps one
/// dword per spill slot instead of the 8 KB per-invocation array. The device test spills
/// two lane values, clobbers the registers, reads them back and exports them.
/// </summary>
public sealed class Gen5MslLaneSlotLdsTests(ITestOutputHelper output)
{
    private const uint TargetSize = 8;
    private const uint Marker = 0x55;

    private const uint MovkM0Zero = 0xB07C0000;   // s_movk_i32 m0, 0
    private const uint MovM0FromS0 = 0xBEFC0300;  // s_mov_b32 m0, s0

    private static uint DsWord0(uint opcode, uint offset0 = 0, uint offset1 = 0) =>
        0xD8000000u | opcode << 18 | offset1 << 8 | offset0;

    private static uint DsWord1(uint address, uint data0, uint data1, uint destination) =>
        destination << 24 | data1 << 16 | data0 << 8 | address;

    // Exported: r = the spilled 3 * lane + 7, g = the spilled marker, b = a = lane.
    private static uint[] SpillWords(uint m0Write) =>
    [
        m0Write,
        0xD7650000, 0x000100C1,                     // v_mbcnt_lo_u32_b32 v0, -1, 0      lane
        0xD5430001, 0x021D0700,                     // v_mad_u32_u24 v1, v0, 3, 7
        DsWord0(0xB0, 0, 1), DsWord1(0, 1, 0, 0),   // ds_write_addtid_b32 v1 offset:256
        0x7E0402FF, Marker,                         // v_mov_b32 v2, Marker
        DsWord0(0xB0), DsWord1(0, 2, 0, 0),         // ds_write_addtid_b32 v2
        0x7E020280,                                 // v_mov_b32 v1, 0
        0x7E040280,                                 // v_mov_b32 v2, 0
        DsWord0(0xB1, 0, 1), DsWord1(0, 0, 0, 3),   // ds_read_addtid_b32 v3 offset:256
        DsWord0(0xB1), DsWord1(0, 0, 0, 4),         // ds_read_addtid_b32 v4
        0xBF8CC07F,                                 // s_waitcnt lgkmcnt(0)
        0xF800180F, 0x00000403,                     // exp mrt0 v3, v4, v0, v0 done vm
        0xBF810000,                                 // s_endpgm
    ];

    [Fact]
    public void SpillsUnderAConstantM0GetOneSlotEach()
    {
        var source = Compile(SpillWords(MovkM0Zero), structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2];", source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_lds[0u]", source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_lds[1u]", source, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_lane << 2u", source, StringComparison.Ordinal);
    }

    [Fact]
    public void AnM0SetInAnEarlierBlockStillGivesSlots()
    {
        // s_branch to the next instruction: the spills sit in a block of their own, after the one that set M0.
        var words = SpillWords(MovkM0Zero).ToList();
        words.Insert(1, 0xBF820000);
        var source = Compile([.. words], structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2];", source, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_lane << 2u", source, StringComparison.Ordinal);
    }

    [Fact]
    public void PathsThatDisagreeOnM0KeepTheFullArray()
    {
        // s_cbranch_scc1 over a second M0 write: the spill block is reached with M0 = 0 or M0 = 64.
        var words = SpillWords(MovkM0Zero).ToList();
        words.InsertRange(1, [0xBF850001, 0xB07C0040]);
        var source = Compile([.. words], structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2048];", source, StringComparison.Ordinal);
    }

    [Fact]
    public void AnM0TheBlockDidNotSetKeepsTheFullArray()
    {
        var source = Compile(SpillWords(MovM0FromS0), structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2048];", source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_lane << 2u", source, StringComparison.Ordinal);
    }

    [Fact]
    public void AnyOtherLdsAccessKeepsTheFullArray()
    {
        var words = SpillWords(MovkM0Zero).ToList();
        // ds_write_b32 v0, v1 before the end: an address the lane does not own.
        words.InsertRange(words.Count - 3, [DsWord0(0x0D), DsWord1(0, 1, 0, 0)]);
        var source = Compile(words.ToArray(), structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2048];", source, StringComparison.Ordinal);
    }

    // s_cbranch_execz to the s_endpgm right after the M0 write: the spills sit on the branch's fall-through.
    private static uint[] SpillWordsAfterAConditionalBranch()
    {
        var words = SpillWords(MovkM0Zero).ToList();
        words.Insert(1, 0xBF880000u | (uint)(words.Count - 2));
        return [.. words];
    }

    [Fact]
    public void AConditionalBranchKeepsTheBaseOnItsFallThrough()
    {
        // Upstream 7457b7dc3b / 9ac1a63078: s_movk_i32 m0, 0; v_mov_b32 v10, 1.0; ds_write_addtid_b32 v10
        // offset:256; s_cbranch_execz +2; ds_read_addtid_b32 v4 offset:256; s_endpgm.
        uint[] words =
        [
            MovkM0Zero,
            0x7E1402FF, 0x3F800000,
            0xDAC00100, 0x00000A00,
            0xBF880002,
            0xDAC40100, 0x04000000,
            0xBF810000,
        ];
        var source = Compile(words, structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[1];", source, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_lane << 2u", source, StringComparison.Ordinal);

        source = Compile(SpillWordsAfterAConditionalBranch(), structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2];", source, StringComparison.Ordinal);
    }

    [Fact]
    public void SlotsCloserThanALaneSpanKeepTheFullArray()
    {
        // Upstream 9ac1a63078: ADDTID writes at offsets 0 and 4 under M0 = 0 put lane L of the second base on
        // lane L + 1's dword of the first, which one dword per slot cannot express.
        uint[] words =
        [
            MovkM0Zero,
            0x7E1402FF, 0x3F800000,
            0xDAC00000, 0x00000A00,
            0xDAC00004, 0x00000A00,
            0xDAC40000, 0x04000000,
            0xBF810000,
        ];
        var source = Compile(words, structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[2048];", source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_lane << 2u", source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0x40u, true)]   // 64 dwords apart: one row each, slots
    [InlineData(0x3Fu, false)]  // 63 dwords apart: lanes overlap
    [InlineData(0x7C1u, false)] // 1985 dwords apart: 63 apart across the array's wrap
    [InlineData(0x7C0u, true)]  // 1984 dwords apart: 64 apart across the wrap
    public void SlotsAreAtLeastALaneRowApartAcrossTheWrap(uint secondDword, bool slots)
    {
        // ds_write_addtid_b32 v10 at dword 0 and at secondDword (M0 = secondDword * 4, offset 0).
        uint[] words =
        [
            MovkM0Zero,
            0x7E1402FF, 0x3F800000,
            0xDAC00000, 0x00000A00,
            0xB07C0000 | (secondDword * 4),
            0xDAC00000, 0x00000A00,
            0xBF810000,
        ];
        var source = Compile(words, structured: true).Source;
        Assert.Contains(
            slots ? "    thread uint sharpemu_lds[2];" : "    thread uint sharpemu_lds[2048];",
            source,
            StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0x20u, true, true)]   // 32 dwords apart: a wave32 pixel program's row
    [InlineData(0x1Fu, true, false)]  // lane 31 of the first is lane 0 of the second
    [InlineData(0x7E1u, true, false)] // 31 apart across the array's wrap
    [InlineData(0x7E0u, true, true)]  // 32 apart across the wrap
    [InlineData(0x20u, false, false)] // the same program as wave64: its lane 32 is lane 0 of the second
    public void AWave32PixelProgramsRowIs32Lanes(uint secondDword, bool wave32, bool slots)
    {
        uint[] words =
        [
            MovkM0Zero,
            0x7E1402FF, 0x3F800000,
            0xDAC00000, 0x00000A00,
            0xB07C0000 | (secondDword * 4),
            0xDAC00000, 0x00000A00,
            0xBF810000,
        ];
        var source = Compile(words, structured: true, wave32).Source;
        Assert.Contains(
            slots ? "    thread uint sharpemu_lds[2];" : "    thread uint sharpemu_lds[2048];",
            source,
            StringComparison.Ordinal);
    }

    // What a wave32 program may not do and keep its slots: reach past its lanes' own rows.
    [Theory]
    [InlineData("none", true)]
    [InlineData("m0-row", true)]      // M0 = 128 bytes, a row further: a slot of its own
    [InlineData("m0-half-row", false)] // M0 = 64 bytes: lane 0 there is lane 16 of the first row
    [InlineData("m0-register", false)]
    [InlineData("m0-offset", false)]  // M0 = 64 and offset 64: the sum is a row, but not the other M0 = 64 access
    [InlineData("ds-write", false)]
    [InlineData("ds-read", false)]
    [InlineData("ds-atomic", false)]
    public void AWave32PixelProgramThatReachesOtherLanesKeepsTheFullArray(string access, bool slots)
    {
        uint[] extra = access switch
        {
            "m0-row" => [0xB07C0080, DsWord0(0xB0), DsWord1(0, 1, 0, 0)],
            "m0-half-row" => [0xB07C0040, DsWord0(0xB0), DsWord1(0, 1, 0, 0)],
            "m0-register" => [MovM0FromS0, DsWord0(0xB0), DsWord1(0, 1, 0, 0)],
            "m0-offset" => [0xB07C0040, DsWord0(0xB0, 0x40), DsWord1(0, 1, 0, 0), DsWord0(0xB1), DsWord1(0, 0, 0, 5)],
            "ds-write" => [DsWord0(0x0D), DsWord1(0, 1, 0, 0)],
            "ds-read" => [DsWord0(0x36), DsWord1(0, 0, 0, 5)],
            "ds-atomic" => [DsWord0(0x00), DsWord1(0, 1, 0, 0)],
            _ => [],
        };
        uint[] words =
        [
            MovkM0Zero,
            0x7E0002FF, 0x00000040,                   // v_mov_b32 v0, 64
            0x7E0202FF, 0x3F800000,                   // v_mov_b32 v1, 1.0
            DsWord0(0xB0), DsWord1(0, 1, 0, 0),       // ds_write_addtid_b32 v1
            .. extra,
            0xBF810000,
        ];
        var source = Compile(words, structured: true, wave32: true).Source;
        Assert.Equal(slots, !source.Contains("    thread uint sharpemu_lds[2048];", StringComparison.Ordinal));
        Assert.Contains(slots ? "sharpemu_lds[0u]" : "sharpemu_lane << 2u", source, StringComparison.Ordinal);
    }

    // Four rows 128 bytes apart, as a wave32 program spills: every lane, helpers with them, stores 3 * lane + 7,
    // 0x100 + lane, 0x200 + lane and 0x300 + lane, clears the registers and reads them back. Exported: r = lane, g = row 0 of
    // quad lane 1, b = row 3 of quad lane 2, a = the sum of rows 0, 1 and 2.
    private static readonly uint[] QuadSpillWords =
    [
        0xBEFE097E,                                 // s_wqm_b32 exec_lo, exec_lo
        MovkM0Zero,
        0xD7650000, 0x000100C1,                     // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD5430001, 0x021D0700,                     // v_mad_u32_u24 v1, v0, 3, 7
        0x4A0400FF, 0x00000100,                     // v_add_nc_u32 v2, 0x100, v0
        0x4A0600FF, 0x00000200,                     // v_add_nc_u32 v3, 0x200, v0
        0x4A0800FF, 0x00000300,                     // v_add_nc_u32 v4, 0x300, v0
        DsWord0(0xB0), DsWord1(0, 1, 0, 0),         // ds_write_addtid_b32 v1
        DsWord0(0xB0, 0x80), DsWord1(0, 2, 0, 0),   // ds_write_addtid_b32 v2 offset:128
        DsWord0(0xB0, 0, 1), DsWord1(0, 3, 0, 0),   // ds_write_addtid_b32 v3 offset:256
        DsWord0(0xB0, 0x80, 1), DsWord1(0, 4, 0, 0), // ds_write_addtid_b32 v4 offset:384
        0x7E020280, 0x7E040280, 0x7E060280, 0x7E080280, // v_mov_b32 v1..v4, 0
        DsWord0(0xB1), DsWord1(0, 0, 0, 1),         // ds_read_addtid_b32 v1
        DsWord0(0xB1, 0x80), DsWord1(0, 0, 0, 2),   // ds_read_addtid_b32 v2 offset:128
        DsWord0(0xB1, 0, 1), DsWord1(0, 0, 0, 3),   // ds_read_addtid_b32 v3 offset:256
        DsWord0(0xB1, 0x80, 1), DsWord1(0, 0, 0, 4), // ds_read_addtid_b32 v4 offset:384
        0xBF8CC07F,                                 // s_waitcnt lgkmcnt(0)
        0x7E0A02FA, 0xFF005501,                     // v_mov_b32_dpp v5, v1 quad_perm:[1,1,1,1]
        0x7E0C02FA, 0xFF00AA04,                     // v_mov_b32_dpp v6, v4 quad_perm:[2,2,2,2]
        0xD76D0007, 0x040E0501,                     // v_add3_u32 v7, v1, v2, v3
        0xF800180F, 0x07060500,                     // exp mrt0 v0, v5, v6, v7 done vm
        0xBF810000,                                 // s_endpgm
    ];

    // The array (wave64: rows of 32 are too close) and the slots (wave32) have to give every covered pixel the same: on a
    // draw of one pixel, whose quad is three helpers, and on one with a slanted edge, whose quads are of every kind.
    [Theory]
    [InlineData(false, true, true)]
    [InlineData(true, true, true)]
    [InlineData(false, false, true)]
    [InlineData(true, false, true)]
    [InlineData(false, true, false)]
    [InlineData(true, true, false)]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    public void HelperLanesKeepTheirSpills(bool wave32, bool onePixel, bool quads)
    {
        if (SkipWithoutMetalDevice("the helper lanes' spill draw")) return;

        const uint size = 64;
        const float pixel = 2f / size;
        var shader = Compile(QuadSpillWords, structured: true, wave32, quads);
        Assert.Contains(wave32 ? "    thread uint sharpemu_lds[4];" : "    thread uint sharpemu_lds[2048];", shader.Source, StringComparison.Ordinal);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source + VertexSource, out var library, out var error), $"{error}\n{shader.Source}");
        float[] triangle = onePixel
            ? [-1f, 1f, -1f + (1.2f * pixel), 1f, -1f, 1f - (1.2f * pixel)]
            : [-1f, 1f, 0.93f, 0.71f, -0.37f, -0.97f];
        var positions = new byte[triangle.Length * sizeof(float)];
        Buffer.BlockCopy(triangle, 0, positions, 0, positions.Length);
        Assert.True(
            MetalNative.TryRenderTriangles(
                library, "sharpemu_lds_test_vs", shader.EntryPoint,
                [(positions, 0)], [(new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 256)], (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)],
                3, size, size, MetalNative.Rgba32UintPixelFormat, out var texels, out error),
            error);

        var lanes = new HashSet<uint>();
        var partialQuads = 0;
        bool Covered(uint x, uint y) => BitConverter.ToUInt32(texels, (int)(((y * size) + x) * 16) + 12) != 0;
        for (var y = 0u; y < size; y++)
        {
            for (var x = 0u; x < size; x++)
            {
                if (!Covered(x, y))
                {
                    continue;
                }

                var at = (int)(((y * size) + x) * 16);
                var lane = BitConverter.ToUInt32(texels, at);
                var quad = lane & ~3u;
                Assert.True(lane < 32, $"({x},{y}) lane {lane}");
                Assert.Equal((3 * (quad + 1)) + 7, BitConverter.ToUInt32(texels, at + 4));
                Assert.Equal(0x300 + quad + 2, BitConverter.ToUInt32(texels, at + 8));
                Assert.Equal((3 * lane) + 7 + 0x100 + lane + 0x200 + lane, BitConverter.ToUInt32(texels, at + 12));
                lanes.Add(lane);
                partialQuads += Covered(x ^ 1, y) && Covered(x, y ^ 1) && Covered(x ^ 1, y ^ 1) ? 0 : 1;
            }
        }

        output.WriteLine($"wave32={wave32} lanes={lanes.Count} pixels of partial quads={partialQuads}");
        Assert.Equal(onePixel ? 1 : quads ? 4 : 32, lanes.Count);
        Assert.True(onePixel ? partialQuads == 1 : partialQuads > 8, $"{partialQuads} pixels in partial quads");
    }

    [Fact]
    public void AddressesInOneDwordShareASlot()
    {
        // M0 = 0 offset 4 and M0 = 2 offset 2 name the same dword of the per-invocation array
        // (address bits 1:0 are dropped), so they are one slot, as there.
        uint[] words =
        [
            MovkM0Zero,
            0x7E1402FF, 0x3F800000,
            0xDAC00004, 0x00000A00,
            0xB07C0002,
            0xDAC40002, 0x04000000,
            0xBF810000,
        ];
        var source = Compile(words, structured: true).Source;
        Assert.Contains("    thread uint sharpemu_lds[1];", source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void SpilledLaneValuesComeBack(bool structured, bool conditionalBranch)
    {
        if (SkipWithoutMetalDevice("the lane-slot LDS execution test")) return;

        var shader = Compile(conditionalBranch ? SpillWordsAfterAConditionalBranch() : SpillWords(MovkM0Zero), structured);
        Assert.Contains("    thread uint sharpemu_lds[2];", shader.Source, StringComparison.Ordinal);
        Assert.True(
            MetalNative.TryCompileLibrary(shader.Source + VertexSource, out var library, out var error),
            $"Metal rejected the lane-slot LDS MSL: {error}\n{shader.Source}");

        float[] triangle = [-1f, -1f, 3f, -1f, -1f, 3f];
        var positions = new byte[triangle.Length * sizeof(float)];
        Buffer.BlockCopy(triangle, 0, positions, 0, positions.Length);
        var resources = new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 256)];
        Assert.True(
            MetalNative.TryRenderTriangles(
                library,
                "sharpemu_lds_test_vs",
                shader.EntryPoint,
                [(positions, 0)],
                [(resources, (uint)Gen5MslArgumentLayout.ResourcesBufferIndex)],
                3,
                TargetSize,
                TargetSize,
                MetalNative.Rgba32UintPixelFormat,
                out var texels,
                out error),
            error);

        for (var texel = 0; texel < TargetSize * TargetSize; texel++)
        {
            var offset = texel * 16;
            var spilled = BitConverter.ToUInt32(texels, offset);
            var marker = BitConverter.ToUInt32(texels, offset + 4);
            var lane = BitConverter.ToUInt32(texels, offset + 8);
            Assert.True(lane < 32, $"texel {texel}: lane {lane}");
            Assert.Equal((3 * lane) + 7, spilled);
            Assert.Equal(Marker, marker);
        }
    }

    private const string VertexSource = """

        struct SharpEmuLdsTestVertex
        {
            float4 position [[position]];
        };

        vertex SharpEmuLdsTestVertex sharpemu_lds_test_vs(
            uint id [[vertex_id]],
            constant float2* positions [[buffer(0)]])
        {
            SharpEmuLdsTestVertex vertex_out;
            vertex_out.position = float4(positions[id], 0.0f, 1.0f);
            return vertex_out;
        }
        """;

    private static Gen5MslShader Compile(uint[] words, bool structured, bool wave32 = false, bool quads = true)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("lane-slot-lds", words, 0, 0));
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel,
            pixelOutputs: [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Uint)],
            enableGraphicsSubgroupOperations: true, pixelGuestWave32: wave32);
        Assert.True(
            Gen5MslTranslator.TryCompileProgram(
                request, out var shader, out var error, new Gen5MslCodegenOptions(StructuredControlFlow: structured) { QuadWaves = quads }),
            error);
        return shader;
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
