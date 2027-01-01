// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A pixel waterfall loop (S_FF1 of the lanes left, V_READLANE, compare, S_ANDN2) in a multisampled pass whose program
/// also has atomics or out-of-line calls: the marks of the bindless heap's elements, or the walk of the device-address
/// table. Metal shades such a pass once per sample, and the lanes of a quad whose sample failed the depth test stay in
/// simd_ballot(true) without ever executing: a loop that waits for one of them never ends and hangs the GPU (Ghost of
/// Tsushima's checkerboard G-buffer). The programs here give up after 200 rounds and draw red then.
/// </summary>
public sealed class MultisampledWaterfallSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 256;
    private const uint Records = 40;

    /// <summary>
    /// Each round samples, with the S# in s[4:7], the texture whose T# is the record of the V# in s[0:3] that the first lane
    /// left names in its flat PARAM0.x, for the lanes that name the same one; with <paramref name="walk"/> it reads the zero
    /// at the guest pointer in s[0:1] instead. MRT0 is green when every lane was served, red
    /// when 200 rounds were not enough.
    /// </summary>
    internal static uint[] Waterfall(bool walk) =>
    [
        0xBEFC0308,                // s_mov_b32 m0, s8
        0xBEA8047E,                // s_mov_b64 s[40:41], exec
        0xBEFE0A7E,                // s_wqm_b64 exec, exec
        0x7E0C0280,                // v_mov_b32_e32 v6, 0
        0x7E0E0280,                // v_mov_b32_e32 v7, 0
        0xC84A0002,                // v_interp_mov_f32_e32 v18, p0, attr0.x
        0xC8300100,                // v_interp_p1_f32_e32 v12, v0, attr0.y
        0xC8310101,                // v_interp_p2_f32_e32 v12, v1, attr0.y
        0xC8340200,                // v_interp_p1_f32_e32 v13, v0, attr0.z
        0xC8350201,                // v_interp_p2_f32_e32 v13, v1, attr0.z
        0xBE8A047E,                // s_mov_b64 s[10:11], exec
        0xBE940380,                // s_mov_b32 s20, 0
        0xBE89140A,                // s_ff1_i32_b64 s9, s[10:11]
        0xD760006A, 0x02001312,    // v_readlane_b32 vcc_lo, v18, s9
        0xD4C2002A, 0x0202246A,    // v_cmp_eq_u32_e64 s[42:43], vcc_lo, v18
        0xBEAC242A,                // s_and_saveexec_b64 s[44:45], s[42:43]
        .. walk ? (uint[])
        [
            0x7E2A0280,                // v_mov_b32_e32 v21, 0
            0xDC308000, 0x0E000015,    // global_load_dword v14, v21, s[0:1]
            0x7E0C02F2,                // v_mov_b32_e32 v6, 1.0
            0xBF8C3F70,                // s_waitcnt vmcnt(0)
            0x380E0F0E,                // v_or_b32_e32 v7, v14, v7
        ] :
        [
            0x8F6B856A,                // s_lshl_b32 vcc_hi, vcc_lo, 5
            0xF42C0600, 0xD6000000,    // s_buffer_load_dwordx8 s[24:31], s[0:3], vcc_hi
            0x7E0C02F2,                // v_mov_b32_e32 v6, 1.0
            0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
            0xF0800F08, 0x00260E0C,    // image_sample v[14:17], v[12:13], s[24:31], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D
            0xBF8C3F70,                // s_waitcnt vmcnt(0)
        ],
        0x8A8A2A0A,                // s_andn2_b64 s[10:11], s[10:11], s[42:43]
        0xBEFE042C,                // s_mov_b64 exec, s[44:45]
        0xBF840006,                // s_cbranch_scc0 done
        0x81148114,                // s_add_i32 s20, s20, 1
        0xBF0AFF14, 0x000000C8,    // s_cmp_lt_u32 s20, 0xc8
        walk ? 0xBF85FFEDu : 0xBF85FFEBu,    // s_cbranch_scc1 loop
        0x7E0C0280,                // v_mov_b32_e32 v6, 0
        0x7E0E02F2,                // v_mov_b32_e32 v7, 1.0
        0xBEFE0428,                // s_mov_b64 exec, s[40:41]
        0x7E040280,                // v_mov_b32_e32 v2, 0
        0x7E0602F2,                // v_mov_b32_e32 v3, 1.0
        0xF800180F, 0x03020607,    // exp mrt0, v7, v6, v2, v3 done vm
        0xBF810000,                // s_endpgm
    ];

    // Overlapping triangles in random depth order, large and small, so that quads fail the test for some samples only.
    private static List<SceneVertex> Triangles(Random random, int count)
    {
        var vertices = new List<SceneVertex>(count * 3);
        float Next(float scale) => ((float)random.NextDouble() - 0.5f) * scale;
        for (var triangle = 0; triangle < count; triangle++)
        {
            float x = Next(2f), y = Next(2f), z = (float)random.NextDouble(), size = triangle % 7 == 0 ? 0.6f : 0.06f;
            var record = BitConverter.UInt32BitsToSingle((uint)random.Next(1, (int)Records));
            for (var corner = 0; corner < 3; corner++)
            {
                vertices.Add(SceneVertex.At(x + Next(size), y + Next(size), z, record, (float)random.NextDouble(), (float)random.NextDouble()));
            }
        }

        return vertices;
    }

    [Theory]
    [InlineData(false, 0u, true)]
    [InlineData(false, 1u, true)]
    [InlineData(false, 1u, false)]
    [InlineData(false, 2u, true)]
    [InlineData(false, 2u, false)]
    [InlineData(true, 0u, true)]
    [InlineData(true, 1u, true)]
    [InlineData(true, 1u, false)]
    [InlineData(true, 2u, true)]
    [InlineData(true, 2u, false)]
    public void AWaterfallLoopServesEveryLaneThatRuns(bool walk, uint depthSamplesLog2, bool depthBeforeShader)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        using var rig = CreateRig()!;
        var color = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x400000, 0x10000);
        var texel = rig.LinearImage(4, 4, 4, new byte[4 * 4 * 4]);
        var records = new uint[Records * 8];
        for (var index = 0; index < Records; index++)
        {
            Descriptors.Texture(texel, 56, 4, 4).CopyTo(records, index * 8);
        }

        var zeroes = rig.Memory.Upload<uint>(new uint[64], 256);
        var program = Waterfall(walk);
        uint[] userData = walk
            ? [(uint)zeroes, (uint)(zeroes >> 32), 0, 0, .. Descriptors.Sampler()]
            : [.. Descriptors.Buffer(rig.Memory.Upload<uint>(records, 256), 32, Records), .. Descriptors.Sampler()];
        SceneState Pass(CompareFunc compare)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, color, Size, Size)
                .DepthTarget(depth, Size, Size, zFormat: 3).DepthControl(true, true, compare);
            state.Context[Cx.DbZInfo] |= depthSamplesLog2 << 2;
            state.Context[Cx.PaScAaConfig] = depthSamplesLog2 | (depthSamplesLog2 << 4);
            state.Context[Cx.DbShaderControl] = depthBeforeShader ? 0x10u | (1u << 12) : 0u;
            return state;
        }

        var random = new Random(7);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, Pass(CompareFunc.Always), SceneDraws.Quad(1f, BitConverter.UInt32BitsToSingle(1u), 0, 0), program, userData);
        for (var draw = 0; draw < 4; draw++)
        {
            rig.DrawMesh(pm4, Pass(CompareFunc.LessEqual), Triangles(random, 5000), program, userData);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var pixels = rig.ReadImage<uint>(color, Size, Size);
        const uint Green = 0xFF00FF00;
        Assert.True(pixels.All(static pixel => pixel == Green),
            $"{pixels.Count(static pixel => pixel != Green)} of {pixels.Length} pixels were left in the loop");
    }
}
