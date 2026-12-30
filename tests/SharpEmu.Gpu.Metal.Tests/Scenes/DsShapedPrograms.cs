// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Programs with the binding counts of Demon's Souls' translated ones (written for the benches, no game code): what
/// DsDrawCostBenchTests records and SharpEmu.Tools.PerfAudit's whole synthetic frames draw with.
/// </summary>
internal static class DsShapedPrograms
{
    // s[8:9] the vertex table (four vertex-buffer V#s, then the table's constant V#), s[12:15] the object constants.
    // Assembled with llvm-mc -triple=amdgcn -mcpu=gfx1030 -show-encoding.
    internal static readonly uint[] TableVertex =
    [
        0xF4100404, 0xFA000000,    // s_load_dwordx16 s[16:31], s[8:9], 0x0
        0xF4080804, 0xFA000040,    // s_load_dwordx4 s[32:35], s[8:9], 0x40
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xE0382000, 0x80040005,    // buffer_load_dwordx4 v[0:3], v5, s[16:19], 0 idxen
        0xE0382000, 0x80050A05,    // buffer_load_dwordx4 v[10:13], v5, s[20:23], 0 idxen
        0xE0382000, 0x80060E05,    // buffer_load_dwordx4 v[14:17], v5, s[24:27], 0 idxen
        0xE0382000, 0x80071205,    // buffer_load_dwordx4 v[18:21], v5, s[28:31], 0 idxen
        0xF4280910, 0xFA000000,    // s_buffer_load_dwordx4 s[36:39], s[32:35], 0x0
        0xF4280A06, 0xFA000010,    // s_buffer_load_dwordx4 s[40:43], s[12:15], 0x10
        0xBF8C0070,                // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x06141D0A,                // v_add_f32_e32 v10, v10, v14
        0x06161F0B,                // v_add_f32_e32 v11, v11, v15
        0x0618250C,                // v_add_f32_e32 v12, v12, v18
        0x061A270D,                // v_add_f32_e32 v13, v13, v19
        0x06000024,                // v_add_f32_e32 v0, s36, v0
        0x06020225,                // v_add_f32_e32 v1, s37, v1
        0x06040428,                // v_add_f32_e32 v2, s40, v2
        0xF80008CF, 0x03020100,    // exp pos0, v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0, v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    // s[0:1] the material table (T#s 0-13 at 0x0, the last two 2D arrays; S#s 0-4 at 0x1C0), s[4:7] the constants
    // V#; eight user SGPRs, so the primitive mask is s8. Fourteen samples (or the first few) summed and scaled by constant 0.
    internal static uint[] TablePixel(int targets, int textures = 14)
    {
        uint[] head =
        [
            0xBEFC0308,                // s_mov_b32 m0, s8
            0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
            0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
            0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
            0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
            0xF4100B00, 0xFA0001C0,    // s_load_dwordx16 s[44:59], s[0:1], 0x1c0
            0xF4081000, 0xFA000200,    // s_load_dwordx4 s[64:67], s[0:1], 0x200
            0xF4281102, 0xFA000000,    // s_buffer_load_dwordx4 s[68:71], s[4:7], 0x0
            0x7E280280,                // v_mov_b32_e32 v20, 0
            0x7E2A0280,                // v_mov_b32_e32 v21, 0
            0x7E2C0280,                // v_mov_b32_e32 v22, 0
            0x7E2E0280,                // v_mov_b32_e32 v23, 0
            0x7E300302,                // v_mov_b32_e32 v24, v2
            0x7E320303,                // v_mov_b32_e32 v25, v3
            0x7E340280,                // v_mov_b32_e32 v26, 0
        ];
        var code = new List<uint>(head);
        for (var group = 0; group * 4 < textures; group++)
        {
            var count = Math.Min(4, textures - group * 4);
            for (var slot = 0; slot < count; slot++)
            {
                // s_load_dwordx8 s[12 + 8 * slot : ...], s[0:1], texture * 32
                var texture = group * 4 + slot;
                code.Add(0xF40C0000u | ((uint)(12 + 8 * slot) << 6));
                code.Add(0xFA000000u | (uint)(texture * 32));
            }

            code.Add(0xBF8CC07F);    // s_waitcnt lgkmcnt(0)
            for (var slot = 0; slot < count; slot++)
            {
                // image_sample v[4 + 4 * slot : ...], coordinates, T# s[12 + 8 * slot], S# texture % 5 (s[44 + 4 * n], the fifth s[64:67])
                var texture = group * 4 + slot;
                var sampler = texture % 5;
                var samplerBase = sampler < 4 ? 44 + 4 * sampler : 64;
                var array = texture >= 12;
                code.Add(array ? 0xF0800F28u : 0xF0800F08u);
                code.Add((uint)(array ? 24 : 2) | ((uint)(4 + 4 * slot) << 8) | ((uint)(12 + 8 * slot) / 4 << 16) |
                    ((uint)samplerBase / 4 << 21));
            }

            code.Add(0xBF8C3F70);    // s_waitcnt vmcnt(0)
            for (var slot = 0; slot < count; slot++)
            {
                for (var channel = 0u; channel < 4; channel++)
                {
                    // v_add_f32_e32 v(20 + c), v(4 + 4 * slot + c), v(20 + c)
                    code.Add(0x06000000u | ((20 + channel) << 17) | ((20 + channel) << 9) | (256 + 4 + 4 * (uint)slot + channel));
                }
            }
        }

        for (var channel = 0u; channel < 4; channel++)
        {
            code.Add(0x10000000u | ((20 + channel) << 17) | ((20 + channel) << 9) | 68);    // v_mul_f32_e32 v(20 + c), s68, v(20 + c)
        }

        uint[] sources = [0x17161514, 0x07060504, 0x0B0A0908, 0x0F0E0D0C, 0x07060504, 0x17161514];
        for (var target = 0; target < targets; target++)
        {
            // exp mrt<n> (the last done vm)
            code.Add(0xF800000Fu | ((uint)target << 4) | (target == targets - 1 ? 0x1800u : 0u));
            code.Add(sources[target]);
        }

        code.Add(0xBF810000);    // s_endpgm
        return [.. code];
    }

    // s[0:1] the dispatch's table: sampled T#s 0-4 at 0x0, storage T#s at 0xA0 and 0xC0, S#s at 0xE0, V#s at 0x100
    // (three read, the fourth written); group ids s2/s3, 8x8 threads.
    internal static readonly uint[] TableCompute =
    [
        0xF4100100, 0xFA000000,    // s_load_dwordx16 s[4:19], s[0:1], 0x0
        0xF4100500, 0xFA000040,    // s_load_dwordx16 s[20:35], s[0:1], 0x40
        0xF40C0900, 0xFA000080,    // s_load_dwordx8 s[36:43], s[0:1], 0x80
        0xF4100B00, 0xFA0000A0,    // s_load_dwordx16 s[44:59], s[0:1], 0xa0
        0xF40C0F00, 0xFA0000E0,    // s_load_dwordx8 s[60:67], s[0:1], 0xe0
        0xF4101100, 0xFA000100,    // s_load_dwordx16 s[68:83], s[0:1], 0x100
        0x8F548302,                // s_lshl_b32 s84, s2, 3
        0x8F558303,                // s_lshl_b32 s85, s3, 3
        0x4A040054,                // v_add_nc_u32_e32 v2, s84, v0
        0x4A060255,                // v_add_nc_u32_e32 v3, s85, v1
        0x7E080D02,                // v_cvt_f32_u32_e32 v4, v2
        0x7E0A0D03,                // v_cvt_f32_u32_e32 v5, v3
        0x060808F0,                // v_add_f32_e32 v4, 0.5, v4
        0x060A0AF0,                // v_add_f32_e32 v5, 0.5, v5
        0x100808FF, 0x3D800000,    // v_mul_f32_e32 v4, 0x3d800000, v4
        0x100A0AFF, 0x3D800000,    // v_mul_f32_e32 v5, 0x3d800000, v5
        0xD746001A, 0x04090903,    // v_lshl_add_u32 v26, v3, 4, v2
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xF09C0F08, 0x01E10604,    // image_sample_lz v[6:9], v[4:5], s[4:11], s[60:63] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x02030A04,    // image_sample_lz v[10:13], v[4:5], s[12:19], s[64:67] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x01E50E04,    // image_sample_lz v[14:17], v[4:5], s[20:27], s[60:63] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x02071204,    // image_sample_lz v[18:21], v[4:5], s[28:35], s[64:67] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x01E91604,    // image_sample_lz v[22:25], v[4:5], s[36:43], s[60:63] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xE0302000, 0x80111B1A,    // buffer_load_dword v27, v26, s[68:71], 0 idxen
        0xE0302000, 0x80121C1A,    // buffer_load_dword v28, v26, s[72:75], 0 idxen
        0xE0302000, 0x80131D1A,    // buffer_load_dword v29, v26, s[76:79], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x060C1506,                // v_add_f32_e32 v6, v6, v10
        0x060E1707,                // v_add_f32_e32 v7, v7, v11
        0x06101908,                // v_add_f32_e32 v8, v8, v12
        0x06121B09,                // v_add_f32_e32 v9, v9, v13
        0x060C1D06,                // v_add_f32_e32 v6, v6, v14
        0x060E1F07,                // v_add_f32_e32 v7, v7, v15
        0x06102108,                // v_add_f32_e32 v8, v8, v16
        0x06122309,                // v_add_f32_e32 v9, v9, v17
        0x060C2506,                // v_add_f32_e32 v6, v6, v18
        0x060E2707,                // v_add_f32_e32 v7, v7, v19
        0x06102908,                // v_add_f32_e32 v8, v8, v20
        0x06122B09,                // v_add_f32_e32 v9, v9, v21
        0x100C0CF0,                // v_mul_f32_e32 v6, 0.5, v6
        0x100E0EF0,                // v_mul_f32_e32 v7, 0.5, v7
        0x06102D08,                // v_add_f32_e32 v8, v8, v22
        0x06122F09,                // v_add_f32_e32 v9, v9, v23
        0x4A36391B,                // v_add_nc_u32_e32 v27, v27, v28
        0x4A363B1B,                // v_add_nc_u32_e32 v27, v27, v29
        0xF0201F08, 0x000B0602,    // image_store v[6:9], v[2:3], s[44:51] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xF0201F08, 0x000D1602,    // image_store v[22:25], v[2:3], s[52:59] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xE0702000, 0x80141B1A,    // buffer_store_dword v27, v26, s[80:83], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    internal static uint[] WithNops(uint[] program, int count) => [.. Enumerable.Repeat(0xBF800000u, count), .. program];
}
