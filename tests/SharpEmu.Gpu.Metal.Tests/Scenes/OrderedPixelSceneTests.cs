// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A primitive-ordered pixel section (POPS, upstream b4fde4ead): the program selects the packer, waits until the older wave
/// that covers its pixels has left, reads, changes and writes memory, and says it is done. Overlapping triangles of one draw
/// then change each pixel one after the other, in the order of the primitives.
/// </summary>
public sealed class OrderedPixelSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Format32UInt = 20;
    private const int Triangles = 64;

    public enum Target
    {
        /// <summary>An image at the fragment's pixel, as the address analysis can prove.</summary>
        OwnPixel,

        /// <summary>The same pixel, by an address the analysis does not follow.</summary>
        ComputedPixel,

        /// <summary>A buffer, one dword a pixel.</summary>
        Buffer,
    }

    // v0, v1 = the pixel, v8 = the triangle's number; in the section target[pixel] = target[pixel] * 3 + v8. s11 is the wave the
    // section waits for: with 1 an older wave covers the pixel, and the poll ends only when the hardware says that it left.
    private static uint[] Program(Target target, bool collides, bool endsProgram) =>
    [
        0xBEFC0308,                // s_mov_b32 m0, s8
        0xC8220002,                // v_interp_mov_f32_e32 v8, p0, attr0.x
        0x7E100F08,                // v_cvt_u32_f32_e32 v8, v8
        0x7E000F00,                // v_cvt_u32_f32_e32 v0, v0
        0x7E020F01,                // v_cvt_u32_f32_e32 v1, v1
        0x340A0286,                // v_lshlrev_b32_e32 v5, 6, v1
        0x4A0A0105,                // v_add_nc_u32_e32 v5, v5, v0
        .. target == Target.ComputedPixel
            ? new uint[] { 0x4A000087, 0x4E000087 } // v_add_nc_u32_e32 v0, 7, v0; v_subrev_nc_u32_e32 v0, 7, v0
            : [],
        0xBE8A0381,                // s_mov_b32 s10, 1
        collides ? 0xBE8B0381u : 0xBE8B0380u, // s_mov_b32 s11, 1 (or 0)
        0xB98A1019,                // s_setreg_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), s10
        0x810C0AEF,                // s_add_i32 s12, src_pops_exiting_wave_id, s10
        0xBF090C0B,                // s_cmp_ge_u32 s11, s12
        0xBF840004,                // s_cbranch_scc0 4
        0xBF8E0000,                // s_sleep 0
        0x810C0AEF,                // s_add_i32 s12, src_pops_exiting_wave_id, s10
        0xBF090C0B,                // s_cmp_ge_u32 s11, s12
        0xBF85FFFC,                // s_cbranch_scc1 -4
        .. target == Target.Buffer
            ? new uint[] { 0xE0302000, 0x80000405 } // buffer_load_dword v4, v5, s[0:3], 0 idxen
            : [0xF0001108, 0x00000400], // image_load v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xD5690004, 0x02010704,    // v_mul_lo_u32 v4, v4, 3
        0x4A081104,                // v_add_nc_u32_e32 v4, v4, v8
        .. target == Target.Buffer
            ? new uint[] { 0xE0702000, 0x80000405 } // buffer_store_dword v4, v5, s[0:3], 0 idxen
            : [0xF0201108, 0x00000400], // image_store v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBBFD0000,                // s_waitcnt_vscnt null, 0x0
        endsProgram ? 0xBF800000u : 0xBF900007u, // s_sendmsg sendmsg(MSG_ORDERED_PS_DONE), or the last instruction says it
        0xF8001890, 0x00000000,    // exp null off, off, off, off done vm
        endsProgram ? 0xBF9E0000u : 0xBF810000u, // s_endpgm_ordered_ps_done or s_endpgm
    ];

    [Theory]
    [InlineData(Target.OwnPixel, false, false)]
    [InlineData(Target.OwnPixel, true, false)]
    [InlineData(Target.ComputedPixel, true, false)]
    [InlineData(Target.Buffer, false, false)]
    [InlineData(Target.Buffer, true, false)]
    [InlineData(Target.Buffer, false, true)]
    [InlineData(Target.Buffer, true, true)]
    [InlineData(Target.ComputedPixel, true, true)]
    public void OverlappingTrianglesChangeAPixelInTheirOrder(Target target, bool collides, bool endsProgram)
    {
        using var rig = CreateRig();
        if (rig is null) return;

        var start = Enumerable.Range(0, (int)(Size * Size)).Select(static pixel => (uint)pixel).ToArray();
        var data = rig.LinearImage(Size, Size, 4, MemoryMarshal.AsBytes<uint>(start));
        var state = new SceneState(Size, Size);
        state.Context[Cx.CbTargetMask] = 0;
        state.Context[Cx.CbShaderMask] = 0;
        state.Context[Cx.SpiShaderColFormat] = 0;
        state.Context[Cx.DbShaderControl] = 0x10 | (1u << 10); // EXEC_ON_NOOP: the program runs for its stores
        state.Context[Cx.SpiPsInputEna] = 0x300; // POS_X_FLOAT, POS_Y_FLOAT
        state.Context[Cx.SpiPsInputAddr] = 0x300;
        var triangles = Enumerable.Range(1, Triangles).SelectMany(static number => new[]
        {
            SceneVertex.At(-1, -1, 0.5f, number, 0, 0),
            SceneVertex.At(3, -1, 0.5f, number, 0, 0),
            SceneVertex.At(-1, 3, 0.5f, number, 0, 0),
        }).ToArray();
        uint[] userData = target == Target.Buffer
            ? [.. Descriptors.Buffer(data, 4, Size * Size, Format32UInt), 0, 0, 0, 0]
            : Descriptors.Texture(data, Format32UInt, Size, Size);
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, triangles, Program(target, collides, endsProgram), userData));

        var expected = start.Select(static pixel =>
            Enumerable.Range(1, Triangles).Aggregate(pixel, static (value, number) => unchecked((value * 3) + (uint)number))).ToArray();
        var pixels = MemoryMarshal.Cast<byte, uint>(rig.ReadImage(data, Size, Size)).ToArray();
        var wrong = Enumerable.Range(0, pixels.Length).Count(pixel => pixels[pixel] != expected[pixel]);
        Output.WriteLine($"{target}: {wrong} of {pixels.Length} pixels out of order");
        Assert.Equal(expected, pixels);
    }
}
