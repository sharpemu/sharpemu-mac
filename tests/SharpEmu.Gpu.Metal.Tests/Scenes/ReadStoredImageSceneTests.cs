// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A program that loads and stores one image binds one texture for both, from the first draw on. The load is bound first, and
/// a small linear image that was only ever read is a texture over the guest's bytes (MetalLinearWindowView), which nothing can
/// be stored to: the store gives the image a texture of its own, and the load has to follow it there.
/// </summary>
public sealed class ReadStoredImageSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Format32UInt = 20;
    private const int Triangles = 8;

    // v0, v1 = the pixel, v8 = the triangle's number: image[pixel] = image[pixel] * 3 + v8, at the fragment's own pixel, which
    // the host orders by primitive.
    private static readonly uint[] LoadChangeStore =
    [
        0xBEFC0308,                // s_mov_b32 m0, s8
        0xC8220002,                // v_interp_mov_f32_e32 v8, p0, attr0.x
        0x7E100F08,                // v_cvt_u32_f32_e32 v8, v8
        0x7E000F00,                // v_cvt_u32_f32_e32 v0, v0
        0x7E020F01,                // v_cvt_u32_f32_e32 v1, v1
        0xF0001108, 0x00000400,    // image_load v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xD5690004, 0x02010704,    // v_mul_lo_u32 v4, v4, 3
        0x4A081104,                // v_add_nc_u32_e32 v4, v4, v8
        0xF0201108, 0x00000400,    // image_store v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xF8001890, 0x00000000,    // exp null off, off, off, off done vm
        0xBF810000,                // s_endpgm
    ];

    [Theory]
    [InlineData(false)]
    [InlineData(true)] // an earlier draw left the image with a texture that a store can use
    public void ALoadReadsTheTextureTheStoresOfItsDrawWrite(bool storedBefore)
    {
        using var rig = CreateRig();
        if (rig is null) return;

        var start = Enumerable.Range(0, (int)(Size * Size)).Select(static pixel => (uint)pixel).ToArray();
        var image = rig.LinearImage(Size, Size, 4, MemoryMarshal.AsBytes<uint>(start));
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
        var draws = storedBefore ? 2 : 1;
        for (var draw = 0; draw < draws; draw++)
        {
            rig.Submit(rig.DrawMesh(new ScenePm4(), state, triangles, LoadChangeStore, Descriptors.Texture(image, Format32UInt, Size, Size)));
        }

        var expected = start.Select(pixel => Enumerable.Range(0, draws * Triangles)
            .Aggregate(pixel, static (value, index) => unchecked((value * 3) + (uint)(index % Triangles) + 1))).ToArray();
        Assert.Equal(expected, rig.ReadImage<uint>(image, Size, Size));
    }
}
