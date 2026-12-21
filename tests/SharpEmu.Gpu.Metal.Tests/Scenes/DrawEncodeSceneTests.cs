// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draws in one render pass whose argument and push blocks are new ranges of the same ring buffer move the bound
/// buffer's offset (-set*BufferOffset:atIndex:) instead of binding it again; each stripe still renders the texture it
/// binds, the same with the switch off, and the encoder-state verify (SHARPEMU_METAL_ENCODE_VERIFY) finds every slot
/// holding what the draw binds.
/// </summary>
public sealed class DrawEncodeSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Size = 8;
    private const uint Width = 16;

    private static readonly uint[] Sample =
    [
        0xBEFC0310,                // s_mov_b32 m0, s16
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0xC8100200,                // v_interp_p1_f32_e32 v4, v0, attr0.z
        0xC8110201,                // v_interp_p2_f32_e32 v4, v1, attr0.z
        0xF0800F08, 0x00400802,    // image_sample v[8:11], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,    // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                // s_endpgm
    ];

    private static ulong SolidTexture(SceneRig rig, uint abgr)
    {
        var texels = new uint[Size * 64];
        Array.Fill(texels, abgr);
        var address = rig.Memory.Allocate(Size * 64 * 4, 0x10000);
        rig.Memory.Write(address, MemoryMarshal.AsBytes(texels.AsSpan()));
        return address;
    }

    private sealed record Outcome(byte[] Pixels, long StageOffsets, long Checks);

    private Outcome Run(bool offsetRebind)
    {
        using var rig = CreateRig();
        Assert.NotNull(rig);
        rig.Host.EncodeVerify = true;
        rig.Host.BufferOffsetRebind = offsetRebind;
        const uint red = 0xFF0000FF;
        const uint green = 0xFF00FF00;
        const uint blue = 0xFFFF0000;
        uint[] colours = [red, green, blue, red, green, green, blue, red];
        var textures = colours.Distinct().ToDictionary(colour => colour, colour => SolidTexture(rig, colour));
        var target = rig.ColorTarget(Width, Width, 16, 0xFF);
        var state = new SceneState(Width, Width).ColorTarget(0, target, Width, Width, format: 14, numberType: 7);
        SceneVertex[] quad =
        [
            SceneVertex.At(-1, -1, 0.5f, 0, 1, 0, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1),
            SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1),
            SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1), SceneVertex.At(1, 1, 0.5f, 1, 0, 0, 1),
        ];
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < colours.Length; stripe++)
        {
            state.ScreenScissor(stripe * 2, 0, (stripe * 2) + 2, (int)Width);
            uint[] data = [.. Descriptors.Texture(textures[colours[stripe]], Rgba8, Size, Size), .. Descriptors.Sampler(), 0, 0, 0, 0];
            rig.DrawMesh(pm4, state, quad, Sample, data);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var pixels = rig.ReadImage(target, Width, Width, 16).ToArray();
        var floats = MemoryMarshal.Cast<byte, float>(pixels);
        for (var stripe = 0; stripe < colours.Length; stripe++)
        {
            var at = ((8 * (int)Width) + (stripe * 2)) * 4;
            var colour = colours[stripe];
            for (var channel = 0; channel < 4; channel++)
            {
                var expected = ((colour >> (channel * 8)) & 0xFF) / 255f;
                Assert.True(MathF.Abs(floats[at + channel] - expected) <= 0.01f,
                    $"offsetRebind={offsetRebind} stripe {stripe} channel {channel} is {floats[at + channel]}, expected {expected}");
            }
        }

        var outcome = new Outcome(pixels, rig.Host.BufferOffsetRebinds.StageOffsets, rig.Host.EncodeVerifyChecks);
        output.WriteLine($"offset_rebind={offsetRebind} stage_offset_rebinds={outcome.StageOffsets} verify_checks={outcome.Checks}");
        return outcome;
    }

    [Fact]
    public void ArgumentRangesOfOneRingBufferMoveTheBoundOffsetAndRenderAsFullBinds()
    {
        using (var probe = CreateRig())
        {
            if (probe is null) return;
        }

        var moved = Run(offsetRebind: true);
        var full = Run(offsetRebind: false);
        Assert.True(moved.StageOffsets > 0, "no argument or push block moved only its offset");
        Assert.Equal(0L, full.StageOffsets);
        Assert.True(moved.Checks >= 8);
        Assert.Equal(full.Pixels, moved.Pixels);
    }
}
