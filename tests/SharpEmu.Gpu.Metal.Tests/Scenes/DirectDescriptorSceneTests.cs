// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A directly bound T# (user data) that describes no texture binds as null instead of stopping the GPU (upstream
/// ad3cecef7, VulkanVideoPresenter.ResolveDirectTexture): the console reads a T# only when an image instruction runs,
/// and games leave such words in slots their shaders skip. Each rejected descriptor is counted
/// (MetalRenderHost.DirectTextureNullBindings) and warned once per shader, slot and words.
/// </summary>
public sealed class DirectDescriptorSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Size = 8;

    // image_sample_l of the T# in s[0:7] with the S# in s[8:11] at the interpolated (u, v), lod s12 (TextureSceneTests).
    private static readonly uint[] SampleL =
    [
        0xBEFC0310,                // s_mov_b32 m0, s16
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0x7E08020C,                // v_mov_b32_e32 v4, s12
        0xF0900F08, 0x00400802,    // image_sample_l v[8:11], v[2:4], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,    // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                // s_endpgm
    ];

    private static SceneVertex[] Quad()
    {
        static SceneVertex V(float x, float y, float u, float v) => SceneVertex.At(x, y, 0.5f, u, v, 0, 1);
        return [V(-1, -1, 0, 1), V(1, -1, 1, 1), V(-1, 1, 0, 0), V(-1, 1, 0, 0), V(1, -1, 1, 1), V(1, 1, 1, 0)];
    }

    private static float[] Draw(SceneRig rig, uint[] texture)
    {
        var target = rig.ColorTarget(Size, Size, 16, 0xFF);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size, format: 14, numberType: 7);
        uint[] userData = [.. texture, .. Descriptors.Sampler(), 0, 0, 0, 0];
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, Quad(), SampleL, userData));
        return MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, Size, Size, 16)).ToArray();
    }

    // Words a game leaves in a slot it does not sample that the shared materializer's cheap check passes (a known type
    // and format; ResourceMaterializer.ValidImageDescriptor zeroes the rest before the host sees them) but that describe
    // no texture the builder can make: a view whose base level is past its last level, and a 2D texture whose base layer
    // is past its one layer, and an FMASK format, which no host format reads (upstream a694a686b). (A T# at address zero is
    // the null texture already, not a rejected one.)
    [Theory]
    [InlineData("mip-view")]
    [InlineData("base-layer")]
    [InlineData("no-host-format")]
    public void ADirectTextureThatDescribesNoTextureBindsNullAndIsCounted(string kind)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var backing = rig.Memory.Allocate(0x40000, 0x10000);
        var words = kind switch
        {
            "mip-view" => Descriptors.Texture(backing, Rgba8, 64, 64, baseLevel: 3, lastLevel: 1, maxMip: 6),
            "base-layer" => Descriptors.Texture(backing, Rgba8, 64, 64, baseArray: 1),
            _ => Descriptors.Texture(backing, (uint)GuestPixelFormat.Fmask64S16F8, 64, 64),
        };
        var before = rig.Host.DirectTextureNullBindings;
        var pixels = Draw(rig, words);
        for (var pixel = 0; pixel < Size * Size; pixel++)
        {
            for (var channel = 0; channel < 3; channel++)
            {
                Assert.True(pixels[pixel * 4 + channel] == 0f, $"pixel {pixel} channel {channel} = {pixels[pixel * 4 + channel]}: the null texture reads zero");
            }
        }

        Assert.Empty(rig.Fatals);
        Assert.True(rig.Host.DirectTextureNullBindings > before, "the rejected descriptor was not counted");

        // A real texture bound through the same slot afterwards samples its texels: the rejection did not stick.
        var texture = rig.Memory.Allocate(0x10000, 0x10000);
        rig.Memory.Write<uint>(texture, Enumerable.Repeat(0xFF2040C0u, 0x10000 / 4).ToArray());
        var counted = rig.Host.DirectTextureNullBindings;
        var real = Draw(rig, Descriptors.Texture(texture, Rgba8, 64, 64));
        float[] expected = [0xC0 / 255f, 0x40 / 255f, 0x20 / 255f, 1f];
        for (var channel = 0; channel < 4; channel++)
        {
            Assert.True(MathF.Abs(real[channel] - expected[channel]) <= 0.5f / 255f, $"channel {channel} = {real[channel]}");
        }

        Assert.Equal(counted, rig.Host.DirectTextureNullBindings);
    }
}
