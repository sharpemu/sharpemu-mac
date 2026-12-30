// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A program whose only function constant is a state word (Gen5MslTranslator.StateWords.cs: an image store's channel order and
/// half-range flag) gets its variants as one with buffer words does: the first dispatch of a bound state runs generic, the
/// next the variant made for it, and both store the same texel.
/// </summary>
public sealed class StateWordVariantSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Side = 4;
    private const uint Half4 = 71;
    private const uint Float4 = 77;
    private static readonly TimeSpan BuildTimeout = TimeSpan.FromSeconds(60);

    // Texel (0, 0) of the image at s[0:7] = s[8:11].
    private static readonly uint[] StoreTexel =
    [
        0x7E000280,             // v_mov_b32 v0, 0
        0x7E020280,             // v_mov_b32 v1, 0
        0x7E080208,             // v_mov_b32 v4, s8
        0x7E0A0209,             // v_mov_b32 v5, s9
        0x7E0C020A,             // v_mov_b32 v6, s10
        0x7E0E020B,             // v_mov_b32 v7, s11
        0xF0201F08, 0x00000400, // image_store v[4:7], v[0:1], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xBF810000,             // s_endpgm
    ];

    [Fact]
    public void AStoreGetsAVariantForTheBoundImagesStateAndBothStoreTheSameTexel()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        Assert.True(MetalRenderHost.BufferWordConstants && rig.Host.ComputeBufferWordVariants);
        float[] texel = [1.5f, -70000f, 0.25f, 3f];

        // XYZW, ZYXW and XY01.
        foreach (var select in new uint[] { 0xFAC, 0xF2E, 0x22C })
        {
            var half = Store(rig, Half4, 8, select, texel);
            var whole = Store(rig, Float4, 16, select, texel);
            Output.WriteLine($"select=0x{select:X3} half={Convert.ToHexString(half)} float={Convert.ToHexString(whole)}");
            // Y is the second component in all three, and only the half format has a range to keep it in.
            Assert.Equal((Half)(-65504f), BitConverter.ToHalf(half, 2));
            Assert.Equal(-70000f, BitConverter.ToSingle(whole, 4));
            Assert.Equal(select == 0xF2E ? 0.25f : 1.5f, BitConverter.ToSingle(whole, 0));
        }

        Assert.Empty(rig.Fatals);
    }

    // The texel after a generic dispatch, and after one through the variant, which has to be the same.
    private static byte[] Store(SceneRig rig, uint format, uint texelBytes, uint select, float[] texel)
    {
        var before = rig.Host.BufferWordComputeCounters;
        var generic = Dispatch(rig, format, texelBytes, select, texel);
        Assert.True(rig.Host.WaitForBufferWordVariants(BuildTimeout));
        var between = rig.Host.BufferWordComputeCounters;
        var specialized = Dispatch(rig, format, texelBytes, select, texel);
        var after = rig.Host.BufferWordComputeCounters;
        Assert.Equal((before.Built + 1, before.Failed), (between.Built, between.Failed));
        Assert.Equal((between.Built, between.DrawsVariant + 1), (after.Built, after.DrawsVariant));
        Assert.Equal(Convert.ToHexString(generic), Convert.ToHexString(specialized));
        return generic;
    }

    private static byte[] Dispatch(SceneRig rig, uint format, uint texelBytes, uint select, float[] texel)
    {
        var target = rig.ColorTarget(Side, Side, texelBytes);
        var image = Descriptors.Texture(target, format, Side, Side, dstSelect: select);
        rig.Submit(rig.Dispatch(new ScenePm4(), StoreTexel,
            [.. image, .. texel.Select(BitConverter.SingleToUInt32Bits)], 1));
        return rig.ReadImage(target, Side, Side, texelBytes)[..(int)texelBytes];
    }
}
