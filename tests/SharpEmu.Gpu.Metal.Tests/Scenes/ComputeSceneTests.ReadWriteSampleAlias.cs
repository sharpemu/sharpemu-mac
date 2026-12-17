// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream VulkanVideoPresenter.ReadWriteAliases.cs (B5-10), the image_sample half: the stage reads a guest image through
/// an image_sample T# and writes it through another T# over the same bytes, so a texel the first dispatch stored is what
/// the next one samples. ReadWriteAliases covers the image_load reader.
/// </summary>
public sealed partial class ComputeSceneTests
{
    // The T# pair and the S# come from a descriptor table in memory (s[0:1] points at it: reader T# at +0x00, writer T# at
    // +0x20, S# at +0x40), as a title's resource table does; the user data has no room for 20 dwords.
    // v2 = x + 0.5; v3 = y + 0.5; image_sample v4, v[2:3], s[8:15], s[24:27] (unnormalized S#); v4 += 1.0;
    // image_store v4, v[0:1], s[16:23] (llvm-mc gfx1030 wave64).
    private static readonly uint[] SampleAddOneStore =
    [
        0xF40C0200, 0xFA000000,    // s_load_dwordx8 s[8:15], s[0:1], 0x0
        0xF40C0400, 0xFA000020,    // s_load_dwordx8 s[16:23], s[0:1], 0x20
        0xF4080600, 0xFA000040,    // s_load_dwordx4 s[24:27], s[0:1], 0x40
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E040D00,                // v_cvt_f32_u32_e32 v2, v0
        0x7E060D01,                // v_cvt_f32_u32_e32 v3, v1
        0x060404F0,                // v_add_f32_e32 v2, 0.5, v2
        0x060606F0,                // v_add_f32_e32 v3, 0.5, v3
        0xF0800108, 0x00C20402,    // image_sample v4, v[2:3], s[8:15], s[24:27] dmask:0x1 dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x060808F2,                // v_add_f32_e32 v4, 1.0, v4
        0xF0201108, 0x00040400,    // image_store v4, v[0:1], s[16:23] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF810000,                // s_endpgm
    ];

    [Fact]
    public void AStageThatSamplesAndWritesOneImageAccumulates()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint size = 8;
        const int dispatches = 3;
        const uint float32 = 22; // IMG_FORMAT 32_FLOAT
        var bytes = (ulong)SceneDraws.LinearPitchBytes(size, 4) * size;
        var image = rig.Memory.Allocate(bytes, 0x10000);
        rig.Memory.Write<uint>(image, Enumerable.Repeat(BitConverter.SingleToUInt32Bits(1f), (int)(bytes / 4)).ToArray());
        uint[] table =
        [
            .. Descriptors.Texture(image, float32, size, size),
            .. Descriptors.Texture(image, float32, size, size),
            .. Descriptors.Sampler(forceUnnormalized: true),
        ];
        var tableAddress = rig.Memory.Upload<uint>(table, 256);
        var pm4 = new ScenePm4();
        for (var dispatch = 0; dispatch < dispatches; dispatch++)
        {
            Setup(rig, pm4, SampleAddOneStore, [(uint)tableAddress, (uint)(tableAddress >> 32)], size, size, threadIdComponents: 1)
                .DispatchDirect(1, 1, 1);
            CsFlush(pm4);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var texels = rig.ReadImage<float>(image, size, size);
        var expected = 1f + dispatches;
        var wrong = Enumerable.Range(0, texels.Length).Where(index => texels[index] != expected).ToArray();
        Assert.True(wrong.Length == 0,
            $"{wrong.Length} texels differ, first {wrong.FirstOrDefault()}: {(wrong.Length > 0 ? texels[wrong[0]] : 0)} vs {expected}");
    }
}
