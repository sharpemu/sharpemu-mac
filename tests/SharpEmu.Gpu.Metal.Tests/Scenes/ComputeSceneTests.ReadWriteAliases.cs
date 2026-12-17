// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream VulkanVideoPresenter.ReadWriteAliases.cs (B5-10): a stage that reads a guest image through one binding and
/// writes it through another sees one image, as the GPU does: an in-place temporal history or a read-modify-write
/// accumulates. Each dispatch loads a texel through T# s[0:7] and stores it plus one through T# s[8:15], both over the
/// same guest image; a reader served from a separate copy of that image would see the first dispatch's input again.
/// </summary>
public sealed partial class ComputeSceneTests
{
    // image_load v4, v[0:1], s[0:7]; v4 += 1; image_store v4, v[0:1], s[8:15] (llvm-mc gfx1030 wave64).
    private static readonly uint[] LoadAddOneStore =
    [
        0xF0001108, 0x00000400,    // image_load v4, v[0:1], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x4A080881,                // v_add_nc_u32_e32 v4, 1, v4
        0xF0201108, 0x00020400,    // image_store v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF810000,                // s_endpgm
    ];

    // Reader and writer formats: the same format, and a 32-bit float reader of a 32-bit uint image (a load returns the
    // bits of a normal float unchanged, so the start value 1.0f keeps every step exact).
    [Theory]
    [InlineData(20u, 20u, 7u)]
    [InlineData(22u, 20u, 0x3F800000u)]
    public void AStageThatReadsAndWritesOneImageAccumulates(uint readFormat, uint writeFormat, uint start)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint size = 8;
        const int dispatches = 3;
        var bytes = (ulong)SceneDraws.LinearPitchBytes(size, 4) * size;
        var image = rig.Memory.Allocate(bytes, 0x10000);
        rig.Memory.Write<uint>(image, Enumerable.Repeat(start, (int)(bytes / 4)).ToArray());
        uint[] userData = [.. Descriptors.Texture(image, readFormat, size, size), .. Descriptors.Texture(image, writeFormat, size, size)];
        var pm4 = new ScenePm4();
        for (var dispatch = 0; dispatch < dispatches; dispatch++)
        {
            Setup(rig, pm4, LoadAddOneStore, userData, size, size, threadIdComponents: 1).DispatchDirect(1, 1, 1);
            CsFlush(pm4);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var texels = rig.ReadImage<uint>(image, size, size);
        var wrong = Enumerable.Range(0, texels.Length).Where(index => texels[index] != start + dispatches).ToArray();
        Assert.True(wrong.Length == 0,
            $"{wrong.Length} texels differ, first {wrong.FirstOrDefault()}: 0x{(wrong.Length > 0 ? texels[wrong[0]] : 0):X} vs 0x{start + dispatches:X}");
    }
}
