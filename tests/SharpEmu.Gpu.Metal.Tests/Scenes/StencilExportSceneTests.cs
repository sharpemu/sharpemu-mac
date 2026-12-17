// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A pixel shader that exports the stencil reference (MRTZ y with SPI_SHADER_Z_FORMAT 32_GR, DB_SHADER_CONTROL
/// STENCIL_TEST_VAL_EXPORT_ENABLE): the stencil test and REPLACE take the exported value instead of DB_STENCILREFMASK's
/// (upstream 3b5896ee4 / ad3cecef7, VK_EXT_shader_stencil_export; Metal's [[stencil]] output).
/// </summary>
public sealed class StencilExportSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint White = 0xFFFFFFFF;
    private const uint ZFormat32Gr = 2;
    private const uint StencilTestValueExport = 1u << 1;

    /// <summary>s0 = the stencil reference. MRTZ = (0, s0), MRT0 = 1.0. Assembled with llvm-mc -mcpu=gfx1030.</summary>
    private static readonly uint[] ExportingPixel =
    [
        0x7E040280,                // v_mov_b32 v2, 0
        0x7E060200,                // v_mov_b32 v3, s0
        0xF8000083, 0x00000302,    // exp mrtz v2, v3, off, off
        0x7E0802F2,                // v_mov_b32 v4, 1.0
        0xF800180F, 0x04040404,    // exp mrt0 v4, v4, v4, v4 done vm
        0xBF810000,                // s_endpgm
    ];

    private static SceneState Exporting(DepthRig d, CompareFunc stencilFunc, StencilFace face)
    {
        var state = d.State().DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: stencilFunc);
        state.Context[Cx.DbShaderControl] = StencilTestValueExport;
        state.Context[Cx.SpiShaderZFormat] = ZFormat32Gr;
        DepthSceneTests.SetStencil(state, face);
        return state;
    }

    // REPLACE (the test value) writes the reference the shader exported, not the register's.
    [Fact]
    public void ReplaceWritesTheExportedReference()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var state = Exporting(d, CompareFunc.Always, new StencilFace(0, 3, 3, Ref: 0x11));
        rig.DrawMesh(d.Pm4, state, d.Rect(0.5f, 1, 1, 1, 0, 0, 16, 32), ExportingPixel, [0x5Au]);
        var stencil = d.QueueStencilReadback();
        var colour = d.QueueColorReadback();
        rig.Submit(d.Pm4);
        var values = stencil();
        Assert.Equal(0x5A, values[(16 * Size) + 4]);
        Assert.Equal(0x00, values[(16 * Size) + 24]);
        Assert.Equal(White, colour()[(16 * Size) + 4]);
    }

    // The compare takes the exported reference too: EQUAL against a stored 0x5A passes for a shader exporting 0x5A and
    // fails for one exporting 0x33, whatever the register reference (0x33, then 0x5A) says.
    [Fact]
    public void TheCompareTakesTheExportedReference()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var seed = d.State().DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(seed, new StencilFace(0, 3, 3, Ref: 0x5A));
        seed.Context[Cx.CbTargetMask] = 0;
        d.Draw(seed, d.Full(0.5f, 0, 0, 0));
        rig.DrawMesh(d.Pm4, Exporting(d, CompareFunc.Equal, new StencilFace(0, 0, 0, Ref: 0x33, Write: 0)),
            d.Rect(0.5f, 1, 1, 1, 0, 0, 16, 32), ExportingPixel, [0x5Au]);
        rig.DrawMesh(d.Pm4, Exporting(d, CompareFunc.Equal, new StencilFace(0, 0, 0, Ref: 0x5A, Write: 0)),
            d.Rect(0.5f, 1, 1, 1, 16, 0, 32, 32), ExportingPixel, [0x33u]);
        var colour = d.QueueColorReadback();
        rig.Submit(d.Pm4);
        var colours = colour();
        Assert.Equal(White, colours[(16 * Size) + 4]);
        Assert.NotEqual(White, colours[(16 * Size) + 24]);
    }
}
