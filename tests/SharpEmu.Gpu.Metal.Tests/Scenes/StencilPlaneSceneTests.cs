// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// What a depth target's stencil plane holds when something other than the depth pass wrote it: a shader storing to
/// the plane through an R8 image (upstream B5-16, AcquireStencilStorage writeBack for storage bindings) and a split
/// stencil record shorter than the depth image (upstream B5-17, bea02b75d / 3b5896ee4). Metal keeps the plane as its own
/// R8 texture and hands it to the depth image through SynchronizeStencilPlanes (MetalImageCache.cs).
/// </summary>
public sealed class StencilPlaneSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint Format8Uint = 5; // IMG_FORMAT 8_UINT
    private const uint DepthTileMode = 24; // 64KB_Z_X, the stencil plane's layout

    // image_load v4, v[0:1], s[0:7]; v4 += 1; image_store v4, v[0:1], s[8:15] (llvm-mc gfx1030 wave64).
    private static readonly uint[] LoadAddOneStore =
    [
        0xF0001108, 0x00000400,
        0xBF8C3F70,
        0x4A080881,
        0xF0201108, 0x00020400,
        0xBF810000,
    ];

    private static void FillStencil(DepthRig d, byte value)
    {
        var state = d.State().DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: value));
        state.Context[Cx.CbTargetMask] = 0;
        d.Draw(state, d.Full(0.5f, 0, 0, 0));
    }

    [Fact]
    public void AStorageWriteToTheStencilPlaneIsSeenByALaterStencilTest()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        FillStencil(d, 0x11);

        // A dispatch loads each stencil byte through an R8 image over the plane and stores it plus one.
        uint[] userData =
        [
            .. Descriptors.Texture(d.Stencil, Format8Uint, Size, Size, tileMode: DepthTileMode),
            .. Descriptors.Texture(d.Stencil, Format8Uint, Size, Size, tileMode: DepthTileMode),
        ];
        var compute = new SceneState(1, 1);
        compute.Context.Clear();
        compute.Uconfig.Clear();
        compute.ComputeShader(rig.Program(LoadAddOneStore), Size, Size, 1, userData, true, false, false, 1, 0);
        compute.Emit(d.Pm4).DispatchDirect(1, 1, 1);
        d.Pm4.Event(ScenePm4.EventCsPartialFlush);

        // The depth pass tests EQUAL against the stored value: 0x12 passes, a stale 0x11 does not.
        var test = d.State().DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Equal);
        DepthSceneTests.SetStencil(test, new StencilFace(0, 0, 0, Ref: 0x12, Write: 0));
        d.Draw(test, d.Full(0.5f, 0, 1, 0));
        var colour = d.QueueColorReadback();
        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);
        Assert.Empty(rig.Fatals);
        var values = stencil();
        var colours = colour();
        var wrongStencil = values.Count(value => value != 0x12);
        Assert.True(wrongStencil == 0, $"{wrongStencil} stencil bytes are not 0x12, first 0x{values[0]:X2}");
        Assert.All(colours, pixel => Assert.Equal(0xFF00FF00u, pixel));
    }

    [Fact]
    public void ASplitStencilRecordShorterThanTheDepthImageReplacesOnlyItsRows()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        FillStencil(d, 0x11);

        // The stencil bytes as a render target of half the depth image's height (an R8 target over the plane).
        const uint rows = Size / 2;
        var split = new SceneState(Size, rows).ColorTarget(0, d.Stencil, Size, rows, format: 1, numberType: 0, tileMode: DepthTileMode);
        split.Context[Cx.CbTargetMask] = 1;
        d.Rig.DrawMesh(d.Pm4, split, SceneDraws.Quad(0.5f, 0x22 / 255f, 0, 0, 1f));

        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);
        Assert.Empty(rig.Fatals);
        var values = stencil();
        var top = values.Take((int)(rows * Size)).Count(value => value != 0x22);
        var bottom = values.Skip((int)(rows * Size)).Count(value => value != 0x11);
        Assert.True(top == 0, $"{top} of the record's own stencil bytes are not 0x22, first 0x{values[0]:X2}");
        Assert.True(bottom == 0, $"{bottom} stencil bytes below the record lost their 0x11, first 0x{values[(int)(rows * Size)]:X2}");
    }
}
