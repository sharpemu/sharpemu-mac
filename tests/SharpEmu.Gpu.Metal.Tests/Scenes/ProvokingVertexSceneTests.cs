// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The provoking vertex (PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST, upstream ae261989d) on Metal, whose
/// provoking vertex is fixed to the first: the host rewrites the draw's vertex order (MetalPrimitiveRewrite).
/// A flat interpolant (SPI_PS_INPUT_CNTL.FLAT_SHADE) shows which vertex provokes each triangle.
/// </summary>
public sealed class ProvokingVertexSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint Red = 0xFF0000FF;
    private const uint Green = 0xFF00FF00;
    private const uint Blue = 0xFFFF0000;
    private const uint White = 0xFFFFFFFF;
    private const uint ProvokingVertexLast = 1u << 19;
    private const uint FlatShade = 1u << 10;
    private const uint GeMultiPrimIbResetEn = 0x24B;

    private static SceneVertex V(float x, float y, uint colour) =>
        SceneVertex.At(x, y, 0.5f, (colour & 0xFF) / 255f, ((colour >> 8) & 0xFF) / 255f, ((colour >> 16) & 0xFF) / 255f);

    // Two triangles, left and right of the centre, spanning y -0.8..0.8: row 16 crosses both whichever way y maps.
    private static readonly SceneVertex[] List =
    [
        V(-0.9f, -0.8f, Red), V(-0.1f, -0.8f, Green), V(-0.5f, 0.8f, Blue),
        V(0.1f, -0.8f, Blue), V(0.9f, -0.8f, Red), V(0.5f, 0.8f, Green),
    ];

    // A quad strip split along the v1-v2 diagonal: (-0.5, 0) is in triangle 0 (v0 v1 v2), (0.5, 0) in triangle 1.
    private static readonly SceneVertex[] Strip =
    [
        V(-0.9f, -0.8f, Red), V(-0.9f, 0.8f, Green), V(0.9f, -0.8f, Blue), V(0.9f, 0.8f, White),
    ];

    private static uint[] Render(SceneRig rig, SceneVertex[] vertices, uint primitiveType, uint modeControl, bool flat,
        ushort[]? indices = null)
    {
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.PaSuScModeCntl] = modeControl;
        state.Context[Cx.SpiPsInputCntl0] = flat ? FlatShade : 0;
        state.Uconfig[Uc.VgtPrimitiveType] = primitiveType;
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(vertices));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1);
        if (indices is null)
        {
            pm4.DrawAuto((uint)vertices.Length);
        }
        else
        {
            var address = rig.Memory.Upload<ushort>(indices, 16);
            pm4.IndexType(0);
            pm4.DrawIndexed(address, (uint)indices.Length, (uint)indices.Length);
        }

        rig.Submit(pm4);
        return rig.ReadImage<uint>(target, Size, Size);
    }

    private static uint At(uint[] pixels, int x, int y) => pixels[(y * (int)Size) + x];

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AFlatTriangleListTakesTheProvokingVertexOfEachTriangle(bool last, bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pixels = Render(rig, List, Prim.TriangleList, last ? ProvokingVertexLast : 0, flat: true,
            indexed ? [0, 1, 2, 3, 4, 5] : null);
        Assert.Equal(last ? Blue : Red, At(pixels, 8, 16));
        Assert.Equal(last ? Green : Blue, At(pixels, 24, 16));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AFlatTriangleStripTakesVertexIOrIPlusTwo(bool last, bool indexed)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pixels = Render(rig, Strip, Prim.TriangleStrip, last ? ProvokingVertexLast : 0, flat: true,
            indexed ? [0, 1, 2, 3] : null);
        Assert.Equal(last ? Blue : Red, At(pixels, 8, 16));
        Assert.Equal(last ? White : Green, At(pixels, 24, 16));
    }

    // A restart splits an indexed strip; each piece starts its own vertex count, so the second piece's first triangle
    // is provoked by its own first (or third) vertex.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStripRestartStartsANewProvokingSequence(bool last)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.PaSuScModeCntl] = last ? ProvokingVertexLast : 0;
        state.Context[Cx.SpiPsInputCntl0] = FlatShade;
        state.Uconfig[Uc.VgtPrimitiveType] = Prim.TriangleStrip;
        state.Uconfig[GeMultiPrimIbResetEn] = 1;
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(List));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1);
        ushort[] indices = [0, 1, 2, 0xFFFF, 3, 4, 5];
        pm4.IndexType(0).DrawIndexed(rig.Memory.Upload<ushort>(indices, 16), 7, 7);
        rig.Submit(pm4);
        var pixels = rig.ReadImage<uint>(target, Size, Size);
        Assert.Equal(last ? Blue : Red, At(pixels, 8, 16));
        Assert.Equal(last ? Green : Blue, At(pixels, 24, 16));
    }

    // Smooth interpolants are not affected by the provoking vertex: the rewrite keeps every triangle's vertices.
    [Fact]
    public void ASmoothTriangleIsTheSameInBothModes()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var first = Render(rig, List, Prim.TriangleList, 0, flat: false);
        var last = Render(rig, List, Prim.TriangleList, ProvokingVertexLast, flat: false);
        Assert.Equal(first, last);
    }
}
