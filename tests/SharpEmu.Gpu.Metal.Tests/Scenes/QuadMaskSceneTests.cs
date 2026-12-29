// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// PA_SC_AA_MASK (upstream 6bf91ac0b): the rasterizer leaves out samples by the pixel's place in its 2x2 quad. Two draws
/// whose masks complement each other then cover every sample once: in color, in depth and in what the pixel program stores.
/// </summary>
public sealed class QuadMaskSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Red = 0xFF0000FF;
    private const uint Green = 0xFF00FF00;
    private const uint Blue = 0xFFFF0000;
    private const uint ZOrderEarly = 1u << 4;
    private const uint DepthBeforeShader = 1u << 12;

    // s[0:3] = counter V#, s4 = primitive mask. Adds 1 to record 0, then MRT0 = interpolated PARAM0.
    private static readonly uint[] CountedColor =
    [
        0xBEFC0304,                // s_mov_b32 m0, s4
        0x7E0C0281,                // v_mov_b32_e32 v6, 1
        0x7E0E0280,                // v_mov_b32_e32 v7, 0
        0xE0C82000, 0x80000607,    // buffer_atomic_add v6, v7, s[0:3], 0 idxen
        .. ScenePrograms.InterpolatedColor.AsSpan(1),
    ];

    // v0 = the pixel's x. MRT0 = half of the step of x between the quad's first two pixels: 0.5 in every pixel.
    private static readonly uint[] HalfOfPositionStep =
    [
        0x7E0202FA, 0xFF040000,    // v_mov_b32_dpp v1, v0 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf fi:1
        0x7E0402FA, 0xFF045500,    // v_mov_b32_dpp v2, v0 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf fi:1
        0x08020302,                // v_sub_f32_e32 v1, v2, v1
        0x100202F0,                // v_mul_f32_e32 v1, 0.5, v1
        0xF800180F, 0x01010101,    // exp mrt0 v1, v1, v1, v1 done vm
        0xBF810000,                // s_endpgm
    ];

    private static SceneState Masked(SceneState state, ulong mask)
    {
        state.Context[Cx.PaScAaMaskX0Y0X1Y0] = (uint)mask;
        state.Context[Cx.PaScAaMaskX0Y1X1Y1] = (uint)(mask >> 32);
        return state;
    }

    private static bool Keeps(ulong mask, int pixel) =>
        ((mask >> ((((pixel % (int)Size) & 1) + (((pixel / (int)Size) & 1) * 2)) * 16)) & 1) != 0;

    private static uint[] Expected(Func<int, uint> value) => [.. Enumerable.Range(0, (int)(Size * Size)).Select(value)];

    // Only the pixel at (1, 1) of each quad; the upper row; no pixel at all.
    [Theory]
    [InlineData(1ul << 48, DepthBeforeShader)]
    [InlineData(1ul << 48, ZOrderEarly)]
    [InlineData(0x0000_0000_0001_0001ul, DepthBeforeShader)]
    [InlineData(0ul, DepthBeforeShader)]
    public void ComplementaryMasksCoverEachPixelOnce(ulong mask, uint control)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3);
        var counter = rig.Memory.Allocate(64, 256);
        rig.Memory.Write<uint>(counter, new uint[16]);

        void Draw(ulong quadMask, float z, float r, float g)
        {
            var state = Masked(d.State().DepthControl(true, true, CompareFunc.Always), quadMask);
            state.Context[Cx.DbShaderControl] = control;
            rig.Submit(rig.DrawMesh(new ScenePm4(), state, d.Full(z, r, g, 0), CountedColor, Descriptors.Buffer(counter, 4, 16, 20)));
        }

        Draw(mask, 0.25f, 1, 0);
        Assert.Equal(Expected(pixel => Keeps(mask, pixel) ? Red : 0u), rig.ReadImage<uint>(d.Color, Size, Size));
        Assert.Equal((uint)Expected(static pixel => (uint)pixel).Count(pixel => Keeps(mask, (int)pixel)), rig.Read<uint>(counter, 1)[0]);

        Draw(~mask, 0.75f, 0, 1);
        Assert.Equal(Expected(pixel => Keeps(mask, pixel) ? Red : Green), rig.ReadImage<uint>(d.Color, Size, Size));
        Assert.Equal(Size * Size, rig.Read<uint>(counter, 1)[0]);

        // Blue passes where the second draw left its depth.
        rig.Submit(rig.DrawMesh(new ScenePm4(), Masked(d.State().DepthControl(true, false, CompareFunc.Less), ulong.MaxValue), d.Full(0.5f, 0, 0, 1)));
        Assert.Equal(Expected(pixel => Keeps(mask, pixel) ? Red : Blue), rig.ReadImage<uint>(d.Color, Size, Size));
        Assert.Empty(rig.Fatals);
    }

    // A draw without a pixel stage of its own: the depth it writes is all it leaves.
    [Fact]
    public void ADrawWithoutAPixelProgramLeavesPixelsOutToo()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const ulong mask = 1ul << 16;
        var d = new DepthRig(rig, Size, Size, zFormat: 3);
        var pm4 = new ScenePm4();
        // Twice each: the second draw of a mask is answered from what the first one left.
        foreach (var (quadMask, z) in new[] { (ulong.MaxValue, 0.75f), (mask, 0.25f), (mask, 0.25f), (~mask, 0.9f), (~mask, 0.9f) })
        {
            var state = Masked(d.State().DepthControl(true, true, CompareFunc.Always), quadMask);
            state.Context[Cx.CbTargetMask] = 0;
            state.Context[Cx.CbShaderMask] = 0;
            state.Context[Cx.SpiShaderColFormat] = 0;
            rig.DrawMesh(pm4, state, d.Full(z, 1, 1, 1));
        }

        rig.DrawMesh(pm4, Masked(d.State().DepthControl(true, false, CompareFunc.Less), ulong.MaxValue), d.Full(0.8f, 0, 0, 1));
        rig.Submit(pm4);
        Assert.Equal(Expected(pixel => Keeps(mask, pixel) ? 0u : Blue), rig.ReadImage<uint>(d.Color, Size, Size));
        Assert.Empty(rig.Fatals);
    }

    // The test comes first as long as it writes nothing, so a hidden pixel stores nothing.
    [Fact]
    public void HiddenPixelsOfAMaskedDrawStoreNothing()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3);
        var counter = rig.Memory.Allocate(64, 256);
        rig.Memory.Write<uint>(counter, new uint[16]);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 1, 0, 0));
        var state = Masked(d.State().DepthControl(true, false, CompareFunc.Less), 1ul << 48);
        state.Context[Cx.DbShaderControl] = DepthBeforeShader;
        rig.DrawMesh(pm4, state, d.Full(0.75f, 0, 1, 0), CountedColor, Descriptors.Buffer(counter, 4, 16, 20));
        rig.Submit(pm4);
        Assert.Equal(Expected(static _ => Red), rig.ReadImage<uint>(d.Color, Size, Size));
        Assert.Equal(0u, rig.Read<uint>(counter, 1)[0]);
    }

    // The pixels a mask leaves out still run beside the kept ones, whose derivatives read them.
    [Theory]
    [InlineData(1ul << 48)]
    [InlineData(1ul)]
    public void AKeptPixelHasItsDerivativeBesideDroppedOnes(ulong mask)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3);
        var state = Masked(d.State(), mask);
        state.Context[Cx.SpiPsInputEna] = 0x100; // POS_X_FLOAT
        state.Context[Cx.SpiPsInputAddr] = 0x100;
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, d.Full(0.5f, 1, 1, 1), HalfOfPositionStep));
        Assert.Equal(Expected(pixel => Keeps(mask, pixel) ? 0x80808080u : 0u), rig.ReadImage<uint>(d.Color, Size, Size));
    }

    // Draws in one pass that differ in their mask alone: each takes its own, whatever is kept of the one before.
    [Fact]
    public void ConsecutiveDrawsTakeTheirOwnMasks()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = new DepthRig(rig, Size, Size, zFormat: 3);
        var pm4 = new ScenePm4();
        ulong[] masks = [1ul, 1ul << 16, 1ul << 32, 1ul << 48, 1ul | (1ul << 48), 0ul, 1ul << 16];
        float[] shades = [0.2f, 0.4f, 0.6f, 0.8f, 1f, 0f, 0.4f];
        for (var index = 0; index < masks.Length; index++)
        {
            rig.DrawMesh(pm4, Masked(d.State(), masks[index]), d.Full(0.5f, shades[index], 0, 0));
        }

        rig.Submit(pm4);
        Assert.Equal(Expected(pixel =>
        {
            var last = Array.FindLastIndex(masks, mask => Keeps(mask, pixel));
            return 0xFF000000u | (uint)MathF.Round(shades[last] * 255f);
        }), rig.ReadImage<uint>(d.Color, Size, Size));
    }

    // PA_SC_AA_CONFIG declares two samples over a target that holds one (EQAA). Every pixel keeps one of the two, so all are drawn.
    [Theory]
    [InlineData(0x0001_0001_0001_0001ul)]
    [InlineData(0x0002_0002_0002_0002ul)]
    [InlineData(0x0001_0002_0002_0001ul)]
    public void APixelIsDrawnWhileItKeepsAnyDeclaredSample(ulong mask)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint size = 16;
        var color = rig.ColorTarget(size, size);
        var state = Masked(new SceneState(size, size).ColorTarget(0, color, size, size), mask);
        state.Context[Cx.PaScAaConfig] = 1u | (1u << 4);
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, SceneDraws.Quad(0.5f, 1, 1, 1)));
        Assert.All(rig.ReadImage<uint>(color, size, size), static pixel => Assert.NotEqual(0u, pixel));
        Assert.Empty(rig.Fatals);
    }

    // Four samples a pixel: the mask keeps one, two, three and four of them.
    [Fact]
    public void AMaskLeavesSingleSamplesOfAPixelOut()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint size = 16;
        const ulong mask = 0x000F_0007_0003_0001ul;
        var msaa = rig.Memory.Allocate((size * size * 4 * 4) + 0x20000, 0x10000);
        var resolved = rig.ColorTarget(size, size);
        for (var draw = 0; draw < 2; draw++)
        {
            var pm4 = new ScenePm4();
            if (draw == 0)
            {
                rig.DrawMesh(pm4, Multisampled(), SceneDraws.Quad(0.5f, 0, 0, 0));
            }

            rig.DrawMesh(pm4, Masked(Multisampled(), draw == 0 ? mask : ~mask), SceneDraws.Quad(0.5f, 1, 1, 1));
            var resolve = Multisampled().ColorTarget(1, resolved, size, size);
            resolve.Context[Cx.CbColorControl] = (3u << 4) | (0xCCu << 16);
            resolve.Context[Cx.CbTargetMask] = 0xFF;
            resolve.Context[Cx.CbShaderMask] = 0xFF;
            rig.DrawMesh(pm4, resolve, SceneDraws.Quad(0.5f, 0, 0, 0, 0));
            rig.Submit(pm4);
            var pixels = rig.ReadImage<uint>(resolved, size, size);
            for (var pixel = 0; pixel < pixels.Length; pixel++)
            {
                var samples = draw == 1 ? 4 : 1 + (pixel % 2) + (pixel / (int)size % 2 * 2);
                Assert.InRange(pixels[pixel] & 0xFF, (255u * (uint)samples / 4) - 1, (255u * (uint)samples / 4) + 1);
            }
        }

        SceneState Multisampled()
        {
            var state = new SceneState(size, size).ColorTarget(0, msaa, size, size, tileMode: 27, samplesLog2: 2);
            state.Context[Cx.PaScAaConfig] = 2u | (2u << 4);
            return Masked(state, ulong.MaxValue);
        }
    }
}
