// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A depth-only foliage cutout (upstream B4-8, RenderHostDeviceTests.AlphaToMask twin): the pixel program exports MRT0
/// alpha at location 0 with no colour target bound, and DB_ALPHA_TO_MASK turns that alpha into the sample coverage of the
/// depth write. The shared engine keeps the unattached colour(0) output (1ebef084b); here Metal has to draw it.
/// </summary>
public sealed class AlphaToMaskDepthOnlySceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 16;
    private const uint Tile = 27; // 64KB_R_X, the render-target swizzle
    private const uint Fmt8888 = 10;

    private static readonly uint AlphaToMask = 1u | (3u << 8) | (1u << 10) | (0u << 12) | (2u << 14) | (2u << 16);

    private static SceneState Depth(ulong depth)
    {
        var state = new SceneState(Size, Size).DepthTarget(depth, Size, Size, zFormat: 3);
        state.Context[Cx.DbZInfo] |= 2u << 2; // 4 samples
        state.Context[Cx.PaScAaConfig] = 2u | (2u << 4);
        return state;
    }

    private static SceneState Color(ulong color, ulong depth)
    {
        var state = new SceneState(Size, Size).ColorTarget(0, color, Size, Size, Fmt8888, 0, tileMode: Tile, samplesLog2: 2)
            .DepthTarget(depth, Size, Size, zFormat: 3);
        state.Context[Cx.DbZInfo] |= 2u << 2;
        state.Context[Cx.PaScAaConfig] = 2u | (2u << 4);
        return state;
    }

    private static SceneVertex[] Rect(float z, float r, float g, float b, float a, float x0, float x1) =>
        SceneDraws.Quad(z, r, g, b, a, -1f + (2f * x0 / Size), -1f, -1f + (2f * x1 / Size), 1f);

    [Fact]
    public void ADepthOnlyCutoutWritesDepthOnlyWhereTheAlphaCoversSamples()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var msaa = rig.Memory.Allocate(Size * Size * 4 * 4 + 0x20000, 0x10000);
        var resolved = rig.ColorTarget(Size, Size);
        var pm4 = new ScenePm4();

        // Depth 0.9 everywhere, then a depth-only cutout at 0.5: alpha 0 over the left half, alpha 1 over the right half.
        rig.DrawMesh(pm4, Depth(depth).DepthControl(true, true, CompareFunc.Always), Rect(0.9f, 0, 0, 0, 1, 0, Size));
        var cutout = Depth(depth).DepthControl(true, true, CompareFunc.Less);
        cutout.Context[Cx.DbAlphaToMask] = AlphaToMask;
        rig.DrawMesh(pm4, cutout, Rect(0.5f, 1, 1, 1, 0f, 0, Size / 2));
        rig.DrawMesh(pm4, cutout, Rect(0.5f, 1, 1, 1, 1f, Size / 2, Size));

        // A blue background, then a green quad at 0.7 tested LESS against what the cutout left: it shows where depth went in.
        rig.DrawMesh(pm4, Color(msaa, depth).DepthControl(false, false, CompareFunc.Always), Rect(0.1f, 0, 0, 1, 1, 0, Size));
        rig.DrawMesh(pm4, Color(msaa, depth).DepthControl(true, false, CompareFunc.Less), Rect(0.7f, 0, 1, 0, 1, 0, Size));

        var resolve = new SceneState(Size, Size)
            .ColorTarget(0, msaa, Size, Size, Fmt8888, 0, tileMode: Tile, samplesLog2: 2)
            .ColorTarget(1, resolved, Size, Size, Fmt8888, 0);
        resolve.Context[Cx.PaScAaConfig] = 2u | (2u << 4);
        resolve.Context[Cx.CbColorControl] = (3u << 4) | (0xCCu << 16);
        resolve.Context[Cx.CbTargetMask] = 0xFF;
        resolve.Context[Cx.CbShaderMask] = 0xFF;
        rig.DrawMesh(pm4, resolve, SceneDraws.Quad(0.5f, 0, 0, 0, 0));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);

        var pixels = rig.ReadImage(resolved, Size, Size);
        var errors = new List<string>();
        foreach (var (x, y) in new[] { (1, 1), (4, 8), (6, 14), (9, 2), (12, 8), (14, 15) })
        {
            var offset = ((y * (int)Size) + x) * 4;
            byte[] want = x < Size / 2 ? [0, 255, 0, 255] : [0, 0, 255, 255];
            if (!pixels.AsSpan(offset, 4).SequenceEqual(want))
            {
                errors.Add($"({x},{y}): got {pixels[offset]},{pixels[offset + 1]},{pixels[offset + 2]},{pixels[offset + 3]} " +
                    $"want {want[0]},{want[1]},{want[2]},{want[3]}");
            }
        }

        Assert.True(errors.Count == 0, string.Join(" | ", errors));
    }
}
