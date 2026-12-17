// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Run-time depth compare through the real Metal host (RuntimeDepthCompare, upstream #1210): the shared engine pairs
/// each sampled 2D depth-compare image with a colour view, the program compares with the function of the S# bound at
/// draw time (its CompareSamplers shader-data entry), and the host picks per draw which view of the pair the T# binds
/// (its CompareImages bit). A colour-format T# (16_FLOAT here, which has no depth equivalent) is compared in the
/// shader; a depth-format T# by the native comparison sampler. Every expected value is computed here from the
/// (reference OP texel) rule.
/// </summary>
public sealed partial class ShadowSceneTests
{
    private const uint Float16Format = 13;
    private const uint Float32Format = 22;
    private static readonly Half ColourLow = (Half)0.25f;
    private static readonly Half ColourHigh = (Half)0.75f;

    // image_sample_c_l v8, v[4:7], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D, lod (as a float) from s13.
    private static readonly uint[] SampleCLodFromS13 =
    [
        .. Prologue,
        0x7E0E020D,                // v_mov_b32_e32 v7, s13
        0xF0B00108, 0x00400804,    // image_sample_c_l v8, v[4:7], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF8001801, 0x00000008,    // exp mrt0 v8, off, off, off done vm
        0xBF810000,                // s_endpgm
    ];

    /// <summary>A linear N x N 16_FLOAT texture: ColourHigh where <paramref name="high"/> holds, else ColourLow.</summary>
    private static ulong ColourMap(SceneRig rig, Func<int, int, bool> high)
    {
        var texels = new Half[N * N];
        for (var y = 0; y < N; y++)
        {
            for (var x = 0; x < N; x++)
            {
                texels[(y * N) + x] = high(x, y) ? ColourHigh : ColourLow;
            }
        }

        return rig.LinearImage(N, N, 2, MemoryMarshal.AsBytes<Half>(texels));
    }

    private static float ColourTexel(Func<int, int, bool> high, int x, int y) => (float)(high(x, y) ? ColourHigh : ColourLow);

    /// <summary>One full-target draw of <paramref name="program"/> sampling the T# <paramref name="texture"/>.</summary>
    private static ulong SampleTexture(SceneRig rig, ScenePm4 pm4, uint[] program, uint[] texture, uint[] sampler,
        float reference, uint extra = 0, SceneVertex[]? quad = null)
    {
        var target = rig.ColorTarget(N, N);
        var state = new SceneState(N, N).ColorTarget(0, target, N, N, format: 4, numberType: 7);
        uint[] userData = [.. texture, .. sampler, SceneState.F(reference), extra];
        rig.DrawMesh(pm4, state, quad ?? UvQuad(0, 0, 1, 1), program, userData);
        return target;
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(2u)]
    [InlineData(3u)]
    [InlineData(4u)]
    [InlineData(5u)]
    [InlineData(6u)]
    [InlineData(7u)]
    public void AColourFormatCompareAppliesTheBoundSamplersFunction(uint func)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var map = ColourMap(rig, RightHalf);
        var texture = Descriptors.Texture(map, Float16Format, N, N, dstSelect: DepthSwizzle);
        var sampler = Descriptors.Sampler(depthCompare: (CompareFunc)func);
        // Below both, equal to the left texel, between, equal to the right texel, above both.
        float[] references = [0.125f, 0.25f, 0.5f, 0.75f, 0.875f];
        var pm4 = new ScenePm4();
        var targets = references.Select(reference => SampleTexture(rig, pm4, SampleC, texture, sampler, reference)).ToArray();
        rig.Submit(pm4);
        var failures = new List<string>();
        for (var index = 0; index < references.Length; index++)
        {
            var reference = references[index];
            Check(failures, $"colour func {func} ref {reference:R}", ReadFloats(rig, targets[index], 1), 1, 0,
                (x, y) => Compare(func, reference, ColourTexel(RightHalf, x, y)) ? 1f : 0f);
        }

        AssertNone(failures);
    }

    [Fact]
    public void OneProgramComparesEachDrawWithItsOwnSamplerAndViewOfThePair()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // One stream, one program: the S# changes from draw to draw (only its compare function), and the bound T#
        // alternates between a depth target (native comparison view) and a 16_FLOAT texture (colour view).
        var scene = BuildDepth(rig, d16: false, RightHalf);
        var colour = Descriptors.Texture(ColourMap(rig, Pattern), Float16Format, N, N, dstSelect: DepthSwizzle);
        var depth = Descriptors.Texture(scene.Depth, Float32Format, N, N, tileMode: 24, dstSelect: DepthSwizzle);
        const float reference = 0.5f;
        var draws = new List<(uint Func, bool Colour, ulong Target)>();
        foreach (var func in new uint[] { 1, 4, 0, 7, 3, 6, 2, 5 })
        {
            var sampler = Descriptors.Sampler(depthCompare: (CompareFunc)func);
            draws.Add((func, false, SampleTexture(rig, scene.Pm4, SampleC, depth, sampler, reference)));
            draws.Add((func, true, SampleTexture(rig, scene.Pm4, SampleC, colour, sampler, reference)));
        }

        rig.Submit(scene.Pm4);
        var failures = new List<string>();
        foreach (var (func, isColour, target) in draws)
        {
            Check(failures, $"func {func} {(isColour ? "colour" : "depth")}", ReadFloats(rig, target, 1), 1, 0,
                (x, y) => Compare(func, reference, isColour ? ColourTexel(Pattern, x, y) : scene.Texel(x, y)) ? 1f : 0f);
        }

        AssertNone(failures);
    }

    [Fact]
    public void ABilinearColourCompareAtZeroLodFiltersThePerTexelVerdicts()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var texture = Descriptors.Texture(ColourMap(rig, Pattern), Float16Format, N, N, dstSelect: DepthSwizzle);
        var quad = UvQuad(0.05f, 0.05f, 0.95f, 0.95f);
        var pm4 = new ScenePm4();
        var target = SampleTexture(rig, pm4, SampleCLz, texture,
            Descriptors.Sampler(depthCompare: CompareFunc.Less, magFilter: 1, minFilter: 1), 0.5f, quad: quad);
        rig.Submit(pm4);
        float C(int x, int y) =>
            Compare(1, 0.5f, ColourTexel(Pattern, Math.Clamp(x, 0, (int)N - 1), Math.Clamp(y, 0, (int)N - 1))) ? 1f : 0f;
        float Expected(int x, int y)
        {
            var tx = ((0.05 + (0.9 * (x + 0.5) / N)) * N) - 0.5;
            var ty = ((0.05 + (0.9 * (y + 0.5) / N)) * N) - 0.5;
            var i0 = (int)Math.Floor(tx);
            var j0 = (int)Math.Floor(ty);
            var fx = (float)(tx - i0);
            var fy = (float)(ty - j0);
            return ((1 - fx) * (1 - fy) * C(i0, j0)) + (fx * (1 - fy) * C(i0 + 1, j0)) +
                   ((1 - fx) * fy * C(i0, j0 + 1)) + (fx * fy * C(i0 + 1, j0 + 1));
        }

        var failures = new List<string>();
        // Not a 0/1 verdict of the filtered texel: the four verdicts weighed by the bilinear fractions.
        Check(failures, "colour pcf", ReadFloats(rig, target, 1), 1, 0, Expected, 0.012f);
        AssertNone(failures);
    }

    [Theory]
    [InlineData(1u)]
    [InlineData(4u)]
    public void AMipmappedDepthFormatComparesTheLevelItSamples(uint func)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // A linear 32_FLOAT chain (addrlib gfx10 linear: levels from the smallest to the base, rows padded to 256
        // bytes): level 0 all ZLow, level 1 the pattern. A depth target is one level, so the levels are read as
        // colour and compared in the shader with the bound S#'s function (Ghost of Tsushima's culler).
        const uint level1 = N / 2;
        var level1Bytes = 256 * level1;
        var bytes = new byte[level1Bytes + (256 * N)];
        for (var y = 0; y < level1; y++)
        {
            for (var x = 0; x < level1; x++)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan((int)((y * 256) + (x * 4))), Pattern(x, y) ? ZHigh : ZLow);
            }
        }

        for (var y = 0; y < N; y++)
        {
            for (var x = 0; x < N; x++)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan((int)(level1Bytes + (y * 256) + (x * 4))), ZLow);
            }
        }

        var chain = rig.Memory.Allocate((ulong)bytes.Length, 0x10000);
        rig.Memory.Write(chain, bytes);
        var texture = Descriptors.Texture(chain, Float32Format, N, N, lastLevel: 1, dstSelect: DepthSwizzle);
        var sampler = Descriptors.Sampler(depthCompare: (CompareFunc)func, mipFilter: 1);
        var pm4 = new ScenePm4();
        var base0 = SampleTexture(rig, pm4, SampleCLodFromS13, texture, sampler, 0.5f, SceneState.F(0f));
        var base1 = SampleTexture(rig, pm4, SampleCLodFromS13, texture, sampler, 0.5f, SceneState.F(1f));
        rig.Submit(pm4);
        var failures = new List<string>();
        Check(failures, $"func {func} level 0", ReadFloats(rig, base0, 1), 1, 0,
            (x, y) => Compare(func, 0.5f, ZLow) ? 1f : 0f);
        Check(failures, $"func {func} level 1", ReadFloats(rig, base1, 1), 1, 0,
            (x, y) => Compare(func, 0.5f, Pattern(x / 2, y / 2) ? ZHigh : ZLow) ? 1f : 0f);
        AssertNone(failures);
    }
}
