// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// One-sample colour over two-sample depth that a draw reads and does not write: colour sample 0 takes the coverage of sample 0
/// alone, so the draw is drawn at one sample against that sample's depth (MixedSampleRules.SameAtOneSample). Ghost of Tsushima
/// draws its decals that way, into changing sets of its G-buffer's targets. Sample 0 lies at the pixel centre, so the picture is
/// the one of the same scene over one-sample depth.
/// </summary>
public sealed class OneSampleOverDeeperDepthSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 96;
    private static readonly int[][] Sets = [[0, 1, 2], [0, 2], [0, 1, 2]];
    private static readonly (uint Format, uint NumberType, uint Bytes)[] Formats = [(10, 0, 4), (12, 0, 8), (10, 0, 4)];

    private static uint[] Colours(int targets)
    {
        List<uint> code = [0xBEFC0300, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xC8100200, 0xC8110201, 0xC8140300, 0xC8150301];
        for (var target = 0; target < targets; target++)
        {
            code.AddRange([0xF800000F | ((uint)target << 4) | (target == targets - 1 ? 0x1800u : 0u), 0x05040302]);
        }

        return [.. code, 0xBF810000];
    }

    private static List<SceneVertex> Triangles(Random random, int count)
    {
        var vertices = new List<SceneVertex>(count * 3);
        float Next(float scale) => ((float)random.NextDouble() - 0.5f) * scale;
        for (var triangle = 0; triangle < count; triangle++)
        {
            float x = Next(2f), y = Next(2f);
            for (var corner = 0; corner < 3; corner++)
            {
                vertices.Add(SceneVertex.At(x + Next(0.8f), y + Next(0.8f), (float)random.NextDouble(), (float)random.NextDouble(),
                    (float)random.NextDouble(), (float)random.NextDouble(), (float)random.NextDouble()));
            }
        }

        return vertices;
    }

    private static SceneState Over(ulong depth, uint samplesLog2, bool writes, CompareFunc compare)
    {
        var state = new SceneState(Size, Size).DepthTarget(depth, Size, Size, zFormat: 3).DepthControl(true, writes, compare);
        state.Context[Cx.DbZInfo] |= samplesLog2 << 2;
        state.Context[Cx.PaScAaConfig] = samplesLog2 | (samplesLog2 << 4);
        state.Context[Cx.CbTargetMask] = 0;
        return state;
    }

    private static void Bind(SceneState state, ulong[] colors, int[] set)
    {
        var (mask, formats) = (0u, 0u);
        for (var slot = 0u; slot < set.Length; slot++)
        {
            var target = set[slot];
            state.ColorTarget(slot, colors[target], Size, Size, Formats[target].Format, Formats[target].NumberType);
            mask |= 0xFu << (int)(4 * slot);
            formats |= 9u << (int)(4 * slot);
            state.Context[Cx.CbBlend0Control + slot] = 0x4000_0504u | (4u << 16) | (5u << 24);
        }

        state.Context[Cx.CbTargetMask] = mask;
        state.Context[Cx.CbShaderMask] = mask;
        state.Context[Cx.SpiShaderColFormat] = formats;
    }

    private ulong[] Targets(SceneRig rig, Random random) => [.. Formats.Select(format =>
    {
        var texels = new byte[Size * Size * format.Bytes];
        random.NextBytes(texels.AsSpan());
        return rig.LinearImage(Size, Size, format.Bytes, texels);
    })];

    // A prepass of random triangles, decals over it, more of the prepass, and decals over that.
    private byte[][] Decals(uint samplesLog2)
    {
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        rig.Host.OneSampleWhereSame = true;
        rig.Host.AsynchronousGraphics = false;
        var random = new Random(41);
        var colors = Targets(rig, random);
        var depth = rig.Memory.Allocate(0x200000, 0x10000);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, Over(depth, samplesLog2, true, CompareFunc.Always), SceneDraws.Quad(0.9f, 0, 0, 0));
        for (var run = 0; run < 2; run++)
        {
            rig.DrawMesh(pm4, Over(depth, samplesLog2, true, CompareFunc.LessEqual), Triangles(random, 40));
            foreach (var set in Sets)
            {
                var state = Over(depth, samplesLog2, false, CompareFunc.LessEqual);
                Bind(state, colors, set);
                rig.DrawMesh(pm4, state, Triangles(random, 30), Colours(set.Length));
            }
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0, rig.Host.TakeMixedColorPasses());
        // The stand-in is filled once for the decals after each part of the prepass.
        Assert.Equal(samplesLog2 == 0 ? 0 : 2, rig.Host.TakeMixedDepthFills());
        var passes = rig.Host.TakeMixedDepthPasses();
        Assert.Equal(passes, rig.Host.TakeMixedDepthKept());
        Assert.True(samplesLog2 == 0 || passes >= 2);
        return [.. colors.Select((address, target) => rig.ReadImage(address, Size, Size, Formats[target].Bytes))];
    }

    [Fact]
    public void DecalsOverTwoSampleDepthAreThoseOverItsFirstSample()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        var over = Decals(samplesLog2: 1);
        var plain = Decals(samplesLog2: 0);
        for (var target = 0; target < Formats.Length; target++)
        {
            Assert.Equal(plain[target], over[target]);
        }
    }

    // Draws that write depth and draws that do not, in turn and into the same targets, share the pass of temporaries the first
    // that writes opens: drawn at one sample, each of the others would cut it.
    [Theory]
    [InlineData(true, 1, 0)]
    [InlineData(false, 1, 1)]
    public void DrawsInTurnStayInThePassOfTemporaries(bool writesFirst, int temporaries, int oneSample)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        rig.Host.OneSampleWhereSame = true;
        rig.Host.AsynchronousGraphics = false;
        var random = new Random(5);
        var colors = Targets(rig, random);
        var depth = rig.Memory.Allocate(0x200000, 0x10000);
        var pm4 = new ScenePm4();
        for (var draw = 0; draw < 6; draw++)
        {
            var state = Over(depth, 1, (draw % 2 == 0) == writesFirst, CompareFunc.LessEqual);
            Bind(state, colors, Sets[0]);
            rig.DrawMesh(pm4, state, Triangles(random, 4), Colours(3));
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal((temporaries, oneSample), ((int)rig.Host.TakeMixedColorPasses(), (int)rig.Host.TakeMixedDepthPasses()));
    }
}
