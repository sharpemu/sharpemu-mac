// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draws of one-sample colour over two-sample depth that change their targets between draws share one pass where the draws of
/// any other pass would (SubsetJoin, UnionPass, DepthOnlyJoin). Ghost of Tsushima draws decals into targets 0, 1 and 2 of its
/// G-buffer, then into 0 and 2, 0, 1 and 2, and 0 to 3, one draw or a few each. The picture is the one of the same draws into
/// all four targets, with a blend that keeps what is there for those outside the draw's set: one pass whatever is joined.
/// </summary>
public sealed class MixedSampleJoinSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 96;
    private const int Targets = 4;
    private const int Frames = 4;
    private static readonly int[][] Sets = [[0, 1, 2], [0, 2], [0, 1, 2], [0, 1, 2, 3], []];
    private static readonly (uint Format, uint NumberType, uint Bytes)[] Formats = [(10, 0, 4), (12, 0, 8), (10, 0, 4), (12, 7, 8)];

    private static uint[] Colours(int targets)
    {
        List<uint> code =
        [
            0xBEFC0300, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xC8100200, 0xC8110201, 0xC8140300, 0xC8150301,
        ];
        for (var target = 0; target < targets; target++)
        {
            code.Add(0xF800000F | ((uint)target << 4) | (target == targets - 1 ? 0x1800u : 0u));
            code.Add(0x05040302);
        }

        if (targets == 0)
        {
            code.AddRange([0xF8001890, 0x80808080]);    // exp null done vm
        }

        return [.. code, 0xBF810000];
    }

    // whole: every draw into all four targets, those outside its set blended as they were (a colour mask of zero would drop them).
    private (byte[][] Images, long[] Passes) Draw(bool join, bool whole, bool blend, uint overRasterize)
    {
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        rig.Host.JoinsMixedColor = join;
        // A draw whose joined pipeline is still compiling opens a pass of its own.
        rig.Host.AsynchronousGraphics = false;
        var random = new Random(23);
        var colors = Formats.Select(format =>
        {
            var texels = new byte[Size * Size * format.Bytes];
            random.NextBytes(texels.AsSpan());
            // No NaN in the float target: the blend's result would not say which draw made it.
            for (var at = 1; format.NumberType == 7 && at < texels.Length; at += 2) texels[at] &= 0x3B;
            return rig.LinearImage(Size, Size, format.Bytes, texels);
        }).ToArray();
        var depth = rig.Memory.Allocate(0x200000, 0x10000);
        var passes = new long[Frames];
        for (var frame = 0; frame < Frames; frame++)
        {
            // The first frame, in which the fourth target is not yet known to follow, draws beside the picture: where a pass ends
            // shows at the edges.
            var pm4 = new ScenePm4();
            foreach (var set in Sets)
            {
                var drawn = whole ? [0, 1, 2, 3] : set;
                var state = new SceneState(Size, Size).DepthTarget(depth, Size, Size, zFormat: 3)
                    .DepthControl(true, true, frame == 1 && ReferenceEquals(set, Sets[0]) ? CompareFunc.Always : CompareFunc.LessEqual);
                var (mask, formats) = (0u, 0u);
                for (var slot = 0u; slot < drawn.Length; slot++)
                {
                    var target = drawn[slot];
                    state.ColorTarget(slot, colors[target], Size, Size, Formats[target].Format, Formats[target].NumberType);
                    mask |= 0xFu << (int)(4 * slot);
                    formats |= 9u << (int)(4 * slot);
                    state.Context[Cx.CbBlend0Control + slot] = !set.Contains(target) ? 0x4000_0100u | (1u << 24)
                        : blend ? 0x4000_0504u | (4u << 16) | (5u << 24) : 0u;
                }

                state.Context[Cx.CbTargetMask] = mask;
                state.Context[Cx.CbShaderMask] = (1u << (4 * drawn.Length)) - 1;
                state.Context[Cx.SpiShaderColFormat] = formats;
                state.Context[Cx.DbZInfo] |= 1u << 2;
                state.Context[Cx.PaScAaConfig] = 1u | (1u << 4);
                state.Context[Cx.DbEqaa] = overRasterize << 24;
                rig.DrawMesh(pm4, state, Triangles(random, 30, frame == 0 ? 8f : 0f), Colours(drawn.Length));
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            passes[frame] = rig.Host.TakeMixedColorPasses();
            if (rig.Host.TakeSubsetRefusals() is { Length: > 0 } refusals) Output.WriteLine($"join {join} whole {whole} frame {frame}{refusals}");
        }

        return ([.. colors.Select((address, target) => rig.ReadImage(address, Size, Size, Formats[target].Bytes))], passes);
    }

    private static List<SceneVertex> Triangles(Random random, int count, float aside)
    {
        var vertices = new List<SceneVertex>(count * 3);
        float Next(float scale) => ((float)random.NextDouble() - 0.5f) * scale;
        for (var triangle = 0; triangle < count; triangle++)
        {
            float x = Next(2f) + aside, y = Next(2f), z = (float)random.NextDouble();
            for (var corner = 0; corner < 3; corner++)
            {
                vertices.Add(SceneVertex.At(x + Next(0.8f), y + Next(0.8f), z, (float)random.NextDouble(), (float)random.NextDouble(),
                    (float)random.NextDouble(), (float)random.NextDouble()));
            }
        }

        return vertices;
    }

    [Theory]
    [InlineData(false, 0u)]
    [InlineData(true, 0u)]
    [InlineData(false, 1u)]
    [InlineData(true, 1u)]
    public void DrawsIntoFewerAndMoreTargetsShareAMixedPass(bool blend, uint overRasterize)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        var (one, onePass) = Draw(join: false, whole: true, blend, overRasterize);
        var (apart, apartPasses) = Draw(join: false, whole: false, blend, overRasterize);
        var (joined, joinedPasses) = Draw(join: true, whole: false, blend, overRasterize);
        Output.WriteLine($"passes a frame: one {string.Join(' ', onePass)}, apart {string.Join(' ', apartPasses)}, joined {string.Join(' ', joinedPasses)}");
        Assert.All(onePass, static passes => Assert.Equal(1, passes));
        Assert.All(apartPasses, static passes => Assert.Equal(4, passes));
        Assert.All(joinedPasses[1..], static passes => Assert.Equal(1, passes));
        for (var target = 0; target < Targets; target++)
        {
            Assert.Equal(one[target], joined[target]);
            // Where sample 0 alone counts, it does not show where a pass ends.
            if (overRasterize == 0) Assert.Equal(one[target], apart[target]);
        }
    }
}
