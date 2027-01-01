// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The console colours a pixel by its sample 0, so the point a sample-0 input is read at lies inside the triangle. A title's
/// sample 0 may alternate from pixel to pixel while Metal has one sample pattern for all, so the host also colours pixels whose
/// sample 0 lies outside. Extrapolated to there, an input leaves the range its vertices give it: Ghost of Tsushima's ember
/// overlay multiplied its glow by a mask below zero, and the bloom made a teal light of the few negative pixels.
/// </summary>
public sealed class SampleZeroEdgeSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint PerspectiveSample = 1u; // SPI_PS_INPUT_ENA.PERSP_SAMPLE_ENA

    // In pixels, with the clip W. The mask is 100 at the first vertex and 0 along the opposite edge, which runs slantwise
    // through the pixels: beyond that edge it is negative.
    private static readonly (float X, float Y, float W)[] Vertices = [(1.2f, 32f, 1f), (36f, -20f, 2f), (58f, 88f, 1.5f)];

    // The screen-linear weight of a vertex at a point: negative beyond the edge opposite to it.
    private static float Weight(int vertex, float x, float y)
    {
        var (a, b, c) = (Vertices[vertex], Vertices[(vertex + 1) % 3], Vertices[(vertex + 2) % 3]);
        float Side(float px, float py) => ((c.X - b.X) * (py - b.Y)) - ((c.Y - b.Y) * (px - b.X));
        return Side(x, y) / Side(a.X, a.Y);
    }

    private static bool Inside(float x, float y) => Weight(0, x, y) > 0 && Weight(1, x, y) > 0 && Weight(2, x, y) > 0;

    private static float Mask(float x, float y)
    {
        var inverseW = 0f;
        for (var vertex = 0; vertex < 3; vertex++) inverseW += Weight(vertex, x, y) / Vertices[vertex].W;
        return 100f * Weight(0, x, y) / Vertices[0].W / inverseW;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnInputStaysInTheRangeOfItsVerticesWhereSampleZeroLiesOutsideTheTriangle(bool twoSampleDepth)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        // 32_FLOAT keeps the sign.
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size, format: 4, numberType: 7);
        state.Context[Cx.SpiPsInputEna] = PerspectiveSample;
        state.Context[Cx.SpiPsInputAddr] = PerspectiveSample;
        state.Context[Cx.PaScAaConfig] = 1u | (1u << 4);
        // Sample 0 is a quarter pixel to the left of the centre in even columns and to the right in odd ones.
        foreach (var (word, location) in new[] { (0u, 0x0Cu), (4u, 0x04u), (8u, 0x0Cu), (12u, 0x04u) })
        {
            state.Context[0x2FEu + word] = location;
        }

        if (twoSampleDepth)
        {
            state.DepthTarget(rig.Memory.Allocate(0x100000, 0x10000), Size, Size, zFormat: 3).DepthControl(true, false, CompareFunc.Always);
            state.Context[Cx.DbZInfo] |= 1u << 2;
        }

        var mesh = Vertices.Select((vertex, index) => new SceneVertex(((2f * vertex.X / Size) - 1f) * vertex.W,
            (1f - (2f * vertex.Y / Size)) * vertex.W, 0.5f * vertex.W, vertex.W, index == 0 ? 100f : 0f, 0, 0, 1)).ToArray();
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, mesh));
        Assert.Empty(rig.Fatals);
        var red = rig.ReadImage<float>(target, Size, Size);
        var errors = new List<string>();
        var (inside, outside) = (0, 0);
        for (var y = 0; y < Size; y++)
        {
            for (var x = 0; x < Size; x++)
            {
                var got = red[(y * (int)Size) + x];
                var (pointX, pointY) = (x + ((x & 1) == 0 ? 0.25f : 0.75f), y + 0.5f);
                var expected = Mask(pointX, pointY);
                if (!Inside(x + 0.5f, y + 0.5f))
                {
                    // Not covered at all, or by a host sample beside the centre.
                    if (got < -0.01f) errors.Add($"({x},{y}): {got} beside the edge");
                }
                else if (Inside(pointX, pointY))
                {
                    inside++;
                    if (MathF.Abs(got - expected) > 0.05f) errors.Add($"({x},{y}): {got}, sample 0 gives {expected}");
                }
                else
                {
                    outside++;
                    var centre = Mask(x + 0.5f, y + 0.5f);
                    if (got < MathF.Max(0f, MathF.Min(centre, expected)) - 0.05f || got > MathF.Max(centre, expected) + 0.05f)
                        errors.Add($"({x},{y}): {got}, sample 0 lies outside and gives {expected}, the centre {centre}");
                }
            }
        }

        Assert.True(inside > 1000 && outside > 8, $"inside={inside} outside={outside}");
        Assert.True(errors.Count == 0, string.Join('\n', errors.Take(24)));
    }
}
