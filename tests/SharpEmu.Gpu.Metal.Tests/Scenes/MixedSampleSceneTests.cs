// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// One-sample colour drawn against four-sample depth (EQAA; upstream #1222 Horizon Zero Dawn Remastered): the pass
/// rasterises at four samples, a colour pixel is written when any of its samples is covered and passes, and depth keeps
/// every sample (upstream's MixedSampleColorResolver contract, MetalRenderHost.MixedSampleColor.cs). The opposite
/// mix (more colour samples than depth) is refused loudly by the shared recorder on every host.
/// </summary>
public sealed class MixedSampleSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const uint Black = 0xFF000000;
    private const uint Red = 0xFF0000FF;
    private const uint Green = 0xFF00FF00;
    // Pass 2's target is never cleared: a pixel it does not write keeps the zeroed allocation.
    private const uint Untouched = 0;
    // The coverage row and the depth column; edges cut them at 0.2 and 0.6 of a pixel.
    private const int Row = 6;
    private const int Column = 12;
    private const int DepthRowsFrom = Row + 4;

    private static SceneVertex[] Rect(float z, float r, float g, float b, float x0, float y0, float x1, float y1) =>
        SceneDraws.Quad(z, r, g, b, 1f, -1f + (2f * x0 / Size), 1f - (2f * y1 / Size), -1f + (2f * x1 / Size), 1f - (2f * y0 / Size));

    private static SceneState State(ulong color, ulong depth, uint depthSamplesLog2, uint colorSamplesLog2 = 0, uint colorTile = 0)
    {
        var state = new SceneState(Size, Size)
            .ColorTarget(0, color, Size, Size, tileMode: colorTile, samplesLog2: colorSamplesLog2)
            .DepthTarget(depth, Size, Size, zFormat: 3);
        state.Context[Cx.DbZInfo] |= depthSamplesLog2 << 2;
        var raster = Math.Max(depthSamplesLog2, colorSamplesLog2);
        state.Context[Cx.PaScAaConfig] = raster | (raster << 4);
        return state;
    }

    private (uint[] First, uint[] Second, long ColorPasses, long DepthPasses) Run(bool temporaries)
    {
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = temporaries;
        var first = rig.ColorTarget(Size, Size);
        var second = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var pm4 = new ScenePm4();
        // Pass 1: background depth 0.9 everywhere, then two red quads at 0.5 writing depth:
        //   a full-width band ending 0.2 into row Row: only the samples above 0.2 of that row are covered;
        //   a band below whose right edge ends 0.6 into column Column: that column's left samples are covered, its
        //   centre too, its right samples not.
        rig.DrawMesh(pm4, State(first, depth, 2).DepthControl(true, true, CompareFunc.Always), Rect(0.9f, 0, 0, 0, 0, 0, Size, Size));
        rig.DrawMesh(pm4, State(first, depth, 2).DepthControl(true, true, CompareFunc.Less), Rect(0.5f, 1, 0, 0, 0, 0, Size, Row + 0.2f));
        rig.DrawMesh(pm4, State(first, depth, 2).DepthControl(true, true, CompareFunc.Less),
            Rect(0.5f, 1, 0, 0, 0, DepthRowsFrom, Column + 0.6f, Size));
        // Pass 2 (another colour target, the same depth): a green full-screen quad at 0.75 tested LESS, no depth write.
        // It shows per sample what depth pass 1 left.
        rig.DrawMesh(pm4, State(second, depth, 2).DepthControl(true, false, CompareFunc.Less), Rect(0.75f, 0, 1, 0, 0, 0, Size, Size));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        return (rig.ReadImage<uint>(first, Size, Size), rig.ReadImage<uint>(second, Size, Size),
            rig.Host.TakeMixedColorPasses(), rig.Host.TakeMixedDepthPasses());
    }

    private static void Expect(List<string> errors, uint[] image, string name, Func<int, int, uint> expected)
    {
        for (var y = 0; y < Size; y++)
        {
            for (var x = 0; x < Size; x++)
            {
                var got = image[(y * Size) + x];
                var want = expected(x, y);
                if (got != want && errors.Count < 24)
                {
                    errors.Add($"{name} ({x},{y}): got {SceneDraws.Hex(got)} want {SceneDraws.Hex(want)}");
                }
            }
        }
    }

    // Metal's standard four-sample pattern, (0.375, 0.125) (0.875, 0.375) (0.125, 0.625) (0.625, 0.875): row Row has one
    // sample above 0.2, column Column two left of 0.6.
    [Fact]
    public void OneSampleColourOverFourSampleDepthWritesEveryCoveredPixelAndKeepsDepthPerSample()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        var (first, second, colorPasses, depthPasses) = Run(temporaries: true);
        var errors = new List<string>();
        Expect(errors, first, "pass 1", (x, y) =>
            y <= Row || (y >= DepthRowsFrom && x <= Column) ? Red : Black);
        // Pass 2 passes where any sample still holds the background: row Row's lower samples, column Column's right ones.
        Expect(errors, second, "pass 2", (x, y) =>
            y < Row || (y >= DepthRowsFrom && x < Column) ? Untouched : Green);
        Assert.True(errors.Count == 0, string.Join('\n', errors));
        Assert.True(colorPasses >= 2, $"colour temporaries passes={colorPasses}");
        Assert.Equal(0, depthPasses);
    }

    // SHARPEMU_METAL_V2_MIXED_TEMPORARIES=0: the one-sample depth proxy tests each pixel at its centre and writes that
    // depth to every sample: row Row stays unwritten and column Column is hidden from pass 2.
    [Fact]
    public void TheDepthProxyTestsPixelCentresOnly()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        var (first, second, colorPasses, depthPasses) = Run(temporaries: false);
        var errors = new List<string>();
        Expect(errors, first, "pass 1", (x, y) => y < Row || (y >= DepthRowsFrom && x <= Column) ? Red : Black);
        Expect(errors, second, "pass 2", (x, y) => y < Row || (y >= DepthRowsFrom && x <= Column) ? Untouched : Green);
        Assert.True(errors.Count == 0, string.Join('\n', errors));
        Assert.Equal(0, colorPasses);
        Assert.True(depthPasses >= 2, $"depth proxy passes={depthPasses}");
    }

    // Upstream refuses this mix too (RenderRecorder.AcquireAttachments): no host draws colour with more samples than depth.
    [Fact]
    public void FourSampleColourOverOneSampleDepthIsRefusedLoudly()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var color = rig.Memory.Allocate(Size * Size * 4 * 4 + 0x20000, 0x10000);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, State(color, depth, 0, colorSamplesLog2: 2, colorTile: 27).DepthControl(true, true, CompareFunc.Always),
            Rect(0.5f, 1, 0, 0, 0, 0, Size, Size));
        Assert.ThrowsAny<Exception>(() => rig.Submit(pm4));
        Assert.Contains(rig.Fatals, message => message.Contains("Mixed color and depth sample counts are not supported: color=4 depth=1"));
    }
}
