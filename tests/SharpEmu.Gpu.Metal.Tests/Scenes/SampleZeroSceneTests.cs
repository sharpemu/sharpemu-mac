// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream ad3cecef7 (B2-3/B4-7, Horizon Zero Dawn Remastered): when PA_SC_AA_CONFIG declares more samples than the host
/// rasterizes (EQAA), a pixel program reading PERSP_SAMPLE barycentrics must see them at sample 0's programmed location
/// (PA_SC_AA_SAMPLE_LOCS, PixelSampleZero.Offset), not at the pixel centre. The shared engine hands the state to the
/// translator as ShaderCompileRequest.PixelSampleZeroState, which the Metal translator moves the sample-rate inputs with
/// (Gen5MslTranslator.SampleZero, fb68c2ad9). Committed as failing (f4e98c36f) before that translator change was merged;
/// passes on the device since.
/// </summary>
public sealed class SampleZeroSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 16;
    private const uint PerspectiveSample = 1u; // SPI_PS_INPUT_ENA.PERSP_SAMPLE_ENA

    // A red ramp across the target: red is 0 at the left edge and 1 at the right edge.
    private static SceneVertex[] RedRamp() =>
    [
        SceneVertex.At(-1, -1, 0.5f, 0, 0, 0), SceneVertex.At(1, -1, 0.5f, 1, 0, 0), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0),
        SceneVertex.At(-1, 1, 0.5f, 0, 0, 0), SceneVertex.At(1, -1, 0.5f, 1, 0, 0), SceneVertex.At(1, 1, 0.5f, 1, 0, 0),
    ];

    private byte[] Draw(bool declareFourSamples)
    {
        using var rig = CreateRig()!;
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.SpiPsInputEna] = PerspectiveSample;
        state.Context[Cx.SpiPsInputAddr] = PerspectiveSample;
        if (declareFourSamples)
        {
            // 4 samples declared, one rasterized; sample 0 sits a quarter pixel to the right (X = 4/16, Y = 0) in every quad position.
            state.Context[Cx.PaScAaConfig] = 2u | (2u << 4);
            foreach (var word in new[] { 0, 4, 8, 12 })
            {
                state.Context[0x2FEu + (uint)word] = 0x04;
            }
        }

        rig.Submit(rig.DrawMesh(new ScenePm4(), state, RedRamp()));
        Assert.Empty(rig.Fatals);
        return rig.ReadImage(target, Size, Size);
    }

    [Fact]
    public void WithoutDeclaredExtraSamplesSampleBarycentricsAreAtThePixelCentre()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var pixels = Draw(declareFourSamples: false);
        for (var x = 1; x < Size - 1; x += 3)
        {
            var expected = (x + 0.5f) / Size * 255f;
            Assert.InRange(pixels[((8 * (int)Size) + x) * 4], expected - 1.6f, expected + 1.6f);
        }
    }

    [Fact]
    public void WhenTheGuestDeclaresMoreSamplesThanAreRasterizedSampleBarycentricsAreAtSampleZero()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var pixels = Draw(declareFourSamples: true);
        var errors = new List<string>();
        for (var x = 1; x < Size - 1; x += 3)
        {
            var expected = (x + 0.75f) / Size * 255f;
            var red = pixels[((8 * (int)Size) + x) * 4];
            if (MathF.Abs(red - expected) > 1.6f)
            {
                errors.Add($"x={x}: red {red}, sample 0 gives {expected:F1}, the pixel centre {(x + 0.5f) / Size * 255f:F1}");
            }
        }

        Assert.True(errors.Count == 0, string.Join(" | ", errors));
    }

    // A checkerboard renderer's frames: sample 0 a quarter pixel to the left, then to the right. Taken with the draw, the
    // location gives the bits it gives as a constant of the program, and the second frame asks for no new library.
    [Fact]
    public void ALocationThatMovesEveryFrameDrawsTheSameBitsFromOneProgram()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();

        (byte[][] Frames, int[] Libraries) Draw(bool perDraw)
        {
            using var rig = CreateRig()!;
            rig.Host.SampleLocationsPerDraw = perDraw;
            var libraries = 0;
            rig.Host.BeforeLibraryCompile = () => Interlocked.Increment(ref libraries);
            var frames = new List<byte[]>();
            var counts = new List<int>();
            foreach (var location in new uint[] { 0x0C, 0x04, 0x0C, 0x04 })
            {
                var target = rig.ColorTarget(Size, Size);
                var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
                state.Context[Cx.SpiPsInputEna] = PerspectiveSample;
                state.Context[Cx.SpiPsInputAddr] = PerspectiveSample;
                state.Context[Cx.PaScAaConfig] = 1u | (1u << 4);
                foreach (var word in new[] { 0, 4, 8, 12 })
                {
                    state.Context[0x2FEu + (uint)word] = location;
                }

                var before = Volatile.Read(ref libraries);
                rig.Submit(rig.DrawMesh(new ScenePm4(), state, RedRamp()));
                Assert.Empty(rig.Fatals);
                frames.Add(rig.ReadImage(target, Size, Size));
                counts.Add(Volatile.Read(ref libraries) - before);
            }

            return ([.. frames], [.. counts]);
        }

        var constants = Draw(perDraw: false);
        var state = Draw(perDraw: true);
        Assert.Equal(constants.Frames, state.Frames);
        Assert.NotEqual(state.Frames[0], state.Frames[1]);
        Assert.Equal(state.Frames[0], state.Frames[2]);
        // The first frame makes the pair; the second one another pixel library where the location is a constant.
        Assert.Equal([constants.Libraries[0], 1, 0, 0], constants.Libraries);
        Assert.Equal([constants.Libraries[0], 0, 0, 0], state.Libraries);
    }
}
