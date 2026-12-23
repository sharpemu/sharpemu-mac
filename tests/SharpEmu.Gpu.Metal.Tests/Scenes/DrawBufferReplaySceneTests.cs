// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A draw that differs from the one before it in a stage's buffers or flattened table (MetalRenderHost.TryReplayDrawTables):
/// it replays with those bound again, and renders what the full path does (SHARPEMU_METAL_V2_DRAW_BUFFER_REPLAY=0).
/// </summary>
public sealed class DrawBufferReplaySceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 16;
    private const int Draws = 8;
    private readonly int _switch = LiveSwitches.DrawBufferReplay.Value;

    // MRT0 = the four words of record 1 of the V# in s[0:3], so the stride counts.
    private static readonly uint[] BufferColour =
    [
        0x7E020281,                // v_mov_b32_e32 v1, 1
        0xE0382000, 0x80000201,    // buffer_load_dwordx4 v[2:5], v1, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = the four words the table at s[4:5] holds (a scalar load materialized into the flattened resource table).
    private static readonly uint[] TableColour =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E040208, 0x7E060209,    // v_mov_b32_e32 v2, s8 ; v3, s9
        0x7E08020A, 0x7E0A020B,    // v_mov_b32_e32 v4, s10 ; v5, s11
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    private static readonly SceneVertex[] Quad =
    [
        SceneVertex.At(-1, -1, 0.5f, 1, 1, 1, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 1, 1), SceneVertex.At(-1, 1, 0.5f, 1, 1, 1, 1),
        SceneVertex.At(-1, 1, 0.5f, 1, 1, 1, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 1, 1), SceneVertex.At(1, 1, 0.5f, 1, 1, 1, 1),
    ];

    public void Dispose() => LiveSwitches.DrawBufferReplay.SetNow(_switch);

    private static float[] Colour(int draw) => [(draw + 1) / 16f, (draw * 3 % 8) / 8f, (draw * 5 % 8) / 8f, 1];

    private static bool EngineReplayOff => Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0";

    // Draws two-pixel stripes with one program, each with the user data given for it, and returns the target's rows.
    private float[] DrawStripes(SceneRig rig, ScenePm4 pm4, uint[] program, Func<int, uint[]> userData)
    {
        var target = rig.ColorTarget(Size, Size, 16, 0xFF);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size, format: 14, numberType: 7);
        var mesh = rig.UploadMesh(Quad);
        for (var draw = 0; draw < Draws; draw++)
        {
            state.ScreenScissor(draw * 2, 0, (draw * 2) + 2, (int)Size);
            state.VertexShader(rig.Program(ScenePrograms.FetchVertex), mesh);
            state.PixelShader(rig.Program(program), userData(draw));
            state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.DrawAuto((uint)Quad.Length);
        }

        rig.Submit(pm4);
        Output.WriteLine($"draws={rig.Host.ReplayCounts.Draws} rebound={rig.Host.DrawReplaysRebound} misses=" +
            string.Join(',', new[] { "unsealed", "serial", "scope", "stages", "images", "buffers", "epoch_moved", "not_in_place" }
                .Select(name => $"{name}:{rig.Host.ReplayCount(false, name)}")));
        Assert.Empty(rig.Fatals);
        return MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, Size, Size, 16)).ToArray();
    }

    private static void AssertStripe(float[] pixels, int draw, float[] expected) =>
        Assert.Equal(expected, pixels.AsSpan(((8 * (int)Size) + (draw * 2) + 1) * 4, 4).ToArray());

    // Each draw's V# has another address, and some another stride or no buffer at all. Draws 3 and 5 go back to the buffers of
    // draws 1 and 0, which only the draws before the last one bound; draw 4 repeats draw 3's.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DrawsWithBuffersOfTheirOwnReplay(bool rebind)
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        LiveSwitches.DrawBufferReplay.SetNow(rebind ? 1 : 0);
        uint[] strides = [16, 64, 32, 64, 64, 16, 16, 48];
        int[] sources = [0, 1, 2, 1, 1, 0, 6, 7];
        var buffers = new uint[Draws][];
        for (var draw = 0; draw < Draws; draw++)
        {
            var stride = strides[draw];
            var address = rig.Memory.Allocate(stride * 4, 256);
            rig.Memory.Write<float>(address + stride, Colour(draw));
            buffers[draw] = draw == 6 ? Descriptors.Buffer(0, 16, 0)
                : sources[draw] != draw ? buffers[sources[draw]]
                : Descriptors.Buffer(address, stride, 4);
        }

        var pixels = DrawStripes(rig, new ScenePm4(), BufferColour, draw => [.. buffers[draw], 0, 0, 0, 0]);
        for (var draw = 0; draw < Draws; draw++)
        {
            AssertStripe(pixels, draw, draw == 6 ? new float[4] : Colour(sources[draw]));
        }

        // Draw 0 has none before it, and draw 1 may find its target's first acquire in the way (epoch_moved).
        Assert.InRange(rig.Host.DrawReplaysRebound, rebind ? 5 : 0, rebind ? 6 : 0);
        Assert.InRange(rig.Host.ReplayCounts.Draws, rebind ? 6 : 1, rebind ? 7 : 1);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DrawsWithATableOfTheirOwnReplay(bool rebind)
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        LiveSwitches.DrawBufferReplay.SetNow(rebind ? 1 : 0);
        // Draws 3 and 5 go back to the tables of draws 1 and 0.
        int[] sources = [0, 1, 2, 1, 4, 0, 6, 7];
        var tables = sources.Select(source => rig.Memory.Upload<float>(Colour(source))).ToArray();
        var pixels = DrawStripes(rig, new ScenePm4(), TableColour,
            draw => [0, 0, 0, 0, Descriptors.Lo(tables[draw]), Descriptors.Hi(tables[draw])]);
        for (var draw = 0; draw < Draws; draw++)
        {
            AssertStripe(pixels, draw, Colour(sources[draw]));
        }

        Assert.InRange(rig.Host.DrawReplaysRebound, rebind ? 6 : 0, rebind ? 7 : 0);
    }

    // Draw 4's buffer lies under an image only the GPU holds: binding it writes the image back, which ends the pass the
    // sealed draw stood in. The replay is refused, and the draw reads the image's texels.
    [Fact]
    public void ABufferUnderAnImageTheGpuWroteRefusesTheReplay()
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        LiveSwitches.DrawBufferReplay.SetNow(1);
        var image = rig.ColorTarget(Size, Size, 16, 0);
        var pm4 = rig.DrawMesh(new ScenePm4(), new SceneState(Size, Size).ColorTarget(0, image, Size, Size, format: 14, numberType: 7), Quad);
        var buffers = Enumerable.Range(0, Draws).Select(draw =>
            rig.Memory.Upload<float>([0, 0, 0, 0, .. Colour(draw)])).ToArray();
        var pixels = DrawStripes(rig, pm4, BufferColour, draw => [.. Descriptors.Buffer(draw == 4 ? image : buffers[draw], 16, 2), 0, 0, 0, 0]);
        for (var draw = 0; draw < Draws; draw++)
        {
            AssertStripe(pixels, draw, draw == 4 ? [1, 1, 1, 1] : Colour(draw));
        }

        Assert.True(rig.Host.ReplayCount(false, "scope") + rig.Host.ReplayCount(false, "images") + rig.Host.ReplayCount(false, "serial") >= 1,
            "the written-back image did not refuse the replay");
        Assert.True(rig.Host.DrawReplaysRebound >= 3, "no other draw was replayed");
    }
}
