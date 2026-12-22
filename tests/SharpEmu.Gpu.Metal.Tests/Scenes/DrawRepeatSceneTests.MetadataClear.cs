// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draw repeat beside a metadata clear quad: four strip vertices that cover clip space over a target with DCC, whose shaded
/// colour the full path drops (RenderExecutor.IsMetadataClearQuad). Only its count and positions tell it from the draw
/// before it, so a draw that may be one arms no repeat.
/// </summary>
public sealed partial class DrawRepeatSceneTests
{
    // A narrow strip at the left edge, then a quad over the whole target, under the same registers. The vertex program
    // fetches through its own V#s; its resource tables only name the position stream the metadata clear test reads.
    private (uint[] Image, Dictionary<string, long> Counters) RenderAQuadAfterAStrip(DrawRepeat.RepeatMode mode, bool dcc)
    {
        using var repeat = new RepeatMode(mode);
        using var rig = CreateRig()!;
        SceneVertex[] vertices =
        [
            SceneVertex.At(-1, -1, 0.5f, 0, 0, 0), SceneVertex.At(1, -1, 0.5f, 0, 0, 0),
            SceneVertex.At(-1, 1, 0.5f, 0, 0, 0), SceneVertex.At(1, 1, 0.5f, 0, 0, 0),
            SceneVertex.At(-1, -1, 0.5f, 0, 0, 0), SceneVertex.At(-0.75f, -1, 0.5f, 0, 0, 0),
            SceneVertex.At(-1, 0, 0.5f, 0, 0, 0), SceneVertex.At(-0.75f, 0, 0.5f, 0, 0, 0),
            SceneVertex.At(-1, 1, 0.5f, 0, 0, 0), SceneVertex.At(-0.75f, 1, 0.5f, 0, 0, 0),
        ];
        var mesh = rig.UploadMesh(vertices);
        var positions = mesh[0] | ((ulong)(mesh[1] & 0xFFFF) << 32);
        var buffers = rig.Memory.Upload<uint>(Descriptors.Buffer(positions, 16, (uint)vertices.Length, format: 74), 16);
        var attributes = rig.Memory.Upload<uint>([0u], 16);
        var indices = rig.Memory.Upload<ushort>([4, 5, 6, 7, 8, 9, 0, 1, 2, 3], 256);
        var target = rig.ColorTarget(Width, Width);
        // The vertex buffer table is in user data 8/9 and the attribute table in 10/11; semantic 0 is v20, three elements.
        var resources = new ushort[11];
        Array.Fill(resources, (ushort)0xFFFF);
        (resources[8], resources[10]) = (8, 10);
        var vertex = rig.RegisterShader(ScenePrograms.FetchVertex, [(3u << 16) | (20u << 8)], resources);
        var state = new SceneState(Width, Width).ColorTarget(0, target, Width, Width);
        if (dcc)
        {
            state.Context[Cx.CbColor0Info] |= 1u << 28; // DCC_ENABLE; the clear words are 0
        }

        state.Context[Cx.CbBlend0Control] = 1u | (5u << 8) | (1u << 30); // ONE, ONE_MINUS_SRC_ALPHA, ADD, enabled
        state.Uconfig[Uc.VgtPrimitiveType] = Prim.TriangleStrip;
        state.VertexShader(vertex, [.. mesh, (uint)buffers, (uint)(buffers >> 32), (uint)attributes, (uint)(attributes >> 32)]);
        state.PixelShader(rig.Program(ConstantColor), Colour(1, 0, 0));
        var pm4 = new ScenePm4();
        state.Emit(pm4);
        pm4.NumInstances(1);
        pm4.IndexType(0);
        pm4.DrawIndexed(indices, 10, 6);
        pm4.DrawIndexed(indices + 12, 4, 4);
        rig.Submit(pm4);
        var counters = TakeCounters($"mode={mode} dcc={dcc}");
        Assert.Empty(rig.Fatals);
        return (rig.ReadImage<uint>(target, Width, Width), counters);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AQuadAfterAStripIsDrawnUnlessItIsAMetadataClear(bool dcc)
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var (off, _) = RenderAQuadAfterAStrip(DrawRepeat.RepeatMode.Off, dcc);
        var (on, counters) = RenderAQuadAfterAStrip(DrawRepeat.RepeatMode.On, dcc);
        var (verified, _) = RenderAQuadAfterAStrip(DrawRepeat.RepeatMode.Verify, dcc);
        const uint row = 8 * Width;
        Assert.NotEqual(0u, off[row]);
        // The full path drops the covering quad over DCC and draws it otherwise.
        Assert.Equal(dcc ? 0u : off[row], off[row + 12]);
        Assert.Equal(off, on);
        Assert.Equal(off, verified);
        Assert.Equal(dcc ? 0 : 1, counters.GetValueOrDefault("repeated"));
        Assert.Equal(dcc ? 1 : 0, counters.GetValueOrDefault("arm_metadata_clear"));
    }
}
