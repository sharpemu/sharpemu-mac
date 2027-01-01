// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// An indexed indirect draw whose final record says nothing opens no render pass (RenderRecorder.OpensPassForNothing). Every
/// scene is drawn twice, with the records read on the CPU and with SHARPEMU_DIRECT_FINAL_RECORDS=0, where the GPU reads the
/// zero inside a pass of its own: what the guest can read afterwards is the same.
/// </summary>
public sealed class EmptyRecordSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 32;
    private const uint Red = 0xFF0000FF;
    private const uint Green = 0xFF00FF00;
    private const ulong Ready = 1UL << 63;

    private readonly int _direct = LiveSwitches.DirectFinalRecords.Value;

    public void Dispose() => LiveSwitches.DirectFinalRecords.SetNow(_direct);

    private delegate T Scene<T>(SceneRig rig);

    // The scene with the CPU reading the records, then with the GPU reading them, and the passes each took.
    private (T Direct, T Indirect, long DirectPasses, long IndirectPasses)? Both<T>(Scene<T> scene)
    {
        var results = new T[2];
        var passes = new long[2];
        for (var run = 0; run < 2; run++)
        {
            LiveSwitches.DirectFinalRecords.SetNow(run == 0 ? 1 : 0);
            using var rig = CreateRig();
            if (rig is null) return null;
            var before = ((IRenderHost)rig.Host).RenderPassSerial;
            results[run] = scene(rig);
            passes[run] = ((IRenderHost)rig.Host).RenderPassSerial - before;
            Assert.Empty(rig.Fatals);
        }

        Output.WriteLine($"passes direct={passes[0]} indirect={passes[1]}");
        return (results[0], results[1], passes[0], passes[1]);
    }

    // A quad drawn from its indices through a record {index count, instance count, first index, base vertex, first instance}.
    private static void DrawRecord(SceneRig rig, ScenePm4 pm4, SceneState state, SceneVertex[] quad, uint count, uint instances)
    {
        var indices = rig.Memory.Upload<ushort>([0, 1, 2, 3, 4, 5], 256);
        var record = rig.Memory.Upload<uint>([count, instances, 0, 0, 0], 256);
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(quad))
            .PixelShader(rig.Program(ScenePrograms.InterpolatedColor)).Emit(pm4);
        pm4.NumInstances(1);
        pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32)).Packet(ScenePm4.OpIndexBufferSize, 6u);
        pm4.DrawIndexIndirect(record);
    }

    private static SceneVertex[] Half(bool right, float r, float g) =>
        SceneDraws.Quad(0.5f, r, g, 0, 1, right ? 0f : -1f, -1f, right ? 1f : 0f, 1f);

    private static uint At(uint[] pixels, uint x) => pixels[(Size / 2 * Size) + x];

    // Draws into two targets in turn, an empty one between them each time: the drawn ones land where they belong, whatever
    // the recorder kept of the targets of the draw it left out.
    [Theory]
    [InlineData(6u, 0u)]
    [InlineData(0u, 1u)]
    public void AnEmptyDrawOpensNoPassAndTheDrawsAroundItLand(uint count, uint instances)
    {
        if (Both(rig =>
        {
            var targets = new[] { rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size) };
            SceneState On(int target) => new SceneState(Size, Size).ColorTarget(0, targets[target], Size, Size);
            var pm4 = new ScenePm4();
            DrawRecord(rig, pm4, On(0), Half(right: false, 1, 0), 6, 1);
            DrawRecord(rig, pm4, On(2), Half(right: false, 1, 0), count, instances);
            DrawRecord(rig, pm4, On(1), Half(right: false, 0, 1), 6, 1);
            DrawRecord(rig, pm4, On(2), Half(right: true, 1, 0), count, instances);
            DrawRecord(rig, pm4, On(0), Half(right: true, 0, 1), 6, 1);
            rig.Submit(pm4);
            return targets.Select(target => rig.ReadImage<uint>(target, Size, Size)).ToArray();
        }) is not { } both) return;

        for (var target = 0; target < 3; target++) Assert.Equal(both.Indirect[target], both.Direct[target]);
        Assert.Equal((Red, Green), (At(both.Direct[0], Size / 4), At(both.Direct[0], Size * 3 / 4)));
        Assert.Equal((Green, 0u), (At(both.Direct[1], Size / 4), At(both.Direct[1], Size * 3 / 4)));
        Assert.All(both.Direct[2], pixel => Assert.Equal(0u, pixel));
        Assert.Equal((3, 5), (both.DirectPasses, both.IndirectPasses));
    }

    // Inside the pass its neighbours draw into, an empty draw changes nothing: one pass either way.
    [Fact]
    public void AnEmptyDrawBetweenDrawsIntoTheSameTargetKeepsTheirPass()
    {
        if (Both(rig =>
        {
            var target = rig.ColorTarget(Size, Size);
            var pm4 = new ScenePm4();
            SceneState State() => new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            DrawRecord(rig, pm4, State(), Half(right: false, 1, 0), 6, 1);
            DrawRecord(rig, pm4, State(), Half(right: true, 1, 0), 6, 0);
            DrawRecord(rig, pm4, State(), Half(right: true, 0, 1), 6, 1);
            rig.Submit(pm4);
            return rig.ReadImage<uint>(target, Size, Size);
        }) is not { } both) return;

        Assert.Equal(both.Indirect, both.Direct);
        Assert.Equal((Red, Green), (At(both.Direct, Size / 4), At(both.Direct, Size * 3 / 4)));
        Assert.Equal(1, both.DirectPasses);
    }

    // One-sample colour over four-sample depth: the empty draw copies no colour target into temporaries and back.
    [Fact]
    public void AnEmptyDrawTakesNoMixedSampleTemporaries()
    {
        if (Both(rig =>
        {
            rig.Host.MixedColorTemporaries = true;
            var color = rig.ColorTarget(Size, Size);
            var other = rig.ColorTarget(Size, Size);
            var depth = rig.Memory.Allocate(0x100000, 0x10000);
            SceneState Mixed()
            {
                var state = new SceneState(Size, Size).ColorTarget(0, color, Size, Size).DepthTarget(depth, Size, Size, zFormat: 3)
                    .DepthControl(true, true, CompareFunc.Always);
                state.Context[Cx.DbZInfo] |= 2u << 2;
                state.Context[Cx.PaScAaConfig] = 2u | (2u << 4);
                return state;
            }

            var pm4 = new ScenePm4();
            DrawRecord(rig, pm4, Mixed(), Half(right: false, 1, 0), 6, 1);
            for (var round = 0; round < 3; round++)
            {
                DrawRecord(rig, pm4, new SceneState(Size, Size).ColorTarget(0, other, Size, Size), Half(right: false, 0, 1), 6, 1);
                DrawRecord(rig, pm4, Mixed(), Half(right: true, 0, 1), 6, 0);
            }

            rig.Submit(pm4);
            return (Pixels: rig.ReadImage<uint>(color, Size, Size), Mixed: rig.Host.TakeMixedColorPasses());
        }) is not { } both) return;

        Assert.Equal(both.Indirect.Pixels, both.Direct.Pixels);
        Assert.Equal((Red, 0u), (At(both.Direct.Pixels, Size / 4), At(both.Direct.Pixels, Size * 3 / 4)));
        Assert.Equal((1, 4), (both.Direct.Mixed, both.Indirect.Mixed));
    }

    // Queries around an empty draw: alone between its dumps it counts nothing, and it leaves the counts of its neighbours.
    [Fact]
    public void AnEmptyDrawCountsNoSamplesInAnOcclusionQuery()
    {
        if (Both(rig =>
        {
            rig.Host.NativeOcclusionEnabled = true;
            var drawn = rig.ColorTarget(Size, Size);
            var empty = rig.ColorTarget(Size, Size);
            var queries = Enumerable.Range(0, 3).Select(_ => rig.Memory.Allocate(256, 64)).ToArray();
            SceneState On(ulong target)
            {
                var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
                state.Context[Cx.DbCountControl] = 1u << 8;
                return state;
            }

            var pm4 = new ScenePm4();
            void Dump(ulong address) => pm4.EventWithAddress(ScenePm4.EventPixelPipeStatDump, 1, address);
            Dump(queries[0]);
            DrawRecord(rig, pm4, On(drawn), Half(right: false, 1, 0), 6, 1);
            Dump(queries[0] + 8);
            Dump(queries[1]);
            DrawRecord(rig, pm4, On(empty), Half(right: false, 1, 0), 6, 0);
            Dump(queries[1] + 8);
            Dump(queries[2]);
            DrawRecord(rig, pm4, On(empty), Half(right: false, 1, 0), 6, 0);
            DrawRecord(rig, pm4, On(drawn), SceneDraws.Quad(0.5f, 0, 1, 0), 6, 1);
            Dump(queries[2] + 8);
            rig.Submit(pm4);
            return queries.Select(query =>
            {
                var words = rig.Read<ulong>(query, 32);
                Assert.All(words, word => Assert.Equal(Ready, word & Ready));
                return Enumerable.Range(0, 16).Aggregate(0UL, (sum, block) =>
                    sum + (words[(block * 2) + 1] & ~Ready) - (words[block * 2] & ~Ready));
            }).ToArray();
        }) is not { } both) return;

        Assert.Equal([(ulong)Size * Size / 2, 0, (ulong)Size * Size], both.Direct);
        Assert.Equal(both.Indirect, both.Direct);
        Assert.True(both.DirectPasses < both.IndirectPasses);
    }

    // A clear the draw's acquisition finds is not lost with its pass: the tile mask's, the HTILE's and the depth clear the
    // registers ask for. The last two are load actions, so their pass opens.
    [Fact]
    public void AnEmptyDrawStillLandsTheFastClearItsTargetWaitedFor()
    {
        const uint side = 128;
        const uint clearWord = 0xFF804020;
        if (Both(rig =>
        {
            var target = rig.Memory.Allocate(0x10000, 0x10000);
            rig.Memory.Write(target, Enumerable.Repeat((byte)0x55, 0x10000).ToArray());
            var mask = rig.Memory.Allocate(0x1000, 0x1000);
            var state = new SceneState(side, side).ColorTarget(0, target, side, side, tileMode: 27);
            state.Context[Cx.CbColor0Info] |= 1u << 13;
            state.Context[Cx.CbColor0Cmask] = (uint)(mask >> 8);
            state.Context[Cx.CbColor0CmaskBaseExt] = (uint)(mask >> 40);
            state.Context[Cx.CbColor0ClearWord0] = clearWord;
            var pm4 = new ScenePm4();
            DrawRecord(rig, pm4, state, SceneDraws.Quad(0.5f, 1, 0, 0), 6, 0);
            rig.Submit(pm4);
            return rig.Read<uint>(target, 0x10000 / 4);
        }) is not { } both) return;

        Assert.All(both.Direct, texel => Assert.Equal(clearWord, texel));
        Assert.Equal(both.Indirect, both.Direct);
    }

    [Fact]
    public void AnEmptyDrawKeepsTheDepthClearOfItsRegisters()
    {
        if (Both(rig =>
        {
            var depth = new DepthRig(rig, Size, Size, 3);
            depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(0.25f, 0, 0, 0));
            var clear = depth.State().DepthControl(true, true, CompareFunc.Always);
            clear.Context[Cx.DbRenderControl] = 1;
            clear.Context[Cx.DbDepthClear] = SceneState.F(1f);
            var pm4 = depth.Pm4;
            // Another target between them, so that the clear cannot meet an open pass on its own attachments.
            DrawRecord(rig, pm4, new SceneState(Size, Size).ColorTarget(0, rig.ColorTarget(Size, Size), Size, Size),
                Half(right: false, 0, 1), 6, 1);
            DrawRecord(rig, pm4, clear, SceneDraws.Quad(0.5f, 1, 0, 0), 6, 0);
            depth.Draw(depth.State().DepthControl(true, false, CompareFunc.Less), depth.Full(0.75f, 1, 0, 0));
            rig.Submit(pm4);
            return rig.ReadImage<uint>(depth.Color, Size, Size);
        }) is not { } both) return;

        Assert.Equal(both.Indirect, both.Direct);
        Assert.Equal(Red, At(both.Direct, Size / 2));
    }

    [Fact]
    public void AnEmptyDrawLeavesTheSurfaceItsHtileClears()
    {
        const uint side = 64;
        const float masked = 0.875f;
        const int floats = 0x100000 / 4;
        if (Both(rig =>
        {
            var depth = new DepthRig(rig, side, side, zFormat: 3);
            rig.Memory.Write<float>(depth.Depth, Enumerable.Repeat(0.5f, floats).ToArray());
            var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(side, side);
            var htile = rig.Memory.Allocate(sliceSize, 0x8000);
            rig.Memory.Write<uint>(htile, Enumerable.Repeat(0xDEADBEEFu, (int)(sliceSize / 4)).ToArray());
            rig.Host.NoteMaskedHtileDepthClear(htile, sliceSize, masked);
            var state = depth.State().DepthControl(true, false, CompareFunc.Always);
            state.Context[Cx.DbZInfo] |= 1u << 29;
            state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
            state.Context[0x01E] = (uint)(htile >> 40);
            state.Context[Cx.DbDepthClear] = SceneState.F(masked);
            DrawRecord(rig, depth.Pm4, state, SceneDraws.Quad(0.75f, 1, 0, 0), 6, 0);
            rig.Submit(depth.Pm4);
            return rig.Read<float>(depth.Depth, floats);
        }) is not { } both) return;

        Assert.Equal((int)(side * side), both.Direct.Count(value => value == masked));
        Assert.Equal(both.Indirect, both.Direct);
        Assert.Equal(both.IndirectPasses, both.DirectPasses);
    }
}
