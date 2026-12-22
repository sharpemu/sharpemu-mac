// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// An indexed indirect draw whose record no GPU work can still write is issued with the record's counts
/// (SHARPEMU_DIRECT_FINAL_RECORDS, RenderRecorder.TakeFinalRecord), and renders what the indirect draw renders. A record
/// recorded GPU work still writes stays with the GPU.
/// </summary>
public sealed class FinalRecordSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 8;

    // Two quads of four vertices each: the left half (indices 0-5) and the right half (indices 6-11). A base vertex of 4
    // draws the right half from the left half's indices.
    private uint[] Draw(bool direct, uint[] record, bool writtenOnTheGpu, out long issuedDirect)
    {
        var previous = LiveSwitches.DirectFinalRecords.Value;
        LiveSwitches.DirectFinalRecords.SetNow(direct ? 1 : 0);
        try
        {
            using var rig = CreateRig()!;
            var mesh = rig.UploadMesh([
                SceneVertex.At(-1, -1, 0.5f, 0, 1, 0), SceneVertex.At(0, -1, 0.5f, 0, 1, 0),
                SceneVertex.At(-1, 1, 0.5f, 0, 1, 0), SceneVertex.At(0, 1, 0.5f, 0, 1, 0),
                SceneVertex.At(0, -1, 0.5f, 0, 1, 0), SceneVertex.At(1, -1, 0.5f, 0, 1, 0),
                SceneVertex.At(0, 1, 0.5f, 0, 1, 0), SceneVertex.At(1, 1, 0.5f, 0, 1, 0)]);
            var indices = rig.Memory.Upload<ushort>([0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7], 256);
            var arguments = rig.Memory.Upload<uint>(writtenOnTheGpu ? [0u, 0u, 0u, .. record[3..]] : record, 0x1000);
            var target = rig.ColorTarget(Size, Size);
            var pm4 = new ScenePm4();
            if (writtenOnTheGpu)
            {
                IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, arguments, record[0], record[1], record[2]);
            }

            new SceneState(Size, Size).ColorTarget(0, target, Size, Size)
                .VertexShader(rig.Program(ScenePrograms.FetchVertex), mesh)
                .PixelShader(rig.Program(ScenePrograms.InterpolatedColor)).Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                .Packet(ScenePm4.OpIndexBufferSize, 12u);
            pm4.DrawIndexIndirect(arguments);
            _ = rig.Host.TakeIndirectCounters();
            rig.Submit(pm4);
            var counters = rig.Host.TakeIndirectCounters();
            Output.WriteLine($"direct={direct} gpu-written={writtenOnTheGpu}: {counters}");
            issuedDirect = long.Parse(Regex.Match(counters, @"indirect_direct=(\d+)").Groups[1].Value);
            Assert.Empty(rig.Fatals);
            Assert.Equal(record, rig.Read<uint>(arguments, 5));
            return rig.ReadImage<uint>(target, Size, Size);
        }
        finally
        {
            LiveSwitches.DirectFinalRecords.SetNow(previous);
        }
    }

    private const uint Green = 0xFF00FF00;

    private static void AssertHalves(uint[] pixels, bool left, bool right)
    {
        for (var y = 0; y < Size; y++)
        {
            for (var x = 0; x < Size; x++)
            {
                var drawn = x < Size / 2 ? left : right;
                Assert.True(pixels[(y * (int)Size) + x] == Green == drawn, $"({x}, {y}) = 0x{pixels[(y * (int)Size) + x]:X8}, drawn={drawn}");
            }
        }
    }

    // {index count, instance count, first index, base vertex, first instance}
    [Theory]
    [InlineData(6u, 1u, 0u, 0u, true, false)]
    [InlineData(6u, 1u, 6u, 0u, false, true)]
    [InlineData(6u, 1u, 0u, 4u, false, true)]
    [InlineData(6u, 1u, 6u, 0xFFFFFFFCu, true, false)]
    [InlineData(12u, 1u, 0u, 0u, true, true)]
    [InlineData(6u, 0u, 0u, 0u, false, false)]
    [InlineData(0u, 1u, 0u, 0u, false, false)]
    public void ADrawWithAFinalRecordIsIssuedWithItsCountsAndRendersTheSame(uint count, uint instances, uint firstIndex,
        uint baseVertex, bool left, bool right)
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        uint[] record = [count, instances, firstIndex, baseVertex, 0];
        var direct = Draw(direct: true, record, writtenOnTheGpu: false, out var issued);
        var indirect = Draw(direct: false, record, writtenOnTheGpu: false, out var issuedWhenOff);
        Assert.Equal(1, issued);
        Assert.Equal(0, issuedWhenOff);
        Assert.Equal(indirect, direct);
        AssertHalves(direct, left, right);
    }

    [Fact]
    public void ARecordTheGpuStillWritesStaysIndirect()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var pixels = Draw(direct: true, [6, 1, 6, 0, 0], writtenOnTheGpu: true, out var issued);
        Assert.Equal(0, issued);
        AssertHalves(pixels, left: false, right: true);
    }

    // Reading HTile words a depth pass left stale commits the command buffer to generate them, under a draw that may be about
    // to repeat the open encoder's state: a record there is not final, and asking changes nothing.
    [Fact]
    public void ARecordInStaleHtileWordsIsNotFinal()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint side = 64;
        var depth = new DepthRig(rig, side, side, zFormat: 3);
        var sliceSize = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(side, side);
        var htile = rig.Memory.Allocate(sliceSize, 0x8000);
        var state = depth.State();
        state.Context[Cx.DbZInfo] |= 1u << 29;
        state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
        state.Context[0x01E] = (uint)(htile >> 40);
        state.Context[Cx.DbDepthClear] = SceneState.F(0.25f);
        depth.Draw(state.DepthControl(true, true, CompareFunc.Always), depth.Rect(0.5f, 1, 0, 0, 0, 0, 32, 32));
        rig.Submit(depth.Pm4);
        Assert.True(rig.Host.ImageCache.HasStaleHtile(htile, 20));
        var record = new byte[20];
        Assert.False(rig.Host.TryReadFinalIndirectRecord(htile, record));
        Assert.True(rig.Host.ImageCache.HasStaleHtile(htile, 20), "asking for the record generated the words");
        var plain = rig.Memory.Upload<uint>([6, 1, 0, 0, 0], 256);
        Assert.True(rig.Host.TryReadFinalIndirectRecord(plain, record));
        Assert.Equal(6u, BitConverter.ToUInt32(record));
        Assert.Empty(rig.Fatals);
    }
}
