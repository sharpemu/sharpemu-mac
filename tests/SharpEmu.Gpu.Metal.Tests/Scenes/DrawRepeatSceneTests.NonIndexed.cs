// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Draws without an index buffer (SHARPEMU_DRAW_DELTA_NON_INDEXED): direct ones, and indirect ones whose counts are read on the
// CPU (a primitive shader run as a mesh pipeline, its record final) or by the GPU. Repeated and drawn as deltas they render what
// the full path does.
// Every scene is drawn with the switch at 0, on and verify.
public sealed partial class DrawRepeatSceneTests
{
    // The scenes' programs read through pointers, so a delta of theirs needs that switch on.
    private sealed class NonIndexedMode : IDisposable
    {
        private readonly int _saved = LiveSwitches.DrawDeltaNonIndexed.Value;
        private readonly int _savedPointers = LiveSwitches.DrawReplayPointerReads.Value;

        public NonIndexedMode(int mode)
        {
            LiveSwitches.DrawDeltaNonIndexed.SetNow(mode);
            LiveSwitches.DrawReplayPointerReads.SetNow(1);
        }

        public void Dispose()
        {
            LiveSwitches.DrawDeltaNonIndexed.SetNow(_saved);
            LiveSwitches.DrawReplayPointerReads.SetNow(_savedPointers);
        }
    }

    private static uint[] PointerMeshPosition => [.. DsDrawCostBenchTests.PrimitiveShaderHead, .. PointerPosition];

    private const uint StripeVertices = 6;

    // The vertices of stripe n in ListPositions begin here.
    private static uint FirstVertex(int stripe) => (uint)stripe * StripeVertices;

    // The switch at 0, on and verify: the same image. The counters of the last two.
    private (Dictionary<string, long> On, Dictionary<string, long> Verify) CompareNonIndexed(bool ownMemory, Action<SceneRig, StripeMesh> draw)
    {
        PointerRun Render(int mode)
        {
            using var nonIndexed = new NonIndexedMode(mode);
            return RenderPointers(1, deltas: true, ownMemory, draw);
        }

        var (off, on, verify) = (Render(0), Render(1), Render(2));
        Assert.Equal(off.Image, on.Image);
        Assert.Equal(off.Image, verify.Image);
        foreach (var run in (PointerRun[])[off, verify])
        {
            Assert.Equal(0, run.Counters["deltas_non_indexed"]);
            Assert.Equal(0, run.Counters["deltas_empty"]);
            Assert.Equal(0, run.Counters["repeated"]);
        }

        return (on.Counters, verify.Counters);
    }

    // The registers of a draw of the stripes' positions, through a pointer in the user data.
    private static void PositionRegisters(SceneRig rig, StripeMesh mesh, ScenePm4 pm4, bool primitiveShader, ulong positions, float[] colour)
    {
        if (primitiveShader) mesh.DrawPrimitiveShaders();
        mesh.Programs(pm4, rig.Program(primitiveShader ? PointerMeshPosition : PointerPosition), Pointer(positions), ConstantColor,
            [.. colour.Select(SceneState.F)]);
    }

    private static void MoveUserData(ScenePm4 pm4, ulong positions, float[] colour)
    {
        pm4.Shader(Sh.UserDataGs0, Pointer(positions));
        pm4.Shader(Sh.UserDataPs0, [.. colour.Select(SceneState.F)]);
    }

    // Direct draws: each stripe's vertices are behind a pointer of its own.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DirectDrawsWithoutAnIndexBufferAreDrawnAsDeltas(bool primitiveShader)
    {
        if (SkipsPointerScenes()) return;
        var (on, verify) = CompareNonIndexed(ownMemory: false, (rig, mesh) =>
        {
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    var own = positions + (FirstVertex(stripe) * 16ul);
                    var colour = DeltaColour((frame * Stripes) + stripe);
                    if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader, own, colour);
                    else MoveUserData(pm4, own, colour);
                    // The last one draws the first of its two triangles alone.
                    pm4.DrawAuto(stripe == Stripes - 1 ? 3 : StripeVertices);
                }

                rig.Submit(pm4);
                for (var stripe = 0; stripe < Stripes - 1; stripe++)
                {
                    Assert.Equal(DeltaColour((frame * Stripes) + stripe), mesh.Pixel(stripe * 2));
                }
            }
        });
        const int following = DeltaFrames * (Stripes - 1);
        Assert.InRange(on["deltas_non_indexed"], following - DeltaFrames, following);
        Assert.InRange(verify["delta_verified"], following - DeltaFrames, following);
    }

    // Each stripe is an indirect draw whose record names it, or names nothing: an empty draw lies between two that draw, two of
    // them in a row, and one ends the frame. The host reads the record of a mesh pipeline on the CPU; a plain pipeline's stays
    // with the GPU, the empty ones too.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void IndirectDrawsTakeTheCountsOfTheirOwnRecords(bool primitiveShader)
    {
        if (SkipsPointerScenes()) return;
        int[] empty = [3, 4, 7];
        var (on, verify) = CompareNonIndexed(ownMemory: false, (rig, mesh) =>
        {
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    var colour = DeltaColour((frame * Stripes) + stripe);
                    if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader, positions, colour);
                    else MoveUserData(pm4, positions, colour);
                    // An empty record says so by its vertices or by its instances.
                    uint[] record = !empty.Contains(stripe) ? [StripeVertices, 1, FirstVertex(stripe), 0]
                        : stripe % 2 == 0 ? [0, 1, FirstVertex(stripe), 0] : [StripeVertices, 0, FirstVertex(stripe), 0];
                    pm4.DrawIndirect(rig.Memory.Upload<uint>(record, 16));
                }

                rig.Submit(pm4);
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    // A stripe no draw of any frame covers keeps the target's first bytes.
                    if (!empty.Contains(stripe)) Assert.Equal(DeltaColour((frame * Stripes) + stripe), mesh.Pixel(stripe * 2));
                }
            }
        });
        if (!primitiveShader)
        {
            const int following = DeltaFrames * (Stripes - 1);
            Assert.InRange(on["deltas_gpu_counts"], following - DeltaFrames, following);
            Assert.Equal(on["deltas_gpu_counts"], on["deltas_non_indexed"]);
            Assert.InRange(verify["delta_verified"], following - DeltaFrames, following);
            return;
        }

        // The first draw of a frame seals; an empty one leaves it to the draw after it.
        const int drawn = DeltaFrames * 4;
        Assert.InRange(on["deltas_non_indexed"], drawn - DeltaFrames, drawn);
        Assert.Equal(0, on["deltas_gpu_counts"]);
        Assert.Equal(DeltaFrames * 3, on["deltas_empty"]);
        // Under verify an empty draw takes its full path, which leaves the draw after it nothing to be compared with.
        Assert.InRange(verify["delta_verified"], DeltaFrames * 2, DeltaFrames * 3);
    }

    // One record for every draw, written by the command processor between two of them: the counts the second is drawn with are
    // not those the sealed draw had. The last is written by the GPU, and its draw may not be drawn from what memory holds.
    [Fact]
    public void ARecordThatChangesBetweenTwoDrawsIsReadForEach()
    {
        if (SkipsPointerScenes()) return;
        CompareNonIndexed(ownMemory: false, static (rig, mesh) =>
        {
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            var record = rig.Memory.Upload<uint>([StripeVertices, 1, 0, 0], 256);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe == Stripes - 1)
                {
                    IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, StripeVertices, 1, FirstVertex(stripe));
                }
                else if (stripe != 0)
                {
                    pm4.Packet(ScenePm4.OpWriteData, 5u << 8, (uint)record, (uint)(record >> 32), StripeVertices, 1, FirstVertex(stripe), 0);
                }

                PositionRegisters(rig, mesh, pm4, primitiveShader: true, positions, DeltaColour(stripe));
                pm4.DrawIndirect(record);
            }

            rig.Submit(pm4);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
    }

    // The guest's own CPU rewrites a record while the sealed draw waits for the draw it is of: right before the host is asked
    // whether the sealed draw stands, after which the record is read.
    [Fact]
    public void ARecordTheCpuRewritesBeforeItsDrawIsReadAsItIsThen()
    {
        if (SkipsPointerScenes()) return;
        using var nonIndexed = new NonIndexedMode(1);
        using var modes = new DeltaModes(DrawDelta.DeltaMode.On);
        using var rig = CreateRig()!;
        var mesh = new StripeMesh(rig);
        var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
        var records = Enumerable.Range(0, 3).Select(_ => rig.Memory.Upload<uint>([StripeVertices, 1, 0, 0], 256)).ToArray();
        var asked = false;
        rig.Host.DrawRepeatProbe = () =>
        {
            if (asked) return;
            asked = true;
            rig.Memory.Write<uint>(records[1], [StripeVertices, 1, FirstVertex(1), 0]);
            rig.Memory.Write<uint>(records[2], [StripeVertices, 1, FirstVertex(2), 0]);
        };
        var pm4 = new ScenePm4();
        PositionRegisters(rig, mesh, pm4, primitiveShader: true, positions, DeltaColour(0));
        pm4.DrawIndirect(records[0]);
        for (var stripe = 1; stripe < 3; stripe++)
        {
            MoveUserData(pm4, positions, DeltaColour(stripe));
            pm4.DrawIndirect(records[stripe]);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.True(asked);
        Assert.InRange(TakeCounters("rewritten")["deltas_non_indexed"], 1, 2);
        for (var stripe = 0; stripe < 3; stripe++)
        {
            Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
        }
    }

    // GPU work of the command buffer still writes some of the records when their draws come: those stay with the GPU, among draws
    // whose records the CPU reads and empty ones of both. With launches written outside the pass such a draw takes the full path.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordTheGpuStillWritesIsLeftToTheGpu(bool launchesInPass)
    {
        if (SkipsPointerScenes()) return;
        int[] onTheGpu = [2, 3, 5, 6];
        const int empty = 5;
        var (on, verify) = CompareNonIndexed(ownMemory: false, (rig, mesh) =>
        {
            rig.Host.LaunchesInPass = launchesInPass;
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            var records = Enumerable.Range(0, Stripes).Select(stripe => rig.Memory.Upload<uint>(
                onTheGpu.Contains(stripe) ? [0, 0, 0, 0] : [StripeVertices, 1, FirstVertex(stripe), 0], 256)).ToArray();
            var pm4 = new ScenePm4();
            foreach (var stripe in onTheGpu)
            {
                IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[stripe], stripe == empty ? 0 : StripeVertices, 1, FirstVertex(stripe));
            }

            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader: true, positions, DeltaColour(stripe));
                else MoveUserData(pm4, positions, DeltaColour(stripe));
                pm4.DrawIndirect(records[stripe]);
            }

            rig.Submit(pm4);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe != empty) Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
                else Assert.NotEqual(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
        if (launchesInPass)
        {
            Assert.InRange(on["deltas_non_indexed"], Stripes - 2, Stripes - 1);
            Assert.Equal(onTheGpu.Length, on["deltas_gpu_counts"]);
            Assert.InRange(verify["delta_verified"], Stripes - 2, Stripes - 1);
        }
        else
        {
            Assert.Equal(0, on["deltas_gpu_counts"]);
            Assert.InRange(on["delta_record_pending"], 1, onTheGpu.Length);
        }
    }

    // Records the CPU wrote. With launches written outside the pass a delta of a plain pipeline reads them on the CPU, while its full
    // path leaves them to the GPU: verify compares the record's words with the delta's counts, and none is missed for it.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void VerifyComparesACpuWrittenRecordWhoeverReadsIt(bool launchesInPass, bool primitiveShader)
    {
        if (SkipsPointerScenes()) return;
        var (on, verify) = CompareNonIndexed(ownMemory: false, (rig, mesh) =>
        {
            rig.Host.LaunchesInPass = launchesInPass;
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader, positions, DeltaColour(stripe));
                else MoveUserData(pm4, positions, DeltaColour(stripe));
                pm4.DrawIndirect(rig.Memory.Upload<uint>([StripeVertices, 1, FirstVertex(stripe), 0], 256));
            }

            rig.Submit(pm4);
            for (var stripe = 0; stripe < Stripes; stripe++) Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
        });
        Assert.InRange(on["deltas_non_indexed"], Stripes - 2, Stripes - 1);
        Assert.Equal(launchesInPass && !primitiveShader ? on["deltas_non_indexed"] : 0, on["deltas_gpu_counts"]);
        // The first follows the draw that acquired the target, whose seal the host's replay refuses.
        Assert.InRange(verify["delta_verified"], Stripes - 2, Stripes - 1);
        Assert.Equal(Stripes - 1, verify["delta_verified"] + verify["delta_verify_missed"]);
    }

    // The record's word a delta reads is another one by the time its full path is compared: that is still a difference.
    [Fact]
    public void VerifyStopsAtARecordThatHoldsOtherCounts()
    {
        if (SkipsPointerScenes()) return;
        using var nonIndexed = new NonIndexedMode(2);
        using var modes = new DeltaModes(DrawDelta.DeltaMode.On);
        using var rig = CreateRig()!;
        rig.Host.LaunchesInPass = false;
        var mesh = new StripeMesh(rig);
        var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
        var records = Enumerable.Range(0, 4).Select(stripe => rig.Memory.Upload<uint>([StripeVertices, 1, FirstVertex(stripe), 0], 256)).ToArray();
        var checks = 0;
        rig.Host.DrawDeltaProbe = () => checks++;
        rig.Host.PreparationProbe = () =>
        {
            // After the third draw was described as a delta, before its full path binds.
            if (checks == 2) rig.Memory.Write<uint>(records[2], [3u]);
        };
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < records.Length; stripe++)
        {
            if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader: false, positions, DeltaColour(stripe));
            else MoveUserData(pm4, positions, DeltaColour(stripe));
            pm4.DrawIndirect(records[stripe]);
        }

        try
        {
            rig.Submit(pm4);
        }
        catch (Exception) when (rig.Fatals.Count != 0)
        {
            // The fatal ends the submission.
        }

        var fatal = Assert.Single(rig.Fatals);
        Output.WriteLine(fatal);
        Assert.Contains("draw: DrawCall { Name = DrawAuto, Operation = DrawIndexAuto, Count = 3,", fatal, StringComparison.Ordinal);
        rig.Fatals.Clear();
    }

    // Direct and indirect draws in turns leave the same state on the encoder. An indirect one is a delta once one of them took the
    // full path, which says who reads its record.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DirectAndIndirectDrawsFollowEachOther(bool primitiveShader)
    {
        if (SkipsPointerScenes()) return;
        int[] direct = [0, 2, 5, 6];
        var (on, _) = CompareNonIndexed(ownMemory: false, (rig, mesh) =>
        {
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    var colour = DeltaColour((frame * Stripes) + stripe);
                    var own = direct.Contains(stripe) ? positions + (FirstVertex(stripe) * 16ul) : positions;
                    if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader, own, colour);
                    else MoveUserData(pm4, own, colour);
                    if (direct.Contains(stripe)) pm4.DrawAuto(StripeVertices);
                    else pm4.DrawIndirect(rig.Memory.Upload<uint>([StripeVertices, 1, FirstVertex(stripe), 0], 16));
                }

                rig.Submit(pm4);
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    Assert.Equal(DeltaColour((frame * Stripes) + stripe), mesh.Pixel(stripe * 2));
                }
            }
        });
        // The first two draws of a frame take the full path.
        const int following = DeltaFrames * (Stripes - 2);
        Assert.InRange(on["deltas_non_indexed"], following - DeltaFrames, following);
        Assert.InRange(on["delta_kind"], DeltaFrames - 1, DeltaFrames);
    }

    // A draw whose programs or whose context registers moved is no delta, nor is the draw after it one of the draw before it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADrawWhoseOtherStateMovedTakesTheFullPath(bool primitiveShader)
    {
        if (SkipsPointerScenes()) return;
        const uint redOnly = 1;
        var (on, _) = CompareNonIndexed(ownMemory: false, (rig, mesh) =>
        {
            var positions = rig.Memory.Upload<float>(mesh.ListPositions, 256);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var own = positions + (FirstVertex(stripe) * 16ul);
                if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader, own, DeltaColour(stripe));
                else MoveUserData(pm4, own, DeltaColour(stripe));
                // Stripe 3 is drawn by another pixel program, stripes 5 and 6 with red alone written.
                if (stripe is 3 or 4)
                {
                    var pixel = rig.Program(stripe == 3 ? SwappedColour : ConstantColor);
                    pm4.Shader(Sh.PgmLoPs, (uint)(pixel >> 8), (uint)(pixel >> 40));
                }

                if (stripe is 5 or 7) pm4.Context(Cx.CbTargetMask, stripe == 5 ? redOnly : 0xF);
                pm4.DrawAuto(StripeVertices);
            }

            rig.Submit(pm4);
            var swapped = DeltaColour(3);
            (swapped[0], swapped[1]) = (swapped[1], swapped[0]);
            Assert.Equal(swapped, mesh.Pixel(6));
            Assert.Equal(DeltaColour(4), mesh.Pixel(8));
            Assert.Equal(DeltaColour(5)[0], mesh.Pixel(10)[0]);
            Assert.NotEqual(DeltaColour(5)[2], mesh.Pixel(10)[2]);
            Assert.Equal(DeltaColour(7), mesh.Pixel(14));
        });
        // Stripes 1, 2 and 6 differ from the draw before them in the user data alone.
        Assert.InRange(on["deltas_non_indexed"], 2, 3);
    }

    // ConstantColor with red and green swapped.
    private static uint[] SwappedColour => [.. ConstantColor[..5], 0x05040203, ConstantColor[6]];

    // Draws under the very same registers, which read nothing through a pointer, repeat with counts of their own.
    [Fact]
    public void DrawsUnderTheSameRegistersRepeatWithTheirOwnCounts()
    {
        if (SkipsPointerScenes()) return;
        var (on, verify) = CompareNonIndexed(ownMemory: false, static (rig, mesh) =>
        {
            var words = mesh.ListPositions;
            var fetched = rig.UploadMesh([.. Enumerable.Range(0, words.Length / 4).Select(vertex =>
                SceneVertex.At(words[vertex * 4], words[(vertex * 4) + 1], words[(vertex * 4) + 2], 0, 0, 0))]);
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                mesh.Programs(pm4, rig.Program(ScenePrograms.FetchVertex), fetched, ConstantColor, [.. DeltaColour(frame).Select(SceneState.F)]);
                for (var stripes = 1; stripes <= Stripes; stripes++) pm4.DrawAuto((uint)stripes * StripeVertices);
                rig.Submit(pm4);
                for (var stripe = 0; stripe < Stripes; stripe++) Assert.Equal(DeltaColour(frame), mesh.Pixel(stripe * 2));
            }
        });
        const int following = DeltaFrames * (Stripes - 1);
        Assert.InRange(on["repeated"], following - DeltaFrames, following);
        Assert.InRange(verify["verified"], following - DeltaFrames, following);
    }

    // The command buffer is committed before every draw, or before every third.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACommitBetweenTwoDrawsWithoutAnIndexBufferIsNoDelta(bool everyDraw)
    {
        if (SkipsPointerScenes()) return;
        CompareNonIndexed(ownMemory: true, (rig, mesh) =>
        {
            var budget = rig.Host.TransientCommitBytes;
            if (everyDraw) rig.Host.TransientCommitBytes = 0;
            var preparations = 0;
            if (!everyDraw) rig.Host.PreparationProbe = () => { if (++preparations % 3 == 0) rig.Host.FlushAndWaitForGpu(); };
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var own = rig.Memory.Upload<float>(mesh.ListPositions.AsSpan(stripe * 24, 24).ToArray(), 256);
                if (stripe == 0) PositionRegisters(rig, mesh, pm4, primitiveShader: true, own, DeltaColour(stripe));
                else MoveUserData(pm4, own, DeltaColour(stripe));
                pm4.DrawIndirect(rig.Memory.Upload<uint>([stripe == 4 ? 0 : StripeVertices, 1, 0, 0], 16));
            }

            rig.Submit(pm4);
            rig.Host.TransientCommitBytes = budget;
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe != 4) Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
    }
}
