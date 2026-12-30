// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draw repeat for indexed indirect draws, and the resolutions the command thread leaves out for the draws it expects to
/// repeat (SHARPEMU_DRAW_REPEAT_WITHOUT_JOBS).
/// </summary>
public sealed partial class DrawRepeatSceneTests
{
    // One record per stripe, 20 bytes apart: {index count, instance count, first index, base vertex, first instance}. The
    // odd stripes take stripe 0's indices with a base vertex instead of their own.
    private static ulong UploadRecords(SceneRig rig, StripeMesh mesh, params int[] emptyStripes)
    {
        var words = new List<uint>();
        for (var stripe = 0; stripe < Stripes; stripe++)
        {
            var count = emptyStripes.Contains(stripe) ? 0u : 6u;
            words.AddRange(stripe % 2 == 0 ? [count, 1u, (uint)stripe * 6, 0u, 0u] : [count, 1u, 0u, (uint)stripe * 4, 0u]);
        }

        return rig.Memory.Upload<uint>([.. words], 256);
    }

    // A packet of its own sets the records' base before each draw, as games do: no two draw packets are adjacent, so the
    // interpreter groups no run of them (IndexedRunSceneTests). The base is 8-byte aligned; the draw adds the offset.
    private static void IndirectStripe(ScenePm4 pm4, ulong records, int stripe) =>
        pm4.SetIndirectBase(records, compute: false).Packet(ScenePm4.OpDrawIndexIndirect, (uint)stripe * 20, 0u, 0u, 2u);

    private static void BindIndices(ScenePm4 pm4, StripeMesh mesh) =>
        pm4.Packet(ScenePm4.OpIndexBase, (uint)mesh.Indices, (uint)(mesh.Indices >> 32))
            .Packet(ScenePm4.OpIndexBufferSize, (uint)Stripes * 6);

    // The target starts as 0xFF bytes, which read as NaN.
    private static bool Undrawn(float[] pixel) => float.IsNaN(pixel[0]) && float.IsNaN(pixel[1]) && float.IsNaN(pixel[2]);

    private sealed class Jobs : IDisposable
    {
        private readonly int _previous = LiveSwitches.DrawRepeatWithoutJobs.Value;

        public Jobs(bool skipped) => LiveSwitches.DrawRepeatWithoutJobs.SetNow(skipped ? 1 : 0);

        public void Dispose() => LiveSwitches.DrawRepeatWithoutJobs.SetNow(_previous);
    }

    private byte[] RenderIndirectRuns(DrawRepeat.RepeatMode mode, bool skipJobs, out Dictionary<string, long> counters)
    {
        using var repeat = new RepeatMode(mode);
        using var jobs = new Jobs(skipJobs);
        using var rig = CreateRig()!;
        var mesh = new StripeMesh(rig);
        // Stripe 1's record draws nothing.
        var records = UploadRecords(rig, mesh, 1);
        var pm4 = new ScenePm4();
        int[][] runs = [[0, 1, 2], [3, 4], [5, 6, 7]];
        for (var run = 0; run < runs.Length; run++)
        {
            var (r, g, b) = RunColours[run];
            mesh.Registers(pm4, r, g, b);
            BindIndices(pm4, mesh);
            foreach (var stripe in runs[run])
            {
                IndirectStripe(pm4, records, stripe);
            }
        }

        rig.Submit(pm4);
        counters = TakeCounters($"indirect mode={mode} skipJobs={skipJobs}");
        Assert.Empty(rig.Fatals);
        Output.WriteLine(string.Join(" ", Enumerable.Range(0, Stripes).Select(stripe => string.Join("/", mesh.Pixel(stripe * 2).Take(3)))));
        int[] colourOf = [0, -1, 0, 1, 1, 2, 2, 2];
        for (var stripe = 0; stripe < Stripes; stripe++)
        {
            var pixel = mesh.Pixel(stripe * 2);
            if (colourOf[stripe] < 0)
            {
                Assert.True(Undrawn(pixel), $"mode={mode} stripe {stripe}: ({pixel[0]}, {pixel[1]}, {pixel[2]}) was drawn from an empty record");
                continue;
            }

            var (r, g, b) = RunColours[colourOf[stripe]];
            Assert.True(MathF.Abs(pixel[0] - r) < 0.01f && MathF.Abs(pixel[1] - g) < 0.01f && MathF.Abs(pixel[2] - b) < 0.01f,
                $"mode={mode} stripe {stripe}: ({pixel[0]}, {pixel[1]}, {pixel[2]}) is not ({r}, {g}, {b})");
        }

        return mesh.Image();
    }

    // Runs of indirect draws, each with its own record, render the same with the fast path off, on (with and without the
    // resolutions of the repeated draws) and verified. An empty record inside a run draws nothing and ends no run.
    [Fact]
    public void RunsOfIndirectDrawsRepeatFromTheirOwnRecords()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var off = RenderIndirectRuns(DrawRepeat.RepeatMode.Off, skipJobs: true, out var offCounters);
        var on = RenderIndirectRuns(DrawRepeat.RepeatMode.On, skipJobs: false, out var onCounters);
        var withoutJobs = RenderIndirectRuns(DrawRepeat.RepeatMode.On, skipJobs: true, out var skipCounters);
        var verified = RenderIndirectRuns(DrawRepeat.RepeatMode.Verify, skipJobs: true, out var verifyCounters);
        Assert.Equal(off, on);
        Assert.Equal(off, withoutJobs);
        Assert.Equal(off, verified);
        Assert.Equal(0, offCounters["repeated"]);
        Assert.Equal(0, offCounters["jobs_skipped"]);
        foreach (var counters in new[] { onCounters, skipCounters })
        {
            Assert.Equal(5, counters["repeated"]);
            Assert.Equal(1, counters["empty"]);
            Assert.Equal(0, counters["resolved_again"]);
        }

        Assert.Equal(0, onCounters["jobs_skipped"]);
        Assert.Equal(5, skipCounters["jobs_skipped"]);
        // Under verify every draw takes the full path: the empty one arms no template for the draw after it.
        Assert.Equal(3, verifyCounters["verified"]);
        Assert.Equal(0, verifyCounters["jobs_skipped"]);
    }

    // A record a dispatch of the same submission writes is not final: the draw stays indirect and takes the full path with
    // the programs of the draw before it (its resolution was left out), and draws what the dispatch wrote.
    [Fact]
    public void ADrawWhoseRecordTheGpuStillWritesTakesTheFullPathWithThePreviousPrograms()
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var jobs = new Jobs(skipped: true);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var records = UploadRecords(rig, mesh);
        // Three dwords over a record that says nothing: index count, instance count, first index of stripe 2.
        var pending = rig.Memory.Upload<uint>([0, 0, 0, 0, 0, 0, 0, 0], 0x1000);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, pending, 6, 1, 12);
        mesh.Registers(pm4, 0, 1, 0);
        BindIndices(pm4, mesh);
        IndirectStripe(pm4, records, 0);
        pm4.DrawIndexIndirect(pending);
        rig.Submit(pm4);
        var counters = TakeCounters("record written on the GPU");
        Assert.Empty(rig.Fatals);
        Assert.Equal(1, counters.GetValueOrDefault("record_pending"));
        Assert.Equal(1, counters["jobs_skipped"]);
        Assert.Equal(1, counters["carried"]);
        Assert.Equal(0, counters["resolved_again"]);
        Assert.Equal(0, counters["repeated"]);
        Assert.True(mesh.Pixel(0)[1] > 0.99f, "the draw with the final record is missing");
        Assert.True(mesh.Pixel(4)[1] > 0.99f, "the draw with the record the dispatch wrote is missing");
        Assert.True(Undrawn(mesh.Pixel(2)), "a stripe no record names was drawn");
    }

    // The first draw of a run stores to guest memory: the next one, deferred without a resolution, may not take programs
    // resolved before that store, so it resolves its own.
    [Fact]
    public void ADrawAfterAStoringDrawResolvesItsOwnPrograms()
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var jobs = new Jobs(skipped: true);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var output = rig.Memory.Allocate(0x1000, 0x1000);
        var pm4 = new ScenePm4();
        mesh.StoringRegisters(pm4, output);
        mesh.Stripe(pm4, 0);
        mesh.Stripe(pm4, 1);
        rig.Submit(pm4);
        var counters = TakeCounters("storing draws");
        Assert.Empty(rig.Fatals);
        Assert.Equal(1, counters["jobs_skipped"]);
        Assert.Equal(1, counters["resolved_again"]);
        Assert.Equal(0, counters["carried"]);
        Assert.Equal(0, counters["repeated"]);
        Assert.Equal(1, counters.GetValueOrDefault("no_template"));
        Assert.True(mesh.Pixel(0)[1] > 0.99f && mesh.Pixel(2)[1] > 0.99f, "a stripe was not drawn");
    }

    // The switch goes off while a draw deferred without a resolution is queued behind a storing one: nothing says any more
    // that it follows that draw, or what that draw stored, so it resolves its own programs (the last repeat before the
    // switch says nothing about it).
    [Fact]
    public void ADrawWithoutAResolutionResolvesItsOwnProgramsOnceTheSwitchIsOff()
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var jobs = new Jobs(skipped: true);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var output = rig.Memory.Allocate(0x1000, 0x1000);
        var pm4 = new ScenePm4();
        mesh.Registers(pm4, 0, 1, 0);
        mesh.Stripe(pm4, 2);
        mesh.Stripe(pm4, 3);
        rig.Submit(pm4);
        Assert.Equal(1, TakeCounters("a repeat before the switch")["repeated"]);

        pm4 = new ScenePm4();
        mesh.StoringRegisters(pm4, output);
        mesh.Stripe(pm4, 0);
        mesh.Stripe(pm4, 1);
        rig.Enqueue(pm4.ToArray());
        // The command thread defers both draws; the worker (this thread) has run neither.
        Assert.True(SpinWait.SpinUntil(() => TakeCounters("deferred")["jobs_skipped"] == 1, TimeSpan.FromSeconds(20)),
            "the command thread deferred no draw without a resolution");
        DrawRepeat.Mode = DrawRepeat.RepeatMode.Off;
        rig.Drain();
        var counters = TakeCounters("after the switch");
        Assert.Empty(rig.Fatals);
        Assert.Equal(0, counters["carried"]);
        Assert.Equal(1, counters["resolved_again"]);
        Assert.Equal(0, counters["repeated"]);
        for (var stripe = 0; stripe < 4; stripe++)
        {
            Assert.True(mesh.Pixel(stripe * 2)[1] > 0.99f, $"stripe {stripe} was not drawn");
        }
    }

    // The draw after a run, under other registers, still replays the run's bindings (RenderRecorder.TryReplayDraw), as it
    // did when every draw of the run took the full path.
    [Theory]
    [InlineData(DrawRepeat.RepeatMode.Off)]
    [InlineData(DrawRepeat.RepeatMode.On)]
    public void TheDrawAfterARunReplaysItsBindings(DrawRepeat.RepeatMode mode)
    {
        // A verified delta is no replay: its full path binds everything itself.
        using var modes = new DeltaModes(DrawDelta.DeltaMode.On, mode);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var pm4 = new ScenePm4();
        // Each colour is another pixel user data (SPI_SHADER_USER_DATA_PS_0): another snapshot, the same bindings. The
        // first draw of a pass leaves no capture to replay, so two draws come before the run (stripes 2-4).
        mesh.Registers(pm4, 0, 1, 1);
        mesh.Stripe(pm4, 0);
        pm4.Shader(0x0C, Colour(1, 0, 1));
        mesh.Stripe(pm4, 1);
        pm4.Shader(0x0C, Colour(0, 1, 0));
        mesh.Stripe(pm4, 2);
        mesh.Stripe(pm4, 3);
        mesh.Stripe(pm4, 4);
        pm4.Shader(0x0C, Colour(0, 0, 1));
        mesh.Stripe(pm4, 5);
        var before = rig.Host.ReplayCounts.Draws;
        rig.Submit(pm4);
        var replayed = rig.Host.ReplayCounts.Draws - before;
        var counters = TakeCounters($"replay after a run, mode={mode}");
        Assert.Empty(rig.Fatals);
        // Stripes 2-5 replay; with repeats on, stripes 3 and 4 are repeated instead.
        Assert.Equal(mode == DrawRepeat.RepeatMode.On ? 2 : 0, counters["repeated"]);
        Assert.Equal(mode == DrawRepeat.RepeatMode.On ? 2 : 4, replayed);
        (float R, float G, float B)[] colours = [(0, 1, 1), (1, 0, 1), (0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1)];
        for (var stripe = 0; stripe < colours.Length; stripe++)
        {
            var pixel = mesh.Pixel(stripe * 2);
            Assert.Equal(colours[stripe], (pixel[0], pixel[1], pixel[2]));
        }
    }
}
