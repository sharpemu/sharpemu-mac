// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Live A/B through the real flip path (MetalCommandStream's flip calls LiveAb.WorkerFrame): a schedule flips
/// SHARPEMU_METAL_V2_ENCODER_BARRIER in A B B A windows over a stream of flipped frames, and the delay probe counts its
/// worker sites. The controller's clock moves one second per flip, from inside the flip (the target's publish), so
/// each window is three frames.
/// </summary>
public sealed partial class AsyncFlipSceneTests
{
    private const int LiveFrames = 13;

    private sealed record LiveRun(List<byte[]> Images, List<(MetalRenderHost.EncoderOrderingMode Ordering, long Barriers)> Frames,
        List<(int Value, int Published, int Thread)> Commits, string Log, int WorkerThread);

    private LiveRun? RunLive(string? schedule, MetalRenderHost.EncoderOrderingMode? fixedMode)
    {
        var live = LiveSwitches.EncoderBarrier;
        var initial = live.Value;
        using var session = Open(asyncFlip: false);
        if (session is null) return null;
        var host = session.Rig.Host;
        if (fixedMode is { } mode) host.EncoderOrdering = mode;
        var log = new StringWriter();
        long now = 0;
        var controller = schedule is null
            ? null
            : new LiveAbController("gpuhost", LiveSchedule.Parse(schedule), null, 1.0, 0, log, () => Volatile.Read(ref now));
        var frames = new List<(MetalRenderHost.EncoderOrderingMode, long)>();
        var commits = new List<(int, int, int)>();
        var token = new object();
        live.Subscribe(token, (_, value) => commits.Add((value, session.Target.Frames.Count, Environment.CurrentManagedThreadId)));
        _ = host.TakeEncoderBarriers();
        session.Target.OnPublish = () =>
        {
            // The frame that just ended, then the clock: a window that starts now is requested here and committed by the
            // worker when this flip returns, before the next frame's first draw.
            frames.Add((host.EncoderOrdering, host.TakeEncoderBarriers()));
            Volatile.Write(ref now, now + Stopwatch.Frequency);
            controller?.Tick();
        };
        LiveAb.Controller = controller;
        try
        {
            controller?.Tick();
            var state = new SceneState(Side, Side).ColorTarget(0, session.Display, Side, Side, format: 10, tileMode: 27);
            var pm4 = new ScenePm4();
            for (var frame = 0; frame <= LiveFrames; frame++)
            {
                var (r, g, b) = Shade(frame);
                session.Rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, r / 255f, g / 255f, b / 255f));
                if (frame < LiveFrames) Flip(pm4, 0, frame + 1);
            }

            session.Rig.Submit(pm4);
            Assert.Empty(session.Rig.Fatals);
            GC.KeepAlive(token);
            return new LiveRun(session.Target.Frames.Select(entry => entry.Bytes).ToList(), frames, commits, log.ToString(),
                session.WorkerThread);
        }
        finally
        {
            LiveAb.Controller = null;
            live.SetNow(initial);
        }
    }

    [Fact]
    public void AScheduledAbFlipsTheWorkersSwitchAtFrameBoundariesAndMeasuresEachWindow()
    {
        var reference = RunLive(null, MetalRenderHost.EncoderOrderingMode.Fence);
        if (reference is null) return;
        var unordered = RunLive(null, MetalRenderHost.EncoderOrderingMode.None)!;
        var run = RunLive("1:3:1:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|fence", null)!;
        Output.WriteLine(run.Log);

        // Frame k ran under the value committed at flip k-1: windows of three frames, A (none) B B A, from flip 0.
        var expected = new List<MetalRenderHost.EncoderOrderingMode> { MetalRenderHost.EncoderOrderingMode.Fence };
        foreach (var slot in new[] { 0, 1, 1, 0 })
        {
            for (var frame = 0; frame < 3; frame++)
            {
                expected.Add(slot == 0 ? MetalRenderHost.EncoderOrderingMode.None : MetalRenderHost.EncoderOrderingMode.Fence);
            }
        }

        Assert.Equal(LiveFrames, run.Frames.Count);
        Assert.Equal(expected, run.Frames.Select(frame => frame.Ordering));
        for (var frame = 0; frame < run.Frames.Count; frame++)
        {
            var (ordering, barriers) = run.Frames[frame];
            Assert.True((barriers > 0) == (ordering == MetalRenderHost.EncoderOrderingMode.Fence),
                $"frame {frame}: {ordering} encoded {barriers} encoder barriers");
        }

        // Every change on the worker, right after the flip that ended a window's first frame was published.
        Assert.Equal([(0, 1), (1, 4), (0, 10), (1, 13)], run.Commits.Select(commit => (commit.Value, commit.Published)));
        Assert.All(run.Commits, commit => Assert.Equal(run.WorkerThread, commit.Thread));

        var acks = run.Log.Split('\n').Where(line => line.StartsWith("[LIVE-AB] ack ", StringComparison.Ordinal)).ToArray();
        Assert.Equal(5, acks.Length);
        Assert.All(acks, line => Assert.Contains(" ok=1 ", line));
        var windows = run.Log.Split('\n').Where(line => line.StartsWith("[LIVE-AB] window ", StringComparison.Ordinal)).ToArray();
        Assert.Equal(4, windows.Length);
        Assert.All(windows, line =>
        {
            Assert.Contains(" source=worker_flips frames=2 mean_ms=1000.000 ", line);
            Assert.Contains(" acked=1", line);
            Assert.Contains(" worker_frames=2 ", line);
            Assert.Contains(" draws=1.0", line);
        });

        // The picture does not depend on the switch or on its changes.
        for (var frame = 0; frame < LiveFrames; frame++)
        {
            Assert.True(reference.Images[frame].AsSpan().SequenceEqual(run.Images[frame]), $"frame {frame}: the live run differs from fence");
            Assert.True(unordered.Images[frame].AsSpan().SequenceEqual(run.Images[frame]), $"frame {frame}: the live run differs from none");
        }
    }

    // The draw-encode switches flip at the same boundaries; each change is acknowledged by the worker and the frames
    // render as with the defaults. (Their shadows are forgotten when an encoder begins; the memo on its change.)
    [Theory]
    [InlineData("SHARPEMU_METAL_BUFFER_OFFSET_REBIND")]
    [InlineData("SHARPEMU_METAL_RASTER_STATE_SHADOW")]
    [InlineData("SHARPEMU_METAL_DEPTH_STENCIL_MEMO")]
    [InlineData("SHARPEMU_METAL_V2_LAZY_WRITE_FENCES")]
    [InlineData("SHARPEMU_METAL_V2_OCCLUSION_SUMS_IN_ENCODER")]
    public void ADrawEncodeSwitchFlippedLiveRendersAsTheDefaults(string name)
    {
        var live = LiveSwitches.Find(name)!;
        var initial = live.Value;
        var reference = RunLive(null, null);
        if (reference is null) return;
        LiveRun run;
        try
        {
            run = RunLive($"1:3:1:{name}=0|1", null)!;
        }
        finally
        {
            live.SetNow(initial);
        }

        var acks = run.Log.Split('\n').Where(line => line.StartsWith("[LIVE-AB] ack ", StringComparison.Ordinal)).ToArray();
        Assert.Equal(5, acks.Length);
        Assert.All(acks, line => Assert.Contains($" set {name}=", line));
        Assert.All(acks, line => Assert.Contains(" ok=1 ", line));
        Assert.Equal(4, run.Log.Split('\n').Count(line => line.StartsWith("[LIVE-AB] window ", StringComparison.Ordinal) && line.Contains(" acked=1")));
        for (var frame = 0; frame < LiveFrames; frame++)
        {
            Assert.True(reference.Images[frame].AsSpan().SequenceEqual(run.Images[frame]), $"{name} frame {frame}: the live run differs");
        }
    }

    [Fact]
    public void TheDelayProbeCountsEachWorkerSiteItRuns()
    {
        var sites = new[] { DelaySite.WorkerDraw, DelaySite.WorkerFrame, DelaySite.Pm4, DelaySite.Idle };
        var report = DiagDelay.NewReport();
        _ = DiagDelay.FormatCounters(report);
        var before = DiagDelay.Counts();
        foreach (var site in sites) LiveSwitches.Delays[(int)site].SetNow(1_000);
        LiveRun? run;
        try
        {
            run = RunLive(null, null);
            if (run is null) return;
            // The negative control runs on a thread of its own, woken by each frame.
            var deadline = Stopwatch.GetTimestamp() + 5 * Stopwatch.Frequency;
            while (DiagDelay.Count(DelaySite.Idle) == before[(int)DelaySite.Idle] && Stopwatch.GetTimestamp() < deadline)
            {
                Thread.Sleep(1);
            }
        }
        finally
        {
            foreach (var site in sites) LiveSwitches.Delays[(int)site].SetNow(0);
        }

        long Applied(DelaySite site) => DiagDelay.Count(site) - before[(int)site];
        var line = DiagDelay.FormatCounters(report);
        Output.WriteLine(line);
        Assert.Equal(LiveFrames + 1, Applied(DelaySite.WorkerDraw));
        Assert.Equal(LiveFrames, Applied(DelaySite.WorkerFrame));
        Assert.True(Applied(DelaySite.Pm4) >= 1, "the command thread interpreted no slice with the pm4 delay");
        Assert.InRange(Applied(DelaySite.Idle), 1, LiveFrames);
        Assert.Equal(0, Applied(DelaySite.WorkerDispatch));
        Assert.Equal(0, Applied(DelaySite.GuestSubmit));
        Assert.Contains($"worker_draw:{LiveFrames + 1}@", line);
        Assert.Contains($"worker_frame:{LiveFrames}@", line);
    }
}
