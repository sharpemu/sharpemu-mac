// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.VideoOut.Overlay;
using Xunit;

namespace SharpEmu.Libs.Tests.VideoOut.Overlay;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class OverlayTelemetryCollection
{
    public const string Name = "OverlayTelemetry";
}

[Collection(OverlayTelemetryCollection.Name)]
public sealed class OverlayTelemetryTests : IDisposable
{
    private static readonly long Ms = Stopwatch.Frequency / 1000;

    public OverlayTelemetryTests()
    {
        OverlayTelemetry.ManualBuildForTests = true;
        OverlayTelemetry.ResetForTests();
        OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.RenderPhases | OverlayCaptureDemand.Timeline);
    }

    public void Dispose()
    {
        OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.None);
        RenderPhaseProfile.SetOverlayCapture(false, false);
        OverlayTelemetry.ResetForTests();
    }

    [Theory]
    [InlineData("IdleNoQueuedWork", CostKind.Wait)]
    [InlineData("FrameSlotWait", CostKind.Wait)]
    [InlineData("ProgramPrefetchDrainWait", CostKind.Wait)]
    [InlineData("ProgramCompile", CostKind.Shader)]
    [InlineData("PipelineCreation", CostKind.Shader)]
    [InlineData("CommandDrawTranslation", CostKind.Render)]
    [InlineData("WindowEventPolling", CostKind.Other)]
    [InlineData("Unattributed", CostKind.Other)]
    public void PhasesAreClassifiedByWhatTheyDo(string phase, CostKind expected) =>
        Assert.Equal(expected, OverlayTelemetry.ClassifyPhase(phase));

    [Theory]
    [InlineData("libKernel:sceKernelWaitEqueue", true)]
    [InlineData("libKernel:scePthreadCondTimedwait", true)]
    [InlineData("libKernel:sceKernelUsleep", true)]
    [InlineData("libKernel:scePthreadMutexLock", true)]
    [InlineData("libKernel:scePthreadMutexUnlock", false)]
    [InlineData("libKernel:scePthreadJoin", true)]
    [InlineData("libSceAgc:sceAgcDcbDrawIndex", false)]
    [InlineData("libSceVideoOut:sceVideoOutSubmitFlip", false)]
    public void BlockingExportsAreWaits(string name, bool expected) =>
        Assert.Equal(expected, OverlayTelemetry.IsWaitName(name));

    [Fact]
    public void SegmentBufferCoalescesConsecutivePhasesOfOneKind()
    {
        var buffer = new RenderSegmentBuffer();
        var draw = (int)RenderPhaseProfile.Phase.CommandDrawTranslation;
        var bind = (int)RenderPhaseProfile.Phase.ResourceBinding;
        var idle = (int)RenderPhaseProfile.Phase.IdleNoQueuedWork;
        buffer.Append(draw, 0, 10);
        buffer.Append(bind, 10, 40);
        buffer.Append(idle, 40, 50);
        buffer.Append(draw, 50, 55);

        Assert.Equal(3, buffer.Count);
        Assert.Equal((0L, 40L), (buffer.Start[0], buffer.End[0]));
        // The segment is named after its longest piece.
        Assert.Equal(bind, buffer.Phase[0]);
        Assert.Equal((byte)CostKind.Wait, buffer.Kind[1]);
    }

    [Fact]
    public void FramesCarryRenderPhasesTimelineAndGpuUnion()
    {
        var start = Stopwatch.GetTimestamp();
        OverlayTelemetry.EndRenderFrame(start, new long[(int)RenderPhaseProfile.Phase.Count], null);

        var phases = new long[(int)RenderPhaseProfile.Phase.Count];
        phases[(int)RenderPhaseProfile.Phase.CommandDrawTranslation] = 6 * Ms;
        phases[(int)RenderPhaseProfile.Phase.ProgramCompile] = 2 * Ms;
        phases[(int)RenderPhaseProfile.Phase.FrameSlotWait] = 8 * Ms;
        var segments = new RenderSegmentBuffer();
        segments.Append((int)RenderPhaseProfile.Phase.CommandDrawTranslation, start, start + 6 * Ms);
        segments.Append((int)RenderPhaseProfile.Phase.FrameSlotWait, start + 6 * Ms, start + 14 * Ms);

        // Two overlapping command buffers (union 7 ms) and one past the frame's end.
        OverlayTelemetry.RecordGpuInterval(start + 1 * Ms, start + 6 * Ms);
        OverlayTelemetry.RecordGpuInterval(start + 4 * Ms, start + 8 * Ms);
        OverlayTelemetry.RecordGpuInterval(start + 15 * Ms, start + 20 * Ms);

        var end = start + 16 * Ms;
        OverlayTelemetry.EndRenderFrame(end, phases, segments);
        OverlayTelemetry.BuildPendingForTests();

        var frame = Assert.Single(OverlayTelemetry.DataSource.Capture().Frames);
        Assert.Equal(16f, frame.FrameMs, 2);
        Assert.Equal(8f, frame.RenderBusyMs, 2);
        Assert.Equal(8f, frame.RenderWaitMs, 2);
        Assert.Equal(2f, frame.KindMs[(int)CostKind.Shader], 2);
        Assert.Equal(8f, frame.GpuMs, 2); // 7 ms union + 1 ms of the carried buffer
        Assert.Contains(frame.Costs, cost => cost.NameId == (int)RenderPhaseProfile.Phase.ProgramCompile && cost.Kind == CostKind.Shader);
        var render = frame.Segments.Where(segment => segment.Lane == OverlayLane.Render).ToArray();
        Assert.Equal(2, render.Length);
        Assert.Equal(6f, render[0].EndMs, 2);
        Assert.Equal(CostKind.Wait, render[1].Kind);
        Assert.Contains(frame.Segments, segment => segment.Lane == OverlayLane.Gpu);
        Assert.Equal("ProgramCompile", OverlayTelemetry.DataSource.Capture().NameOf((int)RenderPhaseProfile.Phase.ProgramCompile));

        // The buffer still running at the frame's end is counted again in the next frame.
        OverlayTelemetry.EndRenderFrame(end + 16 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();
        Assert.Equal(4f, OverlayTelemetry.DataSource.Capture().Frames[^1].GpuMs, 2);
    }

    // A guest wait leaves its import call at once and the thread parks in the scheduler, and the wait that ends a frame
    // ends after it. The timeline showed both as guest code, so the main thread looked busy for the whole frame.
    [Fact]
    public void AGuestThreadThatWaitsIsShownWaitingToTheEndOfTheFrame()
    {
        const int waitImport = 901;
        const int workImport = 902;
        OverlayTelemetry.SetHleNameResolver(index => index == waitImport ? "libKernel:sceKernelWaitEventFlag" : "libSceAgc:sceAgcCbReleaseMem");
        var start = Stopwatch.GetTimestamp() - 100 * Ms;
        OverlayTelemetry.SetGuestMainForTests(OverlayTelemetry.CurrentThreadIdForTests);
        OverlayTelemetry.EndRenderFrame(start, null, null);

        // 10 ms of guest code, a call of 5 ms, 15 ms of guest code, then a wait that parks the thread for good.
        var outer = OverlayTelemetry.EnterHleCall(workImport, start + 10 * Ms);
        OverlayTelemetry.LeaveHleCall(outer);
        OverlayTelemetry.RecordHleCall(workImport, start + 10 * Ms, start + 15 * Ms);
        outer = OverlayTelemetry.EnterHleCall(waitImport, start + 30 * Ms);
        OverlayTelemetry.LeaveHleCall(outer);
        OverlayTelemetry.RecordHleCall(waitImport, start + 30 * Ms, start + 30 * Ms + 1);
        OverlayTelemetry.NoteGuestParked();
        OverlayTelemetry.EndRenderFrame(start + 80 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();

        var main = GuestMain();
        Assert.Equal(new[] { CostKind.Guest, CostKind.Hle, CostKind.Guest, CostKind.Wait }, main.Select(segment => segment.Kind));
        Assert.Equal(new[] { 10f, 15f, 30f, 80f }, main.Select(segment => MathF.Round(segment.EndMs, 1)));
        Assert.Equal("sceKernelWaitEventFlag", OverlayTelemetry.DataSource.Capture().NameOf(main[^1].NameId).Split(':')[^1]);

        // It still waits through the next frame.
        OverlayTelemetry.EndRenderFrame(start + 90 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();
        main = GuestMain();
        Assert.Equal(CostKind.Wait, Assert.Single(main).Kind);

        // Resumed: the wait ends where the thread went on, and the rest of the frame is guest code.
        OverlayTelemetry.NoteGuestResumed();
        var resumed = (Stopwatch.GetTimestamp() - start) / (float)Ms;
        OverlayTelemetry.EndRenderFrame(start + 1000 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();
        main = GuestMain();
        Assert.Equal(new[] { CostKind.Wait, CostKind.Guest }, main.Select(segment => segment.Kind));
        Assert.InRange(main[0].EndMs, 0.1f, resumed - 90f + 1f);

        static TimelineSegment[] GuestMain() => OverlayTelemetry.DataSource.Capture().Frames[^1].Segments
            .Where(segment => segment.Lane == OverlayLane.GuestMain).ToArray();
    }

    // A thread inside a call, not parked (a host wait, a long export), and the two processes of the split.
    [Fact]
    public void ACallThatHasNotReturnedIsPublishedToTheGpuProcess()
    {
        var calls = new List<(long Start, long End, int Import, OverlayLane Lane)>();
        var now = Stopwatch.GetTimestamp();
        var outer = OverlayTelemetry.EnterHleCall(903, now);
        var inner = OverlayTelemetry.EnterHleCall(904, now + Ms);
        OverlayTelemetry.LeaveHleCall(inner);
        var open = OverlayTelemetry.RoundTripForTests(OverlayTelemetry.CurrentThreadIdForTests, (_, _) => { }, calls);
        Assert.Equal(903, open.Import);
        Assert.InRange(open.StartTicks - now, -Ms / 100, Ms / 100);
        OverlayTelemetry.LeaveHleCall(outer);
        Assert.Equal(0, OverlayTelemetry.RoundTripForTests(OverlayTelemetry.CurrentThreadIdForTests, (_, _) => { }, calls).StartTicks);
        Assert.Empty(calls);
    }

    // A frame built by hand is made of the times the test gives it. The CPU time of whatever threads the test process
    // happens to have (another test's shader compile workers, still busy) is no part of it: it was, and the shader
    // time of the frame above came out as 10 ms for 2.
    [Fact]
    public void AFrameBuiltByHandCountsNoCpuTimeOfOtherThreads()
    {
        using var stop = new ManualResetEventSlim();
        var busy = new Thread(() =>
        {
            while (!stop.IsSet)
            {
                GcSafePoint.Poll();
            }
        }) { IsBackground = true, Name = "test shader compiler" };
        busy.Start();
        try
        {
            var start = Stopwatch.GetTimestamp();
            OverlayTelemetry.EndRenderFrame(start, new long[(int)RenderPhaseProfile.Phase.Count], null);
            OverlayTelemetry.BuildPendingForTests();
            Thread.Sleep(40);

            var phases = new long[(int)RenderPhaseProfile.Phase.Count];
            phases[(int)RenderPhaseProfile.Phase.ProgramCompile] = 2 * Ms;
            OverlayTelemetry.EndRenderFrame(start + 16 * Ms, phases, new RenderSegmentBuffer());
            OverlayTelemetry.BuildPendingForTests();

            var frame = OverlayTelemetry.DataSource.Capture().Frames[^1];
            Assert.Equal(2f, frame.KindMs[(int)CostKind.Shader], 2);
        }
        finally
        {
            stop.Set();
            busy.Join();
        }
    }

    // The overlay states its demand with every snapshot. That must not resume a capture the render thread paused
    // until its next sampled frame: it did, so every frame was timed and the sampling never applied.
    [Fact]
    public void AnOverlaySnapshotDoesNotResumeAPausedCapture()
    {
        if (RenderPhaseProfile.OverlayPhaseSample == 1 || RenderPhaseProfile.Enabled)
        {
            return;
        }

        var floor = RenderPhaseProfile.OverlayPhaseMinTicks;
        RenderPhaseProfile.OverlayPhaseMinTicks = 0;
        try
        {
            OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.RenderPhases | OverlayCaptureDemand.Timeline);
            Assert.True(RenderPhaseProfile.Measuring);
            RenderPhaseProfile.RecordFrame();
            Assert.False(RenderPhaseProfile.Measuring);
            for (var frame = 1; frame < RenderPhaseProfile.OverlayPhaseSample; frame++)
            {
                _ = OverlayTelemetry.DataSource.Capture();
                OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.RenderPhases | OverlayCaptureDemand.Timeline);
                Assert.False(RenderPhaseProfile.Measuring);
                RenderPhaseProfile.RecordFrame();
            }

            // The sampled frame, and a changed demand still takes effect at once.
            Assert.True(RenderPhaseProfile.Measuring);
            RenderPhaseProfile.RecordFrame();
            Assert.False(RenderPhaseProfile.Measuring);
            OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.RenderPhases);
            Assert.True(RenderPhaseProfile.Measuring);
        }
        finally
        {
            RenderPhaseProfile.OverlayPhaseMinTicks = floor;
        }
    }

    // A capture also waits out the time floor: frames past the sample count stay untimed until it has passed.
    [Fact]
    public void ACaptureWaitsForTheTimeFloorAfterTheLastOne()
    {
        if (RenderPhaseProfile.OverlayPhaseSample == 1 || RenderPhaseProfile.Enabled)
        {
            return;
        }

        var floor = RenderPhaseProfile.OverlayPhaseMinTicks;
        RenderPhaseProfile.OverlayPhaseMinTicks = 3600 * Stopwatch.Frequency;
        try
        {
            OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.RenderPhases | OverlayCaptureDemand.Timeline);
            Assert.True(RenderPhaseProfile.Measuring);
            RenderPhaseProfile.RecordFrame();
            for (var frame = 0; frame < RenderPhaseProfile.OverlayPhaseSample * 3; frame++)
            {
                Assert.False(RenderPhaseProfile.Measuring);
                RenderPhaseProfile.RecordFrame();
            }

            Assert.False(RenderPhaseProfile.Measuring);
            RenderPhaseProfile.OverlayPhaseMinTicks = 0;
            RenderPhaseProfile.RecordFrame();
            Assert.True(RenderPhaseProfile.Measuring);
        }
        finally
        {
            RenderPhaseProfile.OverlayPhaseMinTicks = floor;
            RenderPhaseProfile.SetOverlayCapture(false, false);
        }
    }

    // Captured frames take at most their share of the time: a long frame puts the next capture off past the floor.
    [Fact]
    public void ALongCapturedFramePutsTheNextCaptureOff()
    {
        if (RenderPhaseProfile.OverlayPhaseSample == 1 || RenderPhaseProfile.Enabled)
        {
            return;
        }

        var (floor, share) = (RenderPhaseProfile.OverlayPhaseMinTicks, RenderPhaseProfile.OverlayPhaseTimeShare);
        RenderPhaseProfile.OverlayPhaseMinTicks = 1;
        RenderPhaseProfile.OverlayPhaseTimeShare = 1_000_000;
        try
        {
            RenderPhaseProfile.SetOverlayCapture(false, false);
            RenderPhaseProfile.SetOverlayCapture(true, true);
            Assert.True(RenderPhaseProfile.Measuring);
            Thread.Sleep(2);
            RenderPhaseProfile.RecordFrame();
            for (var frame = 0; frame < RenderPhaseProfile.OverlayPhaseSample * 3; frame++)
            {
                Assert.False(RenderPhaseProfile.Measuring);
                RenderPhaseProfile.RecordFrame();
            }

            Assert.False(RenderPhaseProfile.Measuring);
            RenderPhaseProfile.OverlayPhaseTimeShare = 0;
            RenderPhaseProfile.RecordFrame();
            Assert.True(RenderPhaseProfile.Measuring);
        }
        finally
        {
            RenderPhaseProfile.OverlayPhaseMinTicks = floor;
            RenderPhaseProfile.OverlayPhaseTimeShare = share;
            RenderPhaseProfile.SetOverlayCapture(false, false);
        }
    }

    [Fact]
    public void TheCaptureIntervalIsTheFloorOrTheFramesShareUpToTenSeconds()
    {
        var floor = RenderPhaseProfile.OverlayPhaseMinTicks;
        try
        {
            RenderPhaseProfile.OverlayPhaseMinTicks = 1000 * Ms;
            Assert.Equal(1000 * Ms, RenderPhaseProfile.OverlayPhaseInterval(16 * Ms));
            Assert.Equal(4400 * Ms, RenderPhaseProfile.OverlayPhaseInterval(220 * Ms));
            Assert.Equal(10_000 * Ms, RenderPhaseProfile.OverlayPhaseInterval(8000 * Ms));

            // Sampling by frame count alone.
            RenderPhaseProfile.OverlayPhaseMinTicks = 0;
            Assert.Equal(0, RenderPhaseProfile.OverlayPhaseInterval(220 * Ms));
        }
        finally
        {
            RenderPhaseProfile.OverlayPhaseMinTicks = floor;
        }
    }

    [Fact]
    public void FramesBetweenCapturedOnesShowTheLastCapturedRenderBreakdown()
    {
        RenderPhaseProfile.SetOverlayCapture(true, true);
        Assert.True(RenderPhaseProfile.OverlayPhaseSample == 1 || RenderPhaseProfile.OverlayPhasesSampled);
        var start = Stopwatch.GetTimestamp();
        OverlayTelemetry.EndRenderFrame(start, new long[(int)RenderPhaseProfile.Phase.Count], null);

        var phases = new long[(int)RenderPhaseProfile.Phase.Count];
        phases[(int)RenderPhaseProfile.Phase.CommandDrawTranslation] = 6 * Ms;
        phases[(int)RenderPhaseProfile.Phase.FrameSlotWait] = 8 * Ms;
        var segments = new RenderSegmentBuffer();
        segments.Append((int)RenderPhaseProfile.Phase.CommandDrawTranslation, start, start + 6 * Ms);
        segments.Append((int)RenderPhaseProfile.Phase.FrameSlotWait, start + 6 * Ms, start + 14 * Ms);
        OverlayTelemetry.EndRenderFrame(start + 16 * Ms, phases, segments);
        // A frame the render thread did not capture (RenderPhaseProfile.OverlayPhaseSample), shorter than the captured one.
        OverlayTelemetry.EndRenderFrame(start + 26 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();

        var frame = OverlayTelemetry.DataSource.Capture().Frames[^1];
        Assert.Equal(10f, frame.FrameMs, 2);
        if (RenderPhaseProfile.OverlayPhaseSample == 1)
        {
            return;
        }

        // 6 ms busy and 8 ms waiting in a 16 ms frame, scaled to this 10 ms one.
        Assert.Equal(6f * 10f / 14f, frame.RenderBusyMs, 2);
        Assert.Equal(8f * 10f / 14f, frame.RenderWaitMs, 2);
        Assert.Contains(frame.Costs, cost => cost.NameId == (int)RenderPhaseProfile.Phase.CommandDrawTranslation);
        var render = frame.Segments.Where(segment => segment.Lane == OverlayLane.Render).ToArray();
        Assert.Equal(2, render.Length);
        Assert.All(render, segment => Assert.True(segment.EndMs <= frame.FrameMs + 0.001f));
    }

    [Fact]
    public void HleCallsBecomeCostsWithWaitsSeparated()
    {
        OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.HleCalls);
        OverlayTelemetry.SetHleNameResolver(index => index switch
        {
            3 => "libKernel:sceKernelWaitEqueue",
            4 => "libSceAgc:sceAgcSubmit",
            _ => null,
        });
        var start = Stopwatch.GetTimestamp();
        OverlayTelemetry.EndRenderFrame(start, null, null);
        OverlayTelemetry.BuildPendingForTests();

        OverlayTelemetry.RecordHleCall(3, start, start + 5 * Ms);
        OverlayTelemetry.RecordHleCall(4, start, start + 1 * Ms);
        OverlayTelemetry.RecordHleCall(4, start, start + 1 * Ms);
        OverlayTelemetry.EndRenderFrame(start + 16 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();

        var snapshot = OverlayTelemetry.DataSource.Capture();
        var frame = snapshot.Frames[^1];
        Assert.Equal(5f, frame.KindMs[(int)CostKind.Wait], 2);
        Assert.Equal(2f, frame.KindMs[(int)CostKind.Hle], 2);
        var submit = Assert.Single(frame.Costs, cost => snapshot.NameOf(cost.NameId) == "libSceAgc:sceAgcSubmit");
        Assert.Equal(2, submit.Count);
        Assert.Equal(CostKind.Hle, submit.Kind);
        Assert.Contains(frame.Costs, cost => snapshot.NameOf(cost.NameId) == "libKernel:sceKernelWaitEqueue" && cost.Kind == CostKind.Wait);

        // Nothing new: the next frame has no HLE cost.
        OverlayTelemetry.EndRenderFrame(start + 32 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();
        Assert.DoesNotContain(OverlayTelemetry.DataSource.Capture().Frames[^1].Costs, cost => cost.NameId >= 1 << 16 && cost.NameId < 1 << 24);
    }

    private static readonly Func<int, string?> AudioNames = index => index switch
    {
        20 => "libSceAudioOut:sceAudioOutOutput",
        21 => "libKernel:sceKernelWaitEventFlag",
        _ => null,
    };

    private static (OverlaySnapshot Snapshot, FrameRecord Frame) RecordOneFrame(Action<long> calls)
    {
        OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.HleCalls);
        OverlayTelemetry.SetHleNameResolver(AudioNames);
        var start = Stopwatch.GetTimestamp();
        OverlayTelemetry.EndRenderFrame(start, null, null);
        OverlayTelemetry.BuildPendingForTests();
        calls(start);
        OverlayTelemetry.EndRenderFrame(start + 16 * Ms, null, null);
        OverlayTelemetry.BuildPendingForTests();
        var snapshot = OverlayTelemetry.DataSource.Capture();
        return (snapshot, snapshot.Frames[^1]);
    }

    [Fact]
    public void TimeBlockedInHostPacingIsAWaitUnderTheSameName()
    {
        var (snapshot, frame) = RecordOneFrame(start =>
        {
            var mark = OverlayTelemetry.HleBlockedMark;
            HostBlockedTime.Add(6 * Ms);
            OverlayTelemetry.RecordHleCall(20, start, start + 8 * Ms, mark);
        });

        Assert.Equal(2f, frame.KindMs[(int)CostKind.Hle], 2);
        Assert.Equal(6f, frame.KindMs[(int)CostKind.Wait], 2);
        var rows = frame.Costs.Where(cost => snapshot.NameOf(cost.NameId) == "libSceAudioOut:sceAudioOutOutput").ToArray();
        var body = Assert.Single(rows, cost => cost.Kind == CostKind.Hle);
        var blocked = Assert.Single(rows, cost => cost.Kind == CostKind.Wait);
        Assert.Equal(2f, body.Milliseconds, 2);
        Assert.Equal(6f, blocked.Milliseconds, 2);
        Assert.Equal(1, body.Count);
    }

    [Fact]
    public void BlockingOutsideACallIsNotChargedToTheNextCall()
    {
        var (snapshot, frame) = RecordOneFrame(start =>
        {
            HostBlockedTime.Add(6 * Ms); // e.g. a pacing sleep with timing off
            var mark = OverlayTelemetry.HleBlockedMark;
            OverlayTelemetry.RecordHleCall(20, start, start + 2 * Ms, mark);
        });

        Assert.Equal(2f, frame.KindMs[(int)CostKind.Hle], 2);
        Assert.Equal(0f, frame.KindMs[(int)CostKind.Wait], 2);
        Assert.Single(frame.Costs, cost => snapshot.NameOf(cost.NameId) == "libSceAudioOut:sceAudioOutOutput");
    }

    [Fact]
    public void ANameClassifiedWaitStaysAWaitWhole()
    {
        var (snapshot, frame) = RecordOneFrame(start =>
        {
            var mark = OverlayTelemetry.HleBlockedMark;
            HostBlockedTime.Add(2 * Ms);
            OverlayTelemetry.RecordHleCall(21, start, start + 5 * Ms, mark);
        });

        Assert.Equal(0f, frame.KindMs[(int)CostKind.Hle], 2);
        Assert.Equal(5f, frame.KindMs[(int)CostKind.Wait], 2);
        var row = Assert.Single(frame.Costs, cost => snapshot.NameOf(cost.NameId) == "libKernel:sceKernelWaitEventFlag");
        Assert.Equal(CostKind.Wait, row.Kind);
        Assert.Equal(5f, row.Milliseconds, 2);
    }

    [Fact]
    public void TheBridgeCarriesTheBlockedPartOfEachImportAndCall()
    {
        const int import = 4001; // touched by no other test, so the guest totals are this thread's alone
        OverlayTelemetry.DataSource.SetCaptureDemand(OverlayCaptureDemand.HleCalls | OverlayCaptureDemand.Timeline);
        ulong recorderId = 0;
        var recorder = new Thread(() =>
        {
            recorderId = OverlayTelemetry.CurrentThreadIdForTests;
            var start = Stopwatch.GetTimestamp();
            var mark = OverlayTelemetry.HleBlockedMark;
            HostBlockedTime.Add(6 * Ms);
            OverlayTelemetry.RecordHleCall(import, start, start + 8 * Ms, mark);
            OverlayTelemetry.RecordHleCall(import, start, start + 1 * Ms, OverlayTelemetry.HleBlockedMark);
        });
        recorder.Start();
        recorder.Join();

        var seen = 0;
        var calls = new List<(long Start, long End, int Import, OverlayLane Lane)>();
        OverlayTelemetry.RoundTripForTests(recorderId, (index, delta) =>
        {
            if (index != import) return;
            seen++;
            Assert.Equal(9f, delta.MainMs, 2);
            Assert.Equal(6f, delta.MainBlockedMs, 2);
            Assert.Equal(2, delta.MainCalls);
            Assert.Equal(0f, delta.WorkerMs);
            Assert.Equal(0f, delta.WorkerBlockedMs);
        }, calls);
        Assert.Equal(1, seen);

        // Both calls are long; only the mostly blocked one carries the flag the timeline draws as a wait.
        var mine = calls.Where(call => (call.Import & ~OverlayTelemetry.MostlyBlockedCall) == import).ToArray();
        Assert.Equal(2, mine.Length);
        Assert.All(mine, call => Assert.Equal(OverlayLane.GuestMain, call.Lane));
        var flagged = Assert.Single(mine, call => (call.Import & OverlayTelemetry.MostlyBlockedCall) != 0);
        Assert.Equal(8.0, (flagged.End - flagged.Start) * 1000.0 / Stopwatch.Frequency, 1);
    }

    [Fact]
    public void ALongFrameAmongSteadyOnesIsAHitch()
    {
        var timestamp = Stopwatch.GetTimestamp();
        OverlayTelemetry.EndRenderFrame(timestamp, null, null);
        for (var index = 0; index < 20; index++)
        {
            timestamp += 16 * Ms;
            OverlayTelemetry.EndRenderFrame(timestamp, null, null);
            OverlayTelemetry.BuildPendingForTests();
        }

        timestamp += 60 * Ms;
        OverlayTelemetry.EndRenderFrame(timestamp, null, null);
        OverlayTelemetry.BuildPendingForTests();
        var frames = OverlayTelemetry.DataSource.Capture().Frames;
        Assert.True(frames[^1].Hitch);
        Assert.NotNull(frames[^1].HitchReason);
        Assert.DoesNotContain(frames.Take(frames.Count - 1), frame => frame.Hitch);
    }

    [Fact]
    public void ThreadSamplerSeesTheCallingThread()
    {
        var sampler = OverlayThreadSampler.CreateForCurrentProcess();
        Assert.NotNull(sampler);
        var threads = new List<OverlayThreadSampler.ThreadCpu>();
        var spinUntil = Stopwatch.GetTimestamp() + 20 * Ms;
        while (Stopwatch.GetTimestamp() < spinUntil) { }
        Assert.True(sampler!.Sample(threads));
        var self = OverlayThreadSampler.CurrentThreadId();
        var mine = Assert.Single(threads, thread => thread.ThreadId == self);
        Assert.True(mine.CpuNanoseconds > 10_000_000, $"cpu ns {mine.CpuNanoseconds}");
    }

    [Fact]
    public void DrmFdInfoSumsEnginesOncePerClient()
    {
        var clients = new HashSet<string>();
        var totals = new Dictionary<string, long>();
        const string info = "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t7\ndrm-engine-gfx:\t1000 ns\ndrm-engine-compute:\t50 ns\ndrm-engine-capacity-gfx:\t1\n";
        LinuxDrmGpuUsage.ParseFdInfo(info, clients, totals);
        LinuxDrmGpuUsage.ParseFdInfo(info, clients, totals); // the same client through a dup'd fd
        Assert.Equal(1000, totals["gfx"]);
        Assert.Equal(50, totals["compute"]);
        Assert.False(totals.ContainsKey("capacity-gfx"));
    }
}
