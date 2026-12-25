// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Libs.Tests.Diagnostics;

/// <summary>
/// The live A/B controller, schedule and delay probe (SharpEmu.HLE.Diagnostics.LiveAb, LiveSwitches, DiagDelay) on a
/// clock the test drives. The switches used here have no reader in this test process: the encoder barrier (read by
/// Metal render hosts only) and the presenter's delay.
/// </summary>
public sealed class LiveAbTests
{
    private long _now;

    private static long At(double seconds) => (long)(seconds * Stopwatch.Frequency);

    private LiveAbController Controller(string process, string? schedule, StringWriter log, string? control = null) =>
        new(process, schedule is null ? null : LiveSchedule.Parse(schedule), control, 1.0, 0, log, () => _now);

    private static string[] Lines(StringWriter log, string kind) =>
        log.ToString().Split('\n').Where(line => line.StartsWith("[LIVE-AB] " + kind, StringComparison.Ordinal)).ToArray();

    [Fact]
    public void ParsesPairAndSequenceSchedules()
    {
        var pairs = LiveSchedule.Parse("150:20:2:delay.pm4=0|5;SHARPEMU_METAL_V2_ENCODER_BARRIER=fence|0");
        Assert.True(pairs.Pairs);
        Assert.Equal(8, pairs.WindowCount);
        Assert.Equal(["A", "B", "B", "A", "A", "B", "B", "A"],
            Enumerable.Range(0, 8).Select(window => pairs.SlotName(pairs.SlotOf(window))));
        Assert.Equal([1, 0], pairs.Assignments[1].Values);

        var steps = LiveSchedule.Parse("120:10:1:delay.worker_draw=0/500/0/1000");
        Assert.False(steps.Pairs);
        Assert.Equal(4, steps.WindowCount);
        Assert.Equal([0, 500_000, 0, 1_000_000], steps.Assignments[0].Values);
        Assert.Equal("v3", steps.SlotName(steps.SlotOf(3)));
    }

    [Theory]
    [InlineData("150:20:2:SHARPEMU_NO_SUCH=0|1", "is not a live switch")]
    [InlineData("150:20:2:SHARPEMU_METAL_V2_BUFFER_WORD_MESH=0|1", "must not change while the game runs")]
    [InlineData("150:20:2:SHARPEMU_METAL_V2_BUFFER_WORD_CONSTANTS=0|1", "must not change while the game runs")]
    [InlineData("150:20:2:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|2", "is not one of 0|1|fence|event")]
    [InlineData("150:20:2:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|1;delay.pm4=0/5/7", "same form")]
    [InlineData("150:1:2:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|1", "window_s >= 2")]
    [InlineData("150:20:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|1", "expected <start_s>")]
    [InlineData("150:20:2:delay.worker_draw=0|200000", "is not one of microseconds")]
    public void RefusesSchedulesLoudly(string schedule, string reason)
    {
        var exception = Assert.Throws<FormatException>(() => LiveSchedule.Parse(schedule));
        Assert.Contains(reason, exception.Message);
    }

    [Fact]
    public void WorkerSwitchChangesOnlyAtTheWorkersFrameBoundaryAndIsAcknowledged()
    {
        var live = LiveSwitches.EncoderBarrier;
        var initial = live.Value;
        var log = new StringWriter();
        try
        {
            var controller = Controller("gpuhost", "0:3:1:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|event", log);
            var commits = new List<(int Value, long Now)>();
            var owner = new object();
            live.Subscribe(owner, (_, value) => commits.Add((value, _now)));

            _now = At(0);
            controller.Tick();
            // Requested, not committed: the worker has not reached a frame boundary.
            Assert.Equal(initial, live.Value);
            Assert.Single(Lines(log, "begin"));
            for (var frame = 0; frame <= 12; frame++)
            {
                _now = At(frame);
                controller.Tick();
                controller.OnWorkerFrame();
            }

            _now = At(13);
            controller.Tick();
            // A B B A, then the initial value again; B then B changes nothing and runs no subscriber.
            Assert.Equal([(0, At(0)), (2, At(3)), (0, At(9)), (initial, At(12))], commits);
            Assert.Equal(initial, live.Value);
            var acks = Lines(log, "ack");
            Assert.Equal(5, acks.Length);
            Assert.All(acks, line => Assert.Contains(" ok=1 ", line));
            Assert.Contains("w=1 set SHARPEMU_METAL_V2_ENCODER_BARRIER=event ok=1 from=0 frame=4", acks[1]);
            var windows = Lines(log, "window");
            Assert.Equal(4, windows.Length);
            Assert.All(windows, line =>
            {
                Assert.Contains(" source=worker_flips frames=2 mean_ms=1000.000 median_ms=1000.000 ", line);
                Assert.Contains(" acked=1", line);
            });
            Assert.Contains("w=2 label=B round=0 slot=B values=[SHARPEMU_METAL_V2_ENCODER_BARRIER=event]", windows[2]);
            Assert.Single(Lines(log, "restore"));
            GC.KeepAlive(owner);
        }
        finally
        {
            live.SetNow(initial);
        }
    }

    [Fact]
    public void ACommitAfterTheSettleTimeInvalidatesTheWindow()
    {
        var live = LiveSwitches.EncoderBarrier;
        var initial = live.Value;
        var log = new StringWriter();
        try
        {
            var controller = Controller("gpuhost", "0:4:1:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|event", log);
            _now = At(0);
            controller.Tick();
            // The worker's first frame comes 1.5 s in: after the window's settle second.
            _now = At(1.5);
            controller.OnWorkerFrame();
            _now = At(2.5);
            controller.OnWorkerFrame();
            _now = At(4);
            controller.Tick();
            Assert.Contains(" ok=0 ", Lines(log, "ack")[0]);
            Assert.Contains("late=1", Lines(log, "ack")[0]);
            Assert.Contains(" acked=0", Lines(log, "window")[0]);
        }
        finally
        {
            live.SetNow(initial);
        }
    }

    [Fact]
    public void AProcessWithoutAWorkerMeasuresGuestFlipsAndLeavesTheAcknowledgementToTheOwner()
    {
        var live = LiveSwitches.EncoderBarrier;
        var initial = live.Value;
        var log = new StringWriter();
        try
        {
            var controller = Controller("guest", "0:3:1:SHARPEMU_METAL_V2_ENCODER_BARRIER=0|event", log);
            for (var step = 0; step <= 26; step++)
            {
                _now = At(step / 2.0);
                controller.Tick();
                controller.OnGuestFrame();
            }

            Assert.Empty(Lines(log, "ack"));
            Assert.DoesNotContain("[LIVE-AB][ERROR]", log.ToString());
            var windows = Lines(log, "window");
            Assert.Equal(4, windows.Length);
            Assert.All(windows, line =>
            {
                Assert.Contains(" source=guest_flips frames=4 mean_ms=500.000 ", line);
                Assert.Contains(" acked=-", line);
            });
        }
        finally
        {
            live.SetNow(initial);
        }
    }

    [Fact]
    public void DelayStepsApplyAtOnceAndTheWindowCountsTheDelaysPerFrame()
    {
        var live = LiveSwitches.Delays[(int)DelaySite.Present];
        var log = new StringWriter();
        try
        {
            var controller = Controller("gpuhost", "0:3:1:delay.present=0/20", log);
            for (var frame = 0; frame <= 6; frame++)
            {
                _now = At(frame);
                controller.Tick();
                // Three presented frames per frame: the site's count per frame is 3 with the delay, 0 without.
                for (var hit = 0; hit < 3; hit++)
                {
                    DiagDelay.Hit(DelaySite.Present);
                }

                controller.OnWorkerFrame();
            }

            var acks = Lines(log, "ack");
            Assert.Equal(["delay.present=0", "delay.present=20", "delay.present=0"],
                acks.Select(line => line.Split(" set ")[1].Split(' ')[0]));
            Assert.All(acks, line => Assert.Contains(" ok=1 ", line));
            var windows = Lines(log, "window");
            Assert.Equal(2, windows.Length);
            Assert.DoesNotContain("present:", windows[0]);
            Assert.Contains("delay_ms_per_frame=0.000", windows[0]);
            Assert.Contains("delay_per_frame=[present:3.0@20] delay_ms_per_frame=0.060", windows[1]);
            Assert.Equal(0, live.Value);
        }
        finally
        {
            live.SetNow(0);
        }
    }

    [Fact]
    public void HitSpinsTheLiveValueAndCountsOnlyWhenItIsAboveZero()
    {
        var live = LiveSwitches.Delays[(int)DelaySite.Present];
        try
        {
            live.SetNow(0);
            var before = DiagDelay.Count(DelaySite.Present);
            DiagDelay.Hit(DelaySite.Present);
            Assert.Equal(before, DiagDelay.Count(DelaySite.Present));
            live.SetNow(200_000);
            var watch = Stopwatch.StartNew();
            for (var hit = 0; hit < 10; hit++)
            {
                DiagDelay.Hit(DelaySite.Present);
            }

            Assert.True(watch.Elapsed.TotalMilliseconds >= 2.0, $"ten 200 us delays took {watch.Elapsed.TotalMilliseconds} ms");
            Assert.Equal(before + 10, DiagDelay.Count(DelaySite.Present));
        }
        finally
        {
            live.SetNow(0);
        }
    }

    [Fact]
    public void ConfigurationArmsNamedSitesAndRefusesUnknownOnesAndAConflictingAlias()
    {
        var configured = new int[(int)DelaySite.Count];
        var armed = new bool[(int)DelaySite.Count];
        Assert.Null(DiagDelay.Configure("worker_draw:2.5, resolver_job:0", null, "150:20:1:delay.pm4=0|50", null, false, configured, armed));
        Assert.Equal(2500, configured[(int)DelaySite.WorkerDraw]);
        Assert.True(armed[(int)DelaySite.WorkerDraw]);
        Assert.True(armed[(int)DelaySite.ResolverJob]);
        Assert.True(armed[(int)DelaySite.Pm4]);
        Assert.False(armed[(int)DelaySite.Present]);

        Array.Clear(configured);
        Array.Clear(armed);
        Assert.Null(DiagDelay.Configure(null, "3", null, null, false, configured, armed));
        Assert.Equal(3000, configured[(int)DelaySite.WorkerDraw]);

        Assert.Contains("does not name a site", DiagDelay.Configure("worker_drw:5", null, null, null, false, new int[9], new bool[9]));
        Assert.Contains("disagrees with worker_draw",
            DiagDelay.Configure("worker_draw:5", "6", null, null, false, new int[9], new bool[9]));
        Assert.Contains("0 to 100000", DiagDelay.Configure("present:-1", null, null, null, false, new int[9], new bool[9]));

        Array.Clear(armed);
        Assert.Null(DiagDelay.Configure(null, null, null, "/tmp/control", false, configured, armed));
        Assert.All(armed, Assert.True);
    }

    [Fact]
    public void ACommandFileThatCanNoLongerBeReadIsReportedOnceAndTheScheduleRunsOn()
    {
        var path = Path.Combine(Path.GetTempPath(), $"sharpemu-live-{Guid.NewGuid():N}.txt");
        File.WriteAllText(path, "");
        var log = new StringWriter();
        var controller = new LiveAbController("gpuhost", LiveSchedule.Parse("0:3:1:delay.present=0|1"), path, 1.0, 0, log, () => _now);
        try
        {
            File.Delete(path);
            for (var step = 0; step < 5; step++)
            {
                _now = At(step);
                controller.Tick();
            }

            Assert.Single(log.ToString().Split('\n'), line => line.StartsWith("[LIVE-AB][ERROR]", StringComparison.Ordinal) &&
                line.Contains("can no longer be read"));
            Assert.Equal(2, Lines(log, "begin").Length);
        }
        finally
        {
            LiveSwitches.Delays[(int)DelaySite.Present].SetNow(0);
        }
    }

    [Fact]
    public void CommandFileSetsSwitchesAndMeasuresWindows()
    {
        var path = Path.Combine(Path.GetTempPath(), $"sharpemu-live-{Guid.NewGuid():N}.txt");
        File.WriteAllText(path, "# written before the start: not run\nset delay.present=99\n");
        var live = LiveSwitches.Delays[(int)DelaySite.Present];
        var log = new StringWriter();
        try
        {
            var controller = new LiveAbController("guest", null, path, 1.0, 0, log, () => _now);
            controller.Tick();
            Assert.Equal(0, live.Value);
            File.AppendAllText(path, "set delay.present=12.5\nmeasure 2 probe run\nset SHARPEMU_NO_SUCH=1\nset delay.pres");
            _now = At(10);
            controller.Tick();
            Assert.Equal(12_500, live.Value);
            Assert.Contains("ok=0: SHARPEMU_NO_SUCH is not a live switch", log.ToString());
            File.AppendAllText(path, "ent=0\n");
            for (var frame = 1; frame <= 3; frame++)
            {
                _now = At(10 + frame * 0.5);
                controller.OnGuestFrame();
            }

            _now = At(12);
            controller.Tick();
            Assert.Equal(0, live.Value);
            var window = Assert.Single(Lines(log, "window"));
            Assert.Contains(" w=m2 label=probe_run round=- slot=- ", window);
            Assert.Contains(" frames=3 mean_ms=500.000 ", window);
        }
        finally
        {
            live.SetNow(0);
            File.Delete(path);
        }
    }

    // The poll stalls from 3.5 s to 7 s: window 1 (4 s to 8 s, measured from 5 s) begins at 7 s, so two of its three seconds
    // ran under window 0's value.
    [Fact]
    public void AnImmediateSwitchSetAfterTheSettleTimeMakesTheWindowInvalid()
    {
        var live = LiveSwitches.Delays[(int)DelaySite.Present];
        var log = new StringWriter();
        try
        {
            var controller = Controller("gpuhost", "0:4:1:delay.present=0|20", log);
            for (var half = 0; half <= 16; half++)
            {
                _now = At(half / 2.0);
                if (half is < 8 or >= 14)
                {
                    controller.Tick();
                }

                controller.OnWorkerFrame();
            }

            var windows = Lines(log, "window");
            Assert.Contains(" acked=1", Assert.Single(windows, line => line.Contains(" w=0 ")));
            Assert.Contains(" acked=0", Assert.Single(windows, line => line.Contains(" w=1 ")));
            Assert.Contains(Lines(log, "ack"), line => line.Contains(" w=1 ") && line.Contains(" ok=0 ") && line.Contains(" late=1 "));
        }
        finally
        {
            live.SetNow(0);
        }
    }

    [Theory]
    [InlineData(null, 1)]
    [InlineData("", 1)]
    [InlineData("1", 1)]
    [InlineData("ON", 1)]
    [InlineData("0", 0)]
    [InlineData(" off ", 0)]
    public void AFlagIsOnUnlessTurnedOff(string? value, int expected) =>
        Assert.Equal(expected, LiveSwitches.ParseFlagEnvironment("SHARPEMU_DIRECT_FINAL_RECORDS", value));

    [Theory]
    [InlineData("2")]
    [InlineData("no")]
    public void AFlagRefusesAValueItDoesNotKnow(string value) =>
        Assert.Contains($"SHARPEMU_DIRECT_FINAL_RECORDS={value} is not 0 or 1",
            Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParseFlagEnvironment("SHARPEMU_DIRECT_FINAL_RECORDS", value)).Message);

    [Theory]
    [InlineData(null, false, 1)]
    [InlineData(null, true, 2)]
    [InlineData(" ", true, 2)]
    [InlineData("1", true, 1)]
    [InlineData("0", true, 0)]
    [InlineData(" Verify ", false, 2)]
    public void AVerifiedSwitchTakesItsThirdStateFromTheValueOrTheSharedVerifySwitch(string? value, bool verifiesByDefault, int expected) =>
        Assert.Equal(expected, LiveSwitches.ParseVerifiedEnvironment("SHARPEMU_TAKE_OWNED_SHORTCUT", value, verifiesByDefault));

    [Theory]
    [InlineData(null, false, 0)]
    [InlineData("  ", false, 0)]
    [InlineData(null, true, 2)]
    [InlineData("1", false, 1)]
    [InlineData("verify", false, 2)]
    [InlineData("0", true, 0)]
    public void AVerifiedSwitchThatIsOffUnlessAskedForDiffersOnlyWhereNothingIsSaid(string? value, bool verifiesByDefault, int expected) =>
        Assert.Equal(expected, LiveSwitches.ParseVerifiedEnvironment("SHARPEMU_METAL_V2_CALL_READ_POSITION", value, verifiesByDefault, unset: 0));

    [Theory]
    [InlineData("2")]
    [InlineData("check")]
    public void AVerifiedSwitchRefusesAValueItDoesNotKnow(string value) =>
        Assert.Contains($"SHARPEMU_TAKE_OWNED_SHORTCUT={value} is not 0, 1 or verify",
            Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParseVerifiedEnvironment("SHARPEMU_TAKE_OWNED_SHORTCUT", value, verifiesByDefault: false)).Message);
}
