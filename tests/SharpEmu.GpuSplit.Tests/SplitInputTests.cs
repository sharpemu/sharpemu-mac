// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using SharpEmu.GpuRemote;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// Protocol 21: immersive keyboard and mouse and the controller settings across the split (upstream #1244). The window
/// and the pad are in the GPU process (B); <see cref="MouseLook"/>, the system menu and the pad state the guest reads are
/// in the guest process (A).
/// </summary>
[Collection(SplitCollection.Name)]
public sealed class SplitInputTests
{
    private static InputSettings Settings(bool immersiveMouse, int sensitivity = 100) => new()
    {
        ImmersiveMouse = immersiveMouse,
        MouseSensitivity = sensitivity,
    };

    [MacOSFact]
    public void TheGameSidesCaptureWishReachesTheWindowAndFollowsTheSettings()
    {
        using var split = new InProcessSplit();
        try
        {
            LiveInputSettings.Apply(Settings(immersiveMouse: true), sendToLauncher: false);
            split.Session.Input.Start();
            Wait.Until(() => split.Host.InputWindowSink.GameWantsCapture, "the capture wish in the GPU process");

            // Immersive mouse turned off (the in-game menu or the launcher): the window lets go.
            LiveInputSettings.Apply(Settings(immersiveMouse: false), sendToLauncher: false);
            split.Session.Input.Poll();
            Wait.Until(() => !split.Host.InputWindowSink.GameWantsCapture, "the release in the GPU process");
        }
        finally
        {
            split.Session.Input.Stop();
            LiveInputSettings.Apply(new InputSettings(), sendToLauncher: false);
        }
    }

    [MacOSFact]
    public void TheGuestSideCountsTheMouseAsHeldOnlyWithTheWindowsFocus()
    {
        using var split = new InProcessSplit();
        try
        {
            LiveInputSettings.Apply(Settings(immersiveMouse: true), sendToLauncher: false);
            HostWindowInput.SetFocused(false);
            split.Session.Input.Start();
            Assert.False(split.Session.Input.Captured);

            // B reports focus with its input records; A applies upstream's rule with it at once.
            HostWindowInput.SetFocused(true);
            split.Session.Input.Poll();
            Assert.True(split.Session.Input.Captured);

            split.Session.Input.Stop();
            Assert.False(split.Session.Input.Captured);
        }
        finally
        {
            split.Session.Input.Stop();
            LiveInputSettings.Apply(new InputSettings(), sendToLauncher: false);
        }
    }

    [MacOSFact]
    public void TheWindowsMotionCrossesSummedWithItsEventTime()
    {
        using var split = new InProcessSplit();
        var sink = split.Host.InputWindowSink;
        long now = 1_000_000;
        sink.Clock = () => now;
        var eventTime = Stopwatch.GetTimestamp();

        sink.AddMotion(3, -1, eventTime - 10);
        Wait.Until(() => split.Session.Input.MotionTaken == 1, "the first record");
        Wait.Until(() => Interlocked.Read(ref sink.MotionRecordsSent) == 1, "the first record counted as sent");
        // Within the rate limit: summed, held back.
        sink.AddMotion(2, 4, eventTime - 5);
        sink.AddMotion(1.5f, 0.5f, eventTime);
        sink.Poll(now);
        Assert.Equal(1, Interlocked.Read(ref sink.MotionRecordsSent));

        now += SplitInputWindow.MotionIntervalTicks;
        sink.Poll(now);
        Wait.Until(() => split.Session.Input.MotionTaken == 2, "the summed record");
        Assert.Equal(0, split.Session.Input.MotionRejected);
    }

    [MacOSFact]
    public void AWishWaitingOnAFullRingHoldsNoOtherCallerReachesBAndTheNewestWishArrivesLast()
    {
        using var split = new InProcessSplit();
        var input = split.Session.Input;
        var sink = split.Host.InputWindowSink;
        try
        {
            LiveInputSettings.Apply(Settings(immersiveMouse: false), sendToLauncher: false);
            HostWindowInput.SetFocused(true);
            input.Start();
            // Start sends the first wish (released); count from after it.
            Fence(split);
            var wanted = Interlocked.Read(ref sink.CaptureWantedTaken);
            var released = Interlocked.Read(ref sink.CaptureReleasedTaken);

            Thread first;
            // Holding the ring writer's gate is what a full ring looks like to a writer: its write waits.
            lock (split.Session.Writer.Gate)
            {
                LiveInputSettings.Apply(Settings(immersiveMouse: true), sendToLauncher: false);
                first = StartThread(input.Poll);
                Wait.Until(() => IsWaiting(first), "the wish's write waiting on the ring");

                // The menu thread's next polls, the capture state and Stop's lock are not held up by that write. The
                // wishes made meanwhile (off, on, off) are superseded by the newest, which the writer sends next.
                var second = StartThread(() =>
                {
                    foreach (var immersive in new[] { false, true, false })
                    {
                        LiveInputSettings.Apply(Settings(immersiveMouse: immersive), sendToLauncher: false);
                        input.Poll();
                        _ = input.Captured;
                    }
                });
                Wait.Until(() => !second.IsAlive, "more polls while the first write waits");
            }

            first.Join();
            Fence(split);
            // The wish taken for the waiting write reached B (one "wanted"), then the newest (one "released"); the
            // wishes made while it waited were not written one by one.
            Assert.Equal(wanted + 1, Interlocked.Read(ref sink.CaptureWantedTaken));
            Assert.Equal(released + 1, Interlocked.Read(ref sink.CaptureReleasedTaken));
            Assert.False(sink.GameWantsCapture);
        }
        finally
        {
            input.Stop();
            LiveInputSettings.Apply(new InputSettings(), sendToLauncher: false);
        }
    }

    [MacOSFact]
    public void TheWindowThreadNeverWaitsOnAFullRingAndTheMotionMeanwhileArrivesSummedOnce()
    {
        using var split = new InProcessSplit();
        var sink = split.Host.InputWindowSink;
        long now = 1_000_000;
        sink.Clock = () => Interlocked.Read(ref now);
        var eventTime = Stopwatch.GetTimestamp();

        // Holding the ring writer's gate is what a full ring (or another writer waiting on one) looks like.
        lock (split.Host.Writer.Gate)
        {
            // The first motion with no write in progress: the window thread hands it over and returns.
            var window = StartThread(() => sink.AddMotion(3, -1, eventTime - 10));
            Wait.Until(() => !window.IsAlive, "the window thread back from the first motion while the ring is full");
            Wait.Until(() => sink.LastMotion.EventCount == 1, "the first record taken for the ring");

            // More events past the rate limit, and a window pass with a controller to announce, while that record waits.
            Interlocked.Add(ref now, SplitInputWindow.MotionIntervalTicks);
            window = StartThread(() =>
            {
                sink.AddMotion(2, 4, eventTime - 5);
                sink.AddMotion(1, 2, eventTime);
                sink.Poll(0);
            });
            Wait.Until(() => !window.IsAlive, "the window thread back from more motion while the ring is full");
            Assert.Equal(0, Interlocked.Read(ref sink.MotionRecordsSent));
        }

        Wait.Until(() => Interlocked.Read(ref sink.MotionRecordsSent) == 2, "both motion records once the ring has room");
        Wait.Until(() => split.Session.Input.MotionTaken == 2, "both motion records in the guest process");
        var summed = sink.LastMotion;
        Assert.Equal((3f, 6f, 2u), (summed.CountsX, summed.CountsY, summed.EventCount));
        Assert.Equal(0, split.Session.Input.MotionRejected);
    }

    [MacOSFact]
    public void RecordsArrivingAfterStopReachNeitherMouseLookNorTheControllerSettings()
    {
        using var split = new InProcessSplit();
        var sink = split.Host.InputWindowSink;
        var input = split.Session.Input;
        try
        {
            input.Start();
            input.Stop();

            sink.AddMotion(3, -1, Stopwatch.GetTimestamp());
            Wait.Until(() => input.MotionTaken + Interlocked.Read(ref input.LateRecords) == 1, "the motion record");
            Assert.Equal(0, input.MotionTaken);

            LiveInputSettings.SetActiveController("4743000000000000000000000000ab01", "DualSense");
            sink.Poll(0);
            Wait.Until(() => input.ControllerTaken + Interlocked.Read(ref input.LateRecords) == 2, "the controller notice");
            Assert.Equal(0, input.ControllerTaken);
        }
        finally
        {
            LiveInputSettings.SetActiveController(null, null);
            LiveInputSettings.Apply(new InputSettings(), sendToLauncher: false);
        }
    }

    // B reads its ring in order: once a settings record written after them is applied, every record before it was too.
    private static void Fence(InProcessSplit split)
    {
        var sink = split.Host.InputWindowSink;
        var applied = Interlocked.Read(ref sink.SettingsApplied);
        split.Session.Input.SendSettings(LiveInputSettings.Current);
        Wait.Until(() => Interlocked.Read(ref sink.SettingsApplied) == applied + 1, "a record after the earlier ones");
    }

    private static Thread StartThread(Action action)
    {
        var thread = new Thread(() => action()) { IsBackground = true };
        thread.Start();
        return thread;
    }

    private static bool IsWaiting(Thread thread) => (thread.ThreadState & System.Threading.ThreadState.WaitSleepJoin) != 0;

    [MacOSFact]
    public void TheControllerBReadsIsAnnouncedOnceAndOnEveryChange()
    {
        using var split = new InProcessSplit();
        var sink = split.Host.InputWindowSink;
        try
        {
            LiveInputSettings.SetActiveController("4743000000000000000000000000ab01", "DualSense\tWireless");
            sink.Poll(0);
            sink.Poll(0);
            Wait.Until(() => split.Session.Input.ControllerTaken == 1, "the controller in the guest process");
            Assert.Equal(1, Interlocked.Read(ref sink.NoticesQueued));

            // Both sides share one LiveInputSettings here, so the guest side's take has replaced the controller with
            // the cleaned name it was sent. That is the controller already announced, not a change.
            Assert.Equal("DualSense Wireless", LiveInputSettings.Controller!.Name);
            sink.Poll(0);
            Assert.Equal(1, Interlocked.Read(ref sink.NoticesQueued));
            Assert.Equal(1, split.Session.Input.ControllerTaken);

            LiveInputSettings.SetActiveController(null, null);
            sink.Poll(0);
            Wait.Until(() => split.Session.Input.ControllerTaken == 2, "no controller in the guest process");
            Assert.Null(LiveInputSettings.Controller);
            Assert.Equal(0, split.Session.Input.ControllerRejected);
        }
        finally
        {
            LiveInputSettings.SetActiveController(null, null);
        }
    }

    [MacOSFact]
    public void AMenuChangeWithoutALauncherReachesTheGpuProcess()
    {
        using var split = new InProcessSplit();
        try
        {
            split.Session.Input.Start();
            Assert.False(LiveInputSettings.HasLauncherChannel);
            var applied = Interlocked.Read(ref split.Host.InputWindowSink.SettingsApplied);

            // What SystemMenu does for a dead-zone or mouse change.
            LiveInputSettings.Apply(Settings(immersiveMouse: true, sensitivity: 250), sendToLauncher: true);
            Wait.Until(() => Interlocked.Read(ref split.Host.InputWindowSink.SettingsApplied) == applied + 1, "the settings in the GPU process");
            Assert.Equal(250, LiveInputSettings.Current.MouseSensitivity);
            Assert.Equal(1, split.Session.Input.SettingsSent);

            // A change B applied itself (from a launcher's channel) is not sent back.
            LiveInputSettings.Apply(Settings(immersiveMouse: false), sendToLauncher: false);
            Assert.Equal(1, split.Session.Input.SettingsSent);
        }
        finally
        {
            split.Session.Input.Stop();
            LiveInputSettings.Apply(new InputSettings(), sendToLauncher: false);
        }
        Assert.Null(LiveInputSettings.PeerForwarder);
    }

    [MacOSFact]
    public void ACaptureControlOtherThanZeroOrOneIsRefused()
    {
        using var split = new InProcessSplit();
        var sink = split.Host.InputWindowSink;
        sink.TakeCapture(1);
        Assert.True(sink.GameWantsCapture);
        sink.TakeCapture(7);
        Assert.False(sink.GameWantsCapture);
        Assert.Equal(1, Interlocked.Read(ref sink.CaptureRejected));

        sink.TakeCapture(1);
        sink.PeerLost();
        Assert.False(sink.GameWantsCapture);
    }

    // ---- Record checks (pure) ----

    private static byte[] Motion(float x, float y, long nanoseconds, uint events = 1)
    {
        var message = new MouseMotionMessage { CountsX = x, CountsY = y, TimestampNanoseconds = nanoseconds, EventCount = events };
        return GpuSplitWire.Bytes(in message).ToArray();
    }

    [Fact]
    public void AGoodMotionRecordIsTakenWithItsTimeNeverInTheFuture()
    {
        var now = SplitClock.FromNanoseconds(5_000_000_000);
        Assert.True(SplitInput.TryReadMotion(Motion(4, -2, 4_000_000_000), now, out var x, out var y, out var timestamp, out _));
        Assert.Equal((4f, -2f), (x, y));
        Assert.Equal(SplitClock.FromNanoseconds(4_000_000_000), timestamp);

        // A hair ahead of this read of the same clock: clamped to now.
        Assert.True(SplitInput.TryReadMotion(Motion(1, 1, 5_000_100_000), now, out _, out _, out timestamp, out _));
        Assert.Equal(now, timestamp);
    }

    public static TheoryData<byte[], string> BadMotion => new()
    {
        { Motion(1, 1, 1)[..^1], "bytes" },
        { Motion(float.NaN, 1, 1), "not finite" },
        { Motion(1, float.PositiveInfinity, 1), "not finite" },
        { Motion(MouseMotionMessage.MaxCounts * 2, 1, 1), "exceed" },
        { Motion(1, 1, 1, events: 0), "no events" },
        { Motion(1, 1, 0), "uptime" },
        { Motion(1, 1, 7_000_000_000), "ahead" },
    };

    [Theory]
    [MemberData(nameof(BadMotion))]
    public void ABadMotionRecordIsRefused(byte[] payload, string reason)
    {
        Assert.False(SplitInput.TryReadMotion(payload, SplitClock.FromNanoseconds(5_000_000_000), out _, out _, out _, out var error));
        Assert.Contains(reason, error);
    }

    [Theory]
    [InlineData("", true, null, null)]
    [InlineData("4743abcd\tDualSense Wireless Controller", true, "4743abcd", "DualSense Wireless Controller")]
    [InlineData("4743abcd\t", true, "4743abcd", "")]
    [InlineData("\tname", false, null, null)]
    [InlineData("4743abcd", false, null, null)]
    [InlineData("4743\tna\tme", false, null, null)]
    [InlineData("47 43\tname", false, null, null)]
    [InlineData("4743\tna\nme", false, null, null)]
    public void TheControllerNoticeIsOneGuidAndOneName(string text, bool ok, string? guid, string? name)
    {
        Assert.Equal(ok, SplitInput.TryParseController(text, out var readGuid, out var readName, out _));
        Assert.Equal(guid, readGuid);
        Assert.Equal(name, readName);
    }

    [Fact]
    public void AControllerNoticeIsCutAndCleanedToWhatAAccepts()
    {
        var text = SplitInputWindow.FormatController(new LiveInputSettings.ActiveController("4743ab", "Pad\twith\ntabs" + new string('é', 300)));
        Assert.True(SplitInput.TryParseController(text, out var guid, out var name, out _));
        Assert.Equal("4743ab", guid);
        Assert.StartsWith("Pad with tabs", name);
        Assert.True(Encoding.UTF8.GetByteCount(name!) <= SplitInput.MaxControllerNameBytes);
        Assert.Equal(string.Empty, SplitInputWindow.FormatController(null));
    }

    private static byte[] SettingsRecord(byte[] json, uint? length = null)
    {
        var header = new InputSettingsMessage { Length = length ?? (uint)json.Length };
        return [.. GpuSplitWire.Bytes(in header), .. json];
    }

    [Fact]
    public void ASettingsRecordRoundTrips()
    {
        var sent = Settings(immersiveMouse: true, sensitivity: 175);
        Assert.True(SplitInputWindow.TryReadSettings(SettingsRecord(Encoding.UTF8.GetBytes(sent.Serialize())), out var settings, out _));
        Assert.True(settings.ImmersiveMouse);
        Assert.Equal(175, settings.MouseSensitivity);
    }

    public static TheoryData<byte[], string> BadSettings => new()
    {
        { new byte[4], "header" },
        { SettingsRecord("{}"u8.ToArray(), length: 3), "holds" },
        { SettingsRecord([], length: InputSettingsMessage.MaxBytes + 1), "cap" },
        { SettingsRecord([0xC3, 0x28]), "UTF-8" },
        { SettingsRecord("not json"u8.ToArray()), "not input settings" },
        { SettingsRecord("null"u8.ToArray()), "not input settings" },
        { SettingsRecord([]), "not input settings" },
    };

    [Theory]
    [MemberData(nameof(BadSettings))]
    public void ABadSettingsRecordIsRefusedAndNothingApplies(byte[] payload, string reason)
    {
        Assert.False(SplitInputWindow.TryReadSettings(payload, out _, out var error));
        Assert.Contains(reason, error);
    }

    [Fact]
    public void MotionIsSummedAcrossRecordsWithoutLosingDisplacement()
    {
        var coalescer = new MouseMotionCoalescer(minIntervalTicks: 10);
        coalescer.Add(MouseMotionMessage.MaxCounts, 0, 100);
        coalescer.Add(5, -2, 120);
        coalescer.Add(float.NaN, 1, 130);
        Assert.True(coalescer.TryTake(200, out var first));
        Assert.Equal((MouseMotionMessage.MaxCounts, -2f, 2u), (first.CountsX, first.CountsY, first.EventCount));
        Assert.Equal(SplitClock.ToNanoseconds(120), first.TimestampNanoseconds);

        // The clamped remainder waits for the interval and goes in the next record.
        Assert.False(coalescer.TryTake(205, out _));
        Assert.True(coalescer.Pending);
        Assert.True(coalescer.TryTake(210, out var rest));
        Assert.Equal((5f, 0f), (rest.CountsX, rest.CountsY));

        coalescer.Add(1, 1, 300);
        coalescer.Clear();
        Assert.False(coalescer.TryTake(1_000, out _));
    }

    [Fact]
    public void TheKeyboardProfileCrossesWithThePadState()
    {
        var state = new HostGamepadState(
            true, (HostGamepadButtons)(1u << 19 | 1u << 20), 1, 2, 3, 4, 5, 6,
            HostGamepadType.DualSense, BatteryPercent: 80, InputProfile: 3);
        var back = SplitConvert.FromWire(SplitConvert.ToWire(state));
        Assert.Equal(3, back.InputProfile);
        Assert.Equal(state.Buttons, back.Buttons);
        Assert.Equal(80, back.BatteryPercent);
    }
}
