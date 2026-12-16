// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Pad;
using SharpEmu.Libs.SystemUi;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.Pad;

/// <summary>Upstream's <c>UpdateMouseCapture</c>/<c>ReleaseMouse</c> rules, as every window and the split's guest side run them.</summary>
public sealed class MouseCaptureControllerTests
{
    private sealed class Window
    {
        public readonly List<string> Calls = [];
        public readonly List<(int Key, bool Down)> Keys = [];
        public bool HoldSucceeds = true;

        public MouseCaptureController Create() => new(
            () =>
            {
                Calls.Add("hold");
                return HoldSucceeds;
            },
            () => Calls.Add("free"),
            captured => Calls.Add(captured ? "captured" : "released"),
            (key, down) => Keys.Add((key, down)));
    }

    [Fact]
    public void HeldOnlyWhileTheGameWantsItAndTheWindowHasFocus()
    {
        var window = new Window();
        var capture = window.Create();

        capture.Update(gameWants: true, focused: false);
        capture.Update(gameWants: false, focused: true);
        Assert.False(capture.Captured);
        Assert.Empty(window.Calls);

        capture.Update(gameWants: true, focused: true);
        Assert.True(capture.Captured);
        Assert.Equal(["hold", "captured"], window.Calls);

        // No change, no calls.
        capture.Update(gameWants: true, focused: true);
        Assert.Equal(2, window.Calls.Count);
    }

    [Fact]
    public void FocusLossReleasesTheCursorAndEveryMouseButton()
    {
        var window = new Window();
        var capture = window.Create();
        capture.Update(true, true);

        capture.Update(gameWants: true, focused: false);
        Assert.False(capture.Captured);
        Assert.Equal(["hold", "captured", "released", "free"], window.Calls);
        Assert.Equal(KeyboardLayout.MouseButtons.Select(key => (key, false)), window.Keys);
    }

    [Fact]
    public void TheMenuOpeningReleasesItAndClosingHoldsItAgain()
    {
        var window = new Window();
        var capture = window.Create();
        capture.Update(true, true);
        capture.Update(gameWants: false, focused: true);
        Assert.False(capture.Captured);
        capture.Update(gameWants: true, focused: true);
        Assert.True(capture.Captured);
        Assert.Equal(["hold", "captured", "released", "free", "hold", "captured"], window.Calls);
    }

    [Fact]
    public void ACursorThatCannotBeHeldStillCountsAsCapturedAndTheFailureIsCounted()
    {
        var window = new Window { HoldSucceeds = false };
        var capture = window.Create();
        capture.Update(true, true);
        Assert.True(capture.Captured);
        Assert.Equal(1, capture.HoldFailures);
        Assert.Equal(["hold", "captured"], window.Calls);
    }

    [Fact]
    public void AClosedWindowReleasesAndNeverHoldsAgain()
    {
        var window = new Window();
        var capture = window.Create();
        capture.Update(true, true);
        capture.Close();
        Assert.False(capture.Captured);
        capture.Update(true, true);
        Assert.False(capture.Captured);
        Assert.Equal(["hold", "captured", "released", "free"], window.Calls);

        // Closing again (the window's Run and Dispose both close) does nothing.
        capture.Close();
        Assert.Equal(4, window.Calls.Count);
    }

    [Fact]
    public void ReleasingWhileNotHeldDoesNothing()
    {
        var window = new Window();
        var capture = window.Create();
        capture.Release();
        Assert.Empty(window.Calls);
        Assert.Empty(window.Keys);
    }
}

/// <summary>The announcement names this platform's menu key (F6 on macOS, where F3 edits the performance overlay).</summary>
public sealed class MouseLookAnnouncementTests
{
    private sealed class Capture : ISharpEmuLogSink
    {
        public readonly List<string> Lines = [];

        public void Write(in LogEntry entry)
        {
            lock (Lines)
            {
                Lines.Add(entry.Message);
            }
        }
    }

    [Fact]
    public void TheImmersiveMouseAnnouncementNamesThisPlatformsMenuKey()
    {
        var sink = SharpEmuLog.Sink;
        var level = SharpEmuLog.MinimumLevel;
        var capture = new Capture();
        try
        {
            SharpEmuLog.Configure(LogLevel.Info, capture);
            MouseLook.Announce(new InputSettings { ImmersiveMouse = true });
        }
        finally
        {
            SharpEmuLog.Configure(level, sink);
        }

        string line;
        lock (capture.Lines)
        {
            line = Assert.Single(capture.Lines, l => l.StartsWith("Immersive keyboard and mouse", StringComparison.Ordinal));
        }

        Assert.Contains($"system menu ({SystemUiKeys.MenuKeyName})", line);
        if (OperatingSystem.IsMacOS())
        {
            Assert.Contains("(F6)", line);
        }
    }
}
