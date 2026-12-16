// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Pad;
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
