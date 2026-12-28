// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Logging;

namespace SharpEmu.Libs.Pad;

/// <summary>
/// The window's side of immersive keyboard and mouse (upstream #1244): whether the game wants the cursor held, the
/// window's report of holding it, and the relative motion it reads while it does.
/// </summary>
public static class InputWindow
{
    /// <summary>The window was created: the launch's mouse settings apply, before any live change (as in upstream's window).</summary>
    public static void Attach()
    {
        var settings = LiveInputSettings.Current;
        MouseLook.Configure(settings);
        MouseLook.Announce(settings);
    }

    /// <summary>
    /// Upstream's capture condition without the window's own part (focus): immersive mouse enabled and no system menu or
    /// system dialog taking input.
    /// </summary>
    public static bool GameWantsCapture =>
        MouseLook.Enabled && !SystemDialogInput.MenuActive && !SystemDialogInput.Capturing;

    /// <summary>The window started or stopped holding the cursor.</summary>
    public static void SetCaptured(bool captured) => MouseLook.SetCaptured(captured);

    /// <summary>Relative motion in mouse counts while the cursor is held, with the event's <c>Stopwatch</c> timestamp.</summary>
    public static void AddMotion(float countsX, float countsY, long timestamp) => MouseLook.AddMotion(countsX, countsY, timestamp);
}

/// <summary>
/// Upstream's <c>UpdateMouseCapture</c>/<c>ReleaseMouse</c> as a state machine, so every window runs the same rules. The cursor is held while the game
/// side wants it, the window has focus and the window is open; anything else releases it, and a release lets go of the
/// mouse buttons the game saw pressed. When the window cannot hold the cursor the capture still counts as on (upstream:
/// the mouse still moves the right stick), and the failure is logged and counted.
/// </summary>
public sealed class MouseCaptureController
{
    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");

    private readonly Func<bool> _hold;
    private readonly Action _free;
    private readonly Action<bool> _captured;
    private readonly Action<int, bool> _setKey;
    private bool _closed;
    private long _holdFailures;

    /// <param name="hold">Holds the cursor in the window (hidden, detached from the mouse); false when it could not.</param>
    /// <param name="free">Gives the cursor back.</param>
    /// <param name="captured">Told of every change (<see cref="InputWindow.SetCaptured"/>).</param>
    /// <param name="setKey">Where released mouse buttons go; <see cref="HostWindowInput.SetKey"/> when null.</param>
    public MouseCaptureController(Func<bool> hold, Action free, Action<bool> captured, Action<int, bool>? setKey = null)
    {
        _hold = hold;
        _free = free;
        _captured = captured;
        _setKey = setKey ?? HostWindowInput.SetKey;
    }

    public bool Captured { get; private set; }

    /// <summary>Times the window could not hold the cursor.</summary>
    public long HoldFailures => Interlocked.Read(ref _holdFailures);

    /// <summary>Upstream's condition: the game side wants it and the window has focus (and is still open).</summary>
    public static bool Wanted(bool gameWants, bool focused, bool closed) => gameWants && focused && !closed;

    public void Update(bool gameWants, bool focused)
    {
        var wanted = Wanted(gameWants, focused, _closed);
        if (wanted == Captured)
        {
            return;
        }

        if (!wanted)
        {
            Release();
            return;
        }

        if (!_hold())
        {
            var failures = Interlocked.Increment(ref _holdFailures);
            if (failures <= 4)
            {
                Log.Warn($"The cursor could not be held in the game window for immersive keyboard and mouse ({failures}); the mouse still moves the right stick.");
            }
        }

        Captured = true;
        _captured(true);
    }

    public void Release()
    {
        if (!Captured)
        {
            return;
        }

        Captured = false;
        _captured(false);
        _free();
        foreach (var key in KeyboardLayout.MouseButtons)
        {
            _setKey(key, false);
        }
    }

    /// <summary>The window is going away: released now and never held again.</summary>
    public void Close()
    {
        _closed = true;
        Release();
    }
}
