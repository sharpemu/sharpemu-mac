// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.VideoOut;

/// <summary>
/// What the system UI (pause menu, screenshots) asks of the presenter that owns the window: read back the next
/// presented frame, and show a still frame in place of the guest's while the game is paused. A backend registers its
/// implementation in <see cref="PresenterFrameCapture.Service"/> when its presenter starts.
/// </summary>
public interface IPresenterFrameCapture
{
    /// <summary>
    /// Reads back the next presented frame (with the overlay as shown) and calls <paramref name="callback"/> once
    /// with it, or with null when it cannot be read; a callback added twice is called once per addition.
    /// </summary>
    void RequestFrameCapture(Action<CapturedFrame?> callback);

    /// <summary>Withdraws a callback <see cref="RequestFrameCapture"/> has not called yet.</summary>
    void CancelFrameCapture(Action<CapturedFrame?> callback);

    /// <summary>
    /// Shows <paramref name="frame"/> (with the system overlay layers only) instead of the guest's frames until it
    /// is called with null.
    /// </summary>
    void ShowPausedFrame(PausedFrame? frame);
}

/// <summary>
/// The system UI's way to the presenter. With no presenter service registered (a backend that has not implemented
/// frame read-back), a capture request is answered at once with no frame, which the screenshot notice reports as not
/// saved and the pause menu shows over its plain backdrop, and each refusal is logged.
/// </summary>
public static class PresenterFrameCapture
{
    private static IPresenterFrameCapture? _service;
    private static int _reportedCapture;
    private static int _reportedPausedFrame;

    /// <summary>The presenter's implementation; null until a backend that supports it registers.</summary>
    public static IPresenterFrameCapture? Service
    {
        get => Volatile.Read(ref _service);
        set => Volatile.Write(ref _service, value);
    }

    public static void RequestFrameCapture(Action<CapturedFrame?> callback)
    {
        if (Service is { } service)
        {
            service.RequestFrameCapture(callback);
            return;
        }

        if (Interlocked.Exchange(ref _reportedCapture, 1) == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][WARN] system_ui.capture_unavailable: this graphics backend cannot read back presented frames; " +
                "screenshots are not saved and the pause menu has no game backdrop.");
        }

        callback(null);
    }

    public static void CancelFrameCapture(Action<CapturedFrame?> callback) => Service?.CancelFrameCapture(callback);

    public static void ShowPausedFrame(PausedFrame? frame)
    {
        if (Service is { } service)
        {
            service.ShowPausedFrame(frame);
            return;
        }

        if (frame is not null && Interlocked.Exchange(ref _reportedPausedFrame, 1) == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][WARN] system_ui.paused_frame_unavailable: this graphics backend cannot show a still frame; " +
                "the last guest frame stays on screen behind the pause menu.");
        }
    }
}
