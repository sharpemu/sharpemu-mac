// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.SystemUi;

/// <summary>What the system menu asks of the window it is drawn in: fullscreen and the performance overlay.</summary>
public interface ISystemMenuHost
{
    void ToggleFullscreen();

    bool IsFullscreen { get; }

    void TogglePerformanceOverlay();

    bool PerformanceOverlayEnabled { get; }
}

/// <summary>
/// The window's side of the system UI: what a host window reports (its keys, pointer, display scale) and what it asks
/// (whether the menu is open). In one process the window talks to <see cref="SystemMenu"/> and
/// <see cref="Screenshots"/> directly (<see cref="LocalSystemUiWindow"/>); under the two-process split the window
/// lives in the GPU process and its sink sends each event to the guest process, where the menu runs.
/// </summary>
public interface ISystemUiWindowSink
{
    void Attach(Action toggleFullscreen, Func<bool> isFullscreen);

    void Detach();

    void Poll(long timestamp);

    bool IsMenuOpen { get; }

    void ToggleMenu();

    void TakeScreenshot(ScreenshotTrigger trigger);

    void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight);

    void SetHostDisplayScale(float scale);
}

/// <summary>
/// What a host window calls. It keeps the window's attachment and display scale, so a sink installed after the window
/// attached (the split's GPU process installs its own when the session starts) is attached to it at once.
/// </summary>
public static class SystemUiWindow
{
    private static readonly object Gate = new();
    private static ISystemUiWindowSink _sink = LocalSystemUiWindow.Instance;
    private static (Action Toggle, Func<bool> IsFullscreen)? _attached;
    private static float _scale;

    public static ISystemUiWindowSink Sink
    {
        get => Volatile.Read(ref _sink);
        set
        {
            lock (Gate)
            {
                var next = value ?? LocalSystemUiWindow.Instance;
                if (ReferenceEquals(next, _sink))
                {
                    return;
                }

                if (_attached is { } attached)
                {
                    _sink.Detach();
                    next.Attach(attached.Toggle, attached.IsFullscreen);
                }

                if (_scale > 0)
                {
                    next.SetHostDisplayScale(_scale);
                }

                Volatile.Write(ref _sink, next);
            }
        }
    }

    public static void Attach(Action toggleFullscreen, Func<bool> isFullscreen)
    {
        lock (Gate)
        {
            _attached = (toggleFullscreen, isFullscreen);
            _sink.Attach(toggleFullscreen, isFullscreen);
        }
    }

    public static void Detach()
    {
        lock (Gate)
        {
            _attached = null;
            _sink.Detach();
        }
    }

    public static void SetHostDisplayScale(float scale)
    {
        if (!(scale > 0) || float.IsInfinity(scale))
        {
            return;
        }

        lock (Gate)
        {
            _scale = scale;
            _sink.SetHostDisplayScale(scale);
        }
    }

    public static void Poll(long timestamp) => Sink.Poll(timestamp);

    public static bool IsMenuOpen => Sink.IsMenuOpen;

    public static void ToggleMenu() => Sink.ToggleMenu();

    public static void TakeScreenshot(ScreenshotTrigger trigger) => Sink.TakeScreenshot(trigger);

    public static void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight) =>
        Sink.Pointer(action, x, y, windowWidth, windowHeight);
}

/// <summary>The window and the menu in one process.</summary>
public sealed class LocalSystemUiWindow : ISystemUiWindowSink
{
    public static readonly LocalSystemUiWindow Instance = new();

    private LocalSystemUiWindow()
    {
    }

    public void Attach(Action toggleFullscreen, Func<bool> isFullscreen) =>
        SystemMenu.AttachWindow(toggleFullscreen, isFullscreen);

    public void Detach() => SystemMenu.DetachWindow();

    public void Poll(long timestamp) => SystemMenu.Poll(timestamp);

    public bool IsMenuOpen => SystemMenu.IsOpen;

    public void ToggleMenu() => SystemMenu.Toggle();

    public void TakeScreenshot(ScreenshotTrigger trigger) => Screenshots.Take(trigger);

    public void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight) =>
        SystemMenu.Pointer(action, x, y, windowWidth, windowHeight);

    public void SetHostDisplayScale(float scale) => OverlayStyle.HostDisplayScale = scale;
}

/// <summary>The window of this process, with this process's performance overlay.</summary>
internal sealed class LocalSystemMenuHost(Action toggleFullscreen, Func<bool> isFullscreen) : ISystemMenuHost
{
    public void ToggleFullscreen() => toggleFullscreen();

    public bool IsFullscreen => isFullscreen();

    public void TogglePerformanceOverlay() => PerfOverlay.Toggle();

    public bool PerformanceOverlayEnabled => PerfOverlay.Enabled;
}
