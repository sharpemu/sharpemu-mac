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
/// (whether the menu is open).
/// </summary>
public static class SystemUiWindow
{
    public static void Attach(Action toggleFullscreen, Func<bool> isFullscreen) =>
        SystemMenu.AttachWindow(toggleFullscreen, isFullscreen);

    public static void Detach() => SystemMenu.DetachWindow();

    public static void SetHostDisplayScale(float scale)
    {
        if (scale > 0 && !float.IsInfinity(scale))
        {
            OverlayStyle.HostDisplayScale = scale;
        }
    }

    public static void Poll(long timestamp) => SystemMenu.Poll(timestamp);

    public static bool IsMenuOpen => SystemMenu.IsOpen;

    public static void ToggleMenu() => SystemMenu.Toggle();

    public static void TakeScreenshot(ScreenshotTrigger trigger) => Screenshots.Take(trigger);

    public static void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight) =>
        SystemMenu.Pointer(action, x, y, windowWidth, windowHeight);
}

/// <summary>The game window with the performance overlay.</summary>
internal sealed class LocalSystemMenuHost(Action toggleFullscreen, Func<bool> isFullscreen) : ISystemMenuHost
{
    public void ToggleFullscreen() => toggleFullscreen();

    public bool IsFullscreen => isFullscreen();

    public void TogglePerformanceOverlay() => PerfOverlay.Toggle();

    public bool PerformanceOverlayEnabled => PerfOverlay.Enabled;
}
