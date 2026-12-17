// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Platform.MacOS.Windowing;

/// <summary>
/// How the game window takes the screen. By default it activates the app, becomes the key window and enters the
/// configured mode. <c>SHARPEMU_WINDOW_BACKGROUND=1</c> (for automated runs on a Mac someone is using) opens it without
/// activating the app: ordered behind the other windows, never key, always windowed (native fullscreen would take a
/// Space and the screen), so it never takes focus, the cursor or the frontmost app. Presentation is unchanged.
/// </summary>
internal readonly record struct MacWindowActivation(bool Background)
{
    public const string EnvironmentVariable = "SHARPEMU_WINDOW_BACKGROUND";

    public static MacWindowActivation FromEnvironment() =>
        Parse(Environment.GetEnvironmentVariable(EnvironmentVariable));

    /// <summary>"1" or "true" (any case) turns background mode on; unset, empty, "0" or anything else leaves it off.</summary>
    public static MacWindowActivation Parse(string? value) =>
        new(value is not null &&
            (value.Trim() == "1" || string.Equals(value.Trim(), "true", StringComparison.OrdinalIgnoreCase)));

    /// <summary>Whether the app activates itself (<c>activateIgnoringOtherApps:</c>) at start.</summary>
    public bool ActivatesApplication => !Background;

    /// <summary>Whether the window is shown with <c>makeKeyAndOrderFront:</c>; otherwise <c>orderBack:</c>.</summary>
    public bool OrdersFrontAsKey => !Background;

    /// <summary>The window has focus until AppKit first says otherwise only when it was made key.</summary>
    public bool StartsFocused => !Background;

    /// <summary>The mode the window opens in: the configured one, or windowed in background mode.</summary>
    public HostWindowMode OpeningMode(HostWindowMode configured) => Background ? HostWindowMode.Windowed : configured;
}
