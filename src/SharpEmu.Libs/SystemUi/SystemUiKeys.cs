// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.SystemUi;

/// <summary>
/// The keyboard keys of the system UI, in one place: the window that routes them and every hint or notice that names
/// them read these, so what the player is told is the key that works. On macOS the performance overlay keeps F1-F4
/// (F1 toggle, F2 preset, F3 edit, F4 pause), so the system menu moves from upstream's F3 to F6 there.
/// </summary>
public static class SystemUiKeys
{
    /// <summary>The function key (1-12) that opens and closes the system menu on this platform.</summary>
    public static int MenuFunctionKey { get; } = MenuFunctionKeyFor(OperatingSystem.IsMacOS());

    /// <summary>The function key that takes a screenshot.</summary>
    public const int ScreenshotFunctionKey = 5;

    /// <summary>The function key that requests a GPU capture of the next frame.</summary>
    public const int CaptureFunctionKey = 12;

    public static string MenuKeyName => KeyName(MenuFunctionKey);

    public static string ScreenshotKeyName => KeyName(ScreenshotFunctionKey);

    public static string CaptureKeyName => KeyName(CaptureFunctionKey);

    internal static int MenuFunctionKeyFor(bool macOS) => macOS ? 6 : 3;

    internal static string KeyName(int functionKey) => $"F{functionKey}";
}
