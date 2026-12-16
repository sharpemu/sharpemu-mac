// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.SystemUi;

namespace SharpEmu.Platform.MacOS.Windowing;

/// <summary>What a key press in the game window does for the system UI.</summary>
internal enum MacSystemUiKeyAction
{
    None,
    ToggleMenu,
    Screenshot,
    GpuCapture,
}

/// <summary>
/// The game window's system UI keys, from the one definition the hints read (<see cref="SystemUiKeys"/>): the menu on
/// F6 (the performance overlay keeps F1-F4 here), the screenshot on F5 and the GPU capture on F12, as upstream's SDL
/// window has them. Command chords stay with the menu bar.
/// </summary>
internal static class MacSystemUiKeys
{
    // kVK_F1 ... kVK_F12 (Carbon HIToolbox Events.h).
    private static readonly ushort[] FunctionKeyCodes =
        [0x7A, 0x78, 0x63, 0x76, 0x60, 0x61, 0x62, 0x64, 0x65, 0x6D, 0x67, 0x6F];

    /// <summary>The macOS key code of function key <paramref name="number"/> (1-12).</summary>
    internal static ushort FunctionKeyCode(int number) =>
        number is >= 1 and <= 12
            ? FunctionKeyCodes[number - 1]
            : throw new ArgumentOutOfRangeException(nameof(number), number, "Function keys are F1-F12.");

    internal static MacSystemUiKeyAction Route(ushort keyCode, bool command)
    {
        if (command)
        {
            return MacSystemUiKeyAction.None;
        }

        if (keyCode == FunctionKeyCode(SystemUiKeys.MenuFunctionKey))
        {
            return MacSystemUiKeyAction.ToggleMenu;
        }

        if (keyCode == FunctionKeyCode(SystemUiKeys.ScreenshotFunctionKey))
        {
            return MacSystemUiKeyAction.Screenshot;
        }

        return keyCode == FunctionKeyCode(SystemUiKeys.CaptureFunctionKey)
            ? MacSystemUiKeyAction.GpuCapture
            : MacSystemUiKeyAction.None;
    }
}
