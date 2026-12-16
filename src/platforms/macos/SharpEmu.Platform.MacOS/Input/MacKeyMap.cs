// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Pad;

namespace SharpEmu.Platform.MacOS.Input;

/// <summary>
/// Virtual key codes from Carbon's <c>Events.h</c> (<c>kVK_*</c>), the values
/// AppKit reports in <c>-[NSEvent keyCode]</c>. They are positional ANSI codes,
/// independent of the active keyboard layout.
/// </summary>
internal static class MacVirtualKeyCode
{
    public const ushort A = 0x00;
    public const ushort S = 0x01;
    public const ushort D = 0x02;
    public const ushort F = 0x03;
    public const ushort H = 0x04;
    public const ushort G = 0x05;
    public const ushort Z = 0x06;
    public const ushort X = 0x07;
    public const ushort C = 0x08;
    public const ushort V = 0x09;
    public const ushort IsoSection = 0x0A;
    public const ushort B = 0x0B;
    public const ushort Q = 0x0C;
    public const ushort W = 0x0D;
    public const ushort E = 0x0E;
    public const ushort R = 0x0F;
    public const ushort Y = 0x10;
    public const ushort T = 0x11;
    public const ushort Digit1 = 0x12;
    public const ushort Digit2 = 0x13;
    public const ushort Digit3 = 0x14;
    public const ushort Digit4 = 0x15;
    public const ushort Digit6 = 0x16;
    public const ushort Digit5 = 0x17;
    public const ushort Equal = 0x18;
    public const ushort Digit9 = 0x19;
    public const ushort Digit7 = 0x1A;
    public const ushort Minus = 0x1B;
    public const ushort Digit8 = 0x1C;
    public const ushort Digit0 = 0x1D;
    public const ushort RightBracket = 0x1E;
    public const ushort O = 0x1F;
    public const ushort U = 0x20;
    public const ushort LeftBracket = 0x21;
    public const ushort I = 0x22;
    public const ushort P = 0x23;
    public const ushort Return = 0x24;
    public const ushort L = 0x25;
    public const ushort J = 0x26;
    public const ushort Quote = 0x27;
    public const ushort K = 0x28;
    public const ushort Semicolon = 0x29;
    public const ushort Backslash = 0x2A;
    public const ushort Comma = 0x2B;
    public const ushort Slash = 0x2C;
    public const ushort N = 0x2D;
    public const ushort M = 0x2E;
    public const ushort Period = 0x2F;
    public const ushort Tab = 0x30;
    public const ushort Space = 0x31;
    public const ushort Grave = 0x32;
    public const ushort Delete = 0x33;
    public const ushort Escape = 0x35;
    public const ushort RightCommand = 0x36;
    public const ushort Command = 0x37;
    public const ushort Shift = 0x38;
    public const ushort CapsLock = 0x39;
    public const ushort Option = 0x3A;
    public const ushort Control = 0x3B;
    public const ushort RightShift = 0x3C;
    public const ushort RightOption = 0x3D;
    public const ushort RightControl = 0x3E;
    public const ushort F17 = 0x40;
    public const ushort KeypadDecimal = 0x41;
    public const ushort KeypadMultiply = 0x43;
    public const ushort KeypadPlus = 0x45;
    public const ushort KeypadClear = 0x47;
    public const ushort KeypadDivide = 0x4B;
    public const ushort KeypadEnter = 0x4C;
    public const ushort KeypadMinus = 0x4E;
    public const ushort F18 = 0x4F;
    public const ushort F19 = 0x50;
    public const ushort Keypad0 = 0x52;
    public const ushort Keypad1 = 0x53;
    public const ushort Keypad2 = 0x54;
    public const ushort Keypad3 = 0x55;
    public const ushort Keypad4 = 0x56;
    public const ushort Keypad5 = 0x57;
    public const ushort Keypad6 = 0x58;
    public const ushort Keypad7 = 0x59;
    public const ushort F20 = 0x5A;
    public const ushort Keypad8 = 0x5B;
    public const ushort Keypad9 = 0x5C;
    public const ushort F5 = 0x60;
    public const ushort F6 = 0x61;
    public const ushort F7 = 0x62;
    public const ushort F3 = 0x63;
    public const ushort F8 = 0x64;
    public const ushort F9 = 0x65;
    public const ushort F11 = 0x67;
    public const ushort F13 = 0x69;
    public const ushort F16 = 0x6A;
    public const ushort F14 = 0x6B;
    public const ushort F10 = 0x6D;
    public const ushort ContextualMenu = 0x6E;
    public const ushort F12 = 0x6F;
    public const ushort F15 = 0x71;
    public const ushort Help = 0x72;
    public const ushort Home = 0x73;
    public const ushort PageUp = 0x74;
    public const ushort ForwardDelete = 0x75;
    public const ushort F4 = 0x76;
    public const ushort End = 0x77;
    public const ushort F2 = 0x78;
    public const ushort PageDown = 0x79;
    public const ushort F1 = 0x7A;
    public const ushort LeftArrow = 0x7B;
    public const ushort RightArrow = 0x7C;
    public const ushort DownArrow = 0x7D;
    public const ushort UpArrow = 0x7E;
}

/// <summary>
/// macOS keycode to Win32-style virtual key translation for the native host window. The virtual keys are the ones
/// the launcher records when a key is bound (<c>ControllerMapping.VirtualKey</c>, from Avalonia's positional
/// <c>PhysicalKey</c>) and <see cref="SharpEmu.Libs.Pad.KeyboardLayout"/> matches, so every key the keyboard page can
/// bind reaches the guest: letters, digits, space, punctuation, F1-F20, navigation, the keypad and both sides of
/// each modifier. Positional like the launcher's capture: the key in the same place gives the same virtual key
/// whatever the keyboard layout. Keys a Mac keyboard does not have (F21-F24, Print Screen, Scroll Lock, Pause: a PC
/// keyboard reports those as F13-F15 on macOS) have no entry. Pure logic, no AppKit, unit tested.
/// </summary>
internal static class MacKeyMap
{
    // kVK_* to virtual key. A table rather than a switch so the test can walk it.
    internal static IReadOnlyList<(ushort KeyCode, int VirtualKey)> Entries { get; } =
    [
        (MacVirtualKeyCode.A, 0x41),
        (MacVirtualKeyCode.S, 0x53),
        (MacVirtualKeyCode.D, 0x44),
        (MacVirtualKeyCode.F, 0x46),
        (MacVirtualKeyCode.H, 0x48),
        (MacVirtualKeyCode.G, 0x47),
        (MacVirtualKeyCode.Z, 0x5A),
        (MacVirtualKeyCode.X, 0x58),
        (MacVirtualKeyCode.C, 0x43),
        (MacVirtualKeyCode.V, 0x56),
        (MacVirtualKeyCode.IsoSection, 0xE2), // VK_OEM_102: the ISO key beside left shift
        (MacVirtualKeyCode.B, 0x42),
        (MacVirtualKeyCode.Q, 0x51),
        (MacVirtualKeyCode.W, 0x57),
        (MacVirtualKeyCode.E, 0x45),
        (MacVirtualKeyCode.R, 0x52),
        (MacVirtualKeyCode.Y, 0x59),
        (MacVirtualKeyCode.T, 0x54),
        (MacVirtualKeyCode.Digit1, 0x31),
        (MacVirtualKeyCode.Digit2, 0x32),
        (MacVirtualKeyCode.Digit3, 0x33),
        (MacVirtualKeyCode.Digit4, 0x34),
        (MacVirtualKeyCode.Digit6, 0x36),
        (MacVirtualKeyCode.Digit5, 0x35),
        (MacVirtualKeyCode.Equal, 0xBB), // VK_OEM_PLUS
        (MacVirtualKeyCode.Digit9, 0x39),
        (MacVirtualKeyCode.Digit7, 0x37),
        (MacVirtualKeyCode.Minus, 0xBD), // VK_OEM_MINUS
        (MacVirtualKeyCode.Digit8, 0x38),
        (MacVirtualKeyCode.Digit0, 0x30),
        (MacVirtualKeyCode.RightBracket, 0xDD), // VK_OEM_6
        (MacVirtualKeyCode.O, 0x4F),
        (MacVirtualKeyCode.U, 0x55),
        (MacVirtualKeyCode.LeftBracket, 0xDB), // VK_OEM_4
        (MacVirtualKeyCode.I, 0x49),
        (MacVirtualKeyCode.P, 0x50),
        (MacVirtualKeyCode.Return, 0x0D), // VK_RETURN
        (MacVirtualKeyCode.L, 0x4C),
        (MacVirtualKeyCode.J, 0x4A),
        (MacVirtualKeyCode.Quote, 0xDE), // VK_OEM_7
        (MacVirtualKeyCode.K, 0x4B),
        (MacVirtualKeyCode.Semicolon, 0xBA), // VK_OEM_1
        (MacVirtualKeyCode.Backslash, 0xDC), // VK_OEM_5
        (MacVirtualKeyCode.Comma, 0xBC), // VK_OEM_COMMA
        (MacVirtualKeyCode.Slash, 0xBF), // VK_OEM_2
        (MacVirtualKeyCode.N, 0x4E),
        (MacVirtualKeyCode.M, 0x4D),
        (MacVirtualKeyCode.Period, 0xBE), // VK_OEM_PERIOD
        (MacVirtualKeyCode.Tab, 0x09), // VK_TAB
        (MacVirtualKeyCode.Space, 0x20), // VK_SPACE
        (MacVirtualKeyCode.Grave, 0xC0), // VK_OEM_3
        (MacVirtualKeyCode.Delete, 0x08), // VK_BACK (the key labelled delete)
        (MacVirtualKeyCode.Escape, 0x1B), // VK_ESCAPE
        (MacVirtualKeyCode.RightCommand, 0x5C), // VK_RWIN
        (MacVirtualKeyCode.Command, 0x5B), // VK_LWIN
        (MacVirtualKeyCode.Shift, 0xA0), // VK_LSHIFT
        (MacVirtualKeyCode.CapsLock, 0x14), // VK_CAPITAL
        (MacVirtualKeyCode.Option, 0xA4), // VK_LMENU
        (MacVirtualKeyCode.Control, 0xA2), // VK_LCONTROL
        (MacVirtualKeyCode.RightShift, 0xA1), // VK_RSHIFT
        (MacVirtualKeyCode.RightOption, 0xA5), // VK_RMENU
        (MacVirtualKeyCode.RightControl, 0xA3), // VK_RCONTROL
        (MacVirtualKeyCode.F17, 0x80), // VK_F17
        (MacVirtualKeyCode.KeypadDecimal, 0x6E), // VK_DECIMAL
        (MacVirtualKeyCode.KeypadMultiply, 0x6A), // VK_MULTIPLY
        (MacVirtualKeyCode.KeypadPlus, 0x6B), // VK_ADD
        (MacVirtualKeyCode.KeypadClear, 0x90), // VK_NUMLOCK: the keypad Clear key sits where Num Lock is
        (MacVirtualKeyCode.KeypadDivide, 0x6F), // VK_DIVIDE
        (MacVirtualKeyCode.KeypadEnter, KeyboardLayout.NumpadEnterKey),
        (MacVirtualKeyCode.KeypadMinus, 0x6D), // VK_SUBTRACT
        (MacVirtualKeyCode.F18, 0x81), // VK_F18
        (MacVirtualKeyCode.F19, 0x82), // VK_F19
        (MacVirtualKeyCode.Keypad0, 0x60), // VK_NUMPAD0
        (MacVirtualKeyCode.Keypad1, 0x61), // VK_NUMPAD1
        (MacVirtualKeyCode.Keypad2, 0x62), // VK_NUMPAD2
        (MacVirtualKeyCode.Keypad3, 0x63), // VK_NUMPAD3
        (MacVirtualKeyCode.Keypad4, 0x64), // VK_NUMPAD4
        (MacVirtualKeyCode.Keypad5, 0x65), // VK_NUMPAD5
        (MacVirtualKeyCode.Keypad6, 0x66), // VK_NUMPAD6
        (MacVirtualKeyCode.Keypad7, 0x67), // VK_NUMPAD7
        (MacVirtualKeyCode.F20, 0x83), // VK_F20
        (MacVirtualKeyCode.Keypad8, 0x68), // VK_NUMPAD8
        (MacVirtualKeyCode.Keypad9, 0x69), // VK_NUMPAD9
        (MacVirtualKeyCode.F5, 0x74), // VK_F5
        (MacVirtualKeyCode.F6, 0x75), // VK_F6
        (MacVirtualKeyCode.F7, 0x76), // VK_F7
        (MacVirtualKeyCode.F3, 0x72), // VK_F3
        (MacVirtualKeyCode.F8, 0x77), // VK_F8
        (MacVirtualKeyCode.F9, 0x78), // VK_F9
        (MacVirtualKeyCode.F11, 0x7A), // VK_F11
        (MacVirtualKeyCode.F13, 0x7C), // VK_F13
        (MacVirtualKeyCode.F16, 0x7F), // VK_F16
        (MacVirtualKeyCode.F14, 0x7D), // VK_F14
        (MacVirtualKeyCode.F10, 0x79), // VK_F10
        (MacVirtualKeyCode.ContextualMenu, 0x5D), // VK_APPS
        (MacVirtualKeyCode.F12, 0x7B), // VK_F12
        (MacVirtualKeyCode.F15, 0x7E), // VK_F15
        (MacVirtualKeyCode.Help, 0x2D), // VK_INSERT: macOS reports the PC Insert key as Help
        (MacVirtualKeyCode.Home, 0x24), // VK_HOME
        (MacVirtualKeyCode.PageUp, 0x21), // VK_PRIOR
        (MacVirtualKeyCode.ForwardDelete, 0x2E), // VK_DELETE
        (MacVirtualKeyCode.F4, 0x73), // VK_F4
        (MacVirtualKeyCode.End, 0x23), // VK_END
        (MacVirtualKeyCode.F2, 0x71), // VK_F2
        (MacVirtualKeyCode.PageDown, 0x22), // VK_NEXT
        (MacVirtualKeyCode.F1, 0x70), // VK_F1
        (MacVirtualKeyCode.LeftArrow, 0x25), // VK_LEFT
        (MacVirtualKeyCode.RightArrow, 0x27), // VK_RIGHT
        (MacVirtualKeyCode.DownArrow, 0x28), // VK_DOWN
        (MacVirtualKeyCode.UpArrow, 0x26), // VK_UP
    ];

    private static readonly int[] VirtualKeys = BuildLookup();

    /// <summary>
    /// Maps an <c>-[NSEvent keyCode]</c> to the Win32 virtual key code the host
    /// input seam uses, or returns false for keys the guest never sees.
    /// </summary>
    public static bool TryMapVirtualKey(ushort keyCode, out int virtualKey)
    {
        virtualKey = keyCode < VirtualKeys.Length ? VirtualKeys[keyCode] : 0;
        return virtualKey != 0;
    }

    private static int[] BuildLookup()
    {
        var lookup = new int[128];
        foreach (var (keyCode, virtualKey) in Entries)
        {
            lookup[keyCode] = virtualKey;
        }

        return lookup;
    }

    /// <summary>
    /// The text a key press types, from <c>-[NSEvent characters]</c> (already translated by the
    /// keyboard layout, dead keys included): everything but control characters and the private-use
    /// range AppKit reports function, arrow and navigation keys in (U+F700-U+F8FF).
    /// </summary>
    public static string TypedText(string? characters)
    {
        if (string.IsNullOrEmpty(characters))
        {
            return string.Empty;
        }

        var builder = new System.Text.StringBuilder(characters.Length);
        foreach (var character in characters)
        {
            if (!char.IsControl(character) && character is not (>= '\uF700' and <= '\uF8FF'))
            {
                builder.Append(character);
            }
        }

        return builder.ToString();
    }
}
