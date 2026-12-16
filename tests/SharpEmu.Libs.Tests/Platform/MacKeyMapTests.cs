// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Avalonia.Input;
using SharpEmu.GUI;
using SharpEmu.Libs.Pad;
using SharpEmu.Platform.MacOS.Input;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

/// <summary>
/// The macOS keycode table has to produce exactly the virtual keys the SDL host
/// window produced, or the same guest build reacts differently to the same
/// physical key depending on the windowing backend.
/// </summary>
public sealed class MacKeyMapTests
{
    [Theory]
    [InlineData(MacVirtualKeyCode.Delete, 0x08)]
    [InlineData(MacVirtualKeyCode.Tab, 0x09)]
    [InlineData(MacVirtualKeyCode.Return, 0x0D)]
    [InlineData(MacVirtualKeyCode.Escape, 0x1B)]
    [InlineData(MacVirtualKeyCode.ForwardDelete, 0x2E)]
    [InlineData(MacVirtualKeyCode.LeftArrow, 0x25)]
    [InlineData(MacVirtualKeyCode.UpArrow, 0x26)]
    [InlineData(MacVirtualKeyCode.RightArrow, 0x27)]
    [InlineData(MacVirtualKeyCode.DownArrow, 0x28)]
    public void ControlKeysMapToTheirWin32VirtualKeys(ushort keyCode, int expected)
    {
        Assert.True(MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey));
        Assert.Equal(expected, virtualKey);
    }

    [Theory]
    [InlineData(MacVirtualKeyCode.A, 'A')]
    [InlineData(MacVirtualKeyCode.B, 'B')]
    [InlineData(MacVirtualKeyCode.M, 'M')]
    [InlineData(MacVirtualKeyCode.Q, 'Q')]
    [InlineData(MacVirtualKeyCode.W, 'W')]
    [InlineData(MacVirtualKeyCode.Z, 'Z')]
    public void LettersMapToTheirAsciiVirtualKeys(ushort keyCode, char expected)
    {
        Assert.True(MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey));
        Assert.Equal(expected, virtualKey);
    }

    /// <summary>
    /// macOS letter keycodes are positional and famously non-alphabetical, so the
    /// whole alphabet is checked rather than a sample: every VK_A..VK_Z must be
    /// produced exactly once.
    /// </summary>
    [Fact]
    public void EveryLetterKeyIsMappedExactlyOnce()
    {
        var produced = new HashSet<int>();
        for (ushort keyCode = 0; keyCode <= 0x7E; keyCode++)
        {
            if (MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey) && virtualKey is >= 0x41 and <= 0x5A)
            {
                Assert.True(produced.Add(virtualKey), $"keycode 0x{keyCode:X2} duplicates VK 0x{virtualKey:X2}");
            }
        }

        Assert.Equal(26, produced.Count);
        Assert.Equal(Enumerable.Range(0x41, 26), produced.Order());
    }

    [Theory]
    [InlineData(MacVirtualKeyCode.Space, 0x20)]
    [InlineData(MacVirtualKeyCode.Digit0, 0x30)]
    [InlineData(MacVirtualKeyCode.Digit9, 0x39)]
    [InlineData(MacVirtualKeyCode.Grave, 0xC0)]
    [InlineData(MacVirtualKeyCode.IsoSection, 0xE2)]
    [InlineData(MacVirtualKeyCode.Help, 0x2D)]
    [InlineData(MacVirtualKeyCode.KeypadEnter, KeyboardLayout.NumpadEnterKey)]
    [InlineData(MacVirtualKeyCode.KeypadClear, 0x90)]
    [InlineData(MacVirtualKeyCode.Keypad7, 0x67)]
    [InlineData(MacVirtualKeyCode.Command, 0x5B)]
    [InlineData(MacVirtualKeyCode.RightCommand, 0x5C)]
    [InlineData(MacVirtualKeyCode.Shift, 0xA0)]
    [InlineData(MacVirtualKeyCode.RightOption, 0xA5)]
    [InlineData(MacVirtualKeyCode.F5, 0x74)]
    [InlineData(MacVirtualKeyCode.F13, 0x7C)]
    [InlineData(MacVirtualKeyCode.F20, 0x83)]
    [InlineData(MacVirtualKeyCode.ContextualMenu, 0x5D)]
    public void PositionalKeysMapToTheVirtualKeysTheLauncherBinds(ushort keyCode, int expected)
    {
        Assert.True(MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey));
        Assert.Equal(expected, virtualKey);
    }

    [Theory]
    [InlineData((ushort)0x34)] // unassigned
    [InlineData((ushort)0x3F)] // kVK_Function: never reported as a key of its own
    [InlineData((ushort)0x48)] // kVK_VolumeUp: a system key
    [InlineData((ushort)0x7F)]
    [InlineData((ushort)0xFFFF)]
    public void KeysWithoutABindableVirtualKeyAreNotForwarded(ushort keyCode)
    {
        Assert.False(MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey));
        Assert.Equal(0, virtualKey);
    }

    [Fact]
    public void EachKeyCodeAndEachVirtualKeyAppearsOnce()
    {
        var keyCodes = MacKeyMap.Entries.Select(entry => entry.KeyCode).ToArray();
        var virtualKeys = MacKeyMap.Entries.Select(entry => entry.VirtualKey).ToArray();
        Assert.Equal(keyCodes.Length, keyCodes.Distinct().Count());
        Assert.Equal(virtualKeys.Length, virtualKeys.Distinct().Count());
        Assert.All(MacKeyMap.Entries, entry => Assert.InRange(entry.VirtualKey, 0x07, 0xFE));
    }

    // Keys the launcher can bind that a Mac keyboard does not have. Anything else the keyboard page can record must
    // reach the guest from the native window, or the binding is dead on macOS.
    private static readonly Dictionary<int, string> KeysWithoutAMacKeyCode = new()
    {
        [0x2C] = "Print Screen: a PC keyboard reports it as F13 on macOS",
        [0x91] = "Scroll Lock: a PC keyboard reports it as F14 on macOS",
        [0x13] = "Pause: a PC keyboard reports it as F15 on macOS",
        [0x84] = "F21: no kVK code",
        [0x85] = "F22: no kVK code",
        [0x86] = "F23: no kVK code",
        [0x87] = "F24: no kVK code",
    };

    [Fact]
    public void EveryKeyTheKeyboardPageCanBindHasAMacKeyCode()
    {
        var bindable = new HashSet<int>();
        for (var key = Key.A; key <= Key.Z; key++)
        {
            bindable.Add(ControllerMapping.VirtualKey(key, PhysicalKey.None)!.Value);
        }

        foreach (var physical in Enum.GetValues<PhysicalKey>())
        {
            if (ControllerMapping.VirtualKey(Key.None, physical) is { } virtualKey)
            {
                bindable.Add(virtualKey);
            }
        }

        // Reserved keys are window hotkeys, never bindings (InputSettings drops them).
        bindable.ExceptWith(KeyboardLayout.ReservedKeys);
        var mapped = MacKeyMap.Entries.Select(entry => entry.VirtualKey).ToHashSet();
        var missing = bindable.Where(key => !mapped.Contains(key)).Order().ToArray();
        Assert.Equal(KeysWithoutAMacKeyCode.Keys.Order(), missing);
        Assert.All(KeysWithoutAMacKeyCode.Keys, key => Assert.Contains(key, bindable));
        Assert.True(bindable.Count > 90, $"only {bindable.Count} bindable keys found");
    }

    [Theory]
    [InlineData("a", "a")]
    [InlineData("é", "é")]
    [InlineData(" ", " ")]
    [InlineData("\r", "")]
    [InlineData("\t", "")]
    [InlineData("\u007F", "")]
    [InlineData("\u001B", "")]
    [InlineData("\uF702", "")] // NSLeftArrowFunctionKey
    [InlineData("\uF728", "")] // NSDeleteFunctionKey
    [InlineData(null, "")]
    public void OnlyPrintableCharactersAreTyped(string? characters, string expected) =>
        Assert.Equal(expected, MacKeyMap.TypedText(characters));
}
