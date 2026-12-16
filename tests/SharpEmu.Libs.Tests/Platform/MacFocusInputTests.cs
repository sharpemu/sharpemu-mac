// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Pad;
using SharpEmu.Libs.Tests.Pad;
using SharpEmu.Platform.MacOS.Input;
using SharpEmu.Platform.MacOS.Windowing;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

// Losing focus releases every held key (the window gets no key-up for keys let go elsewhere). AppKit sends no
// flags-changed event for a modifier that is already down when focus returns, so the window presses what the window
// server reports held at that moment; otherwise the guest would see Shift up until it was released and pressed again.
[Collection(HostWindowInputCollection.Name)]
public sealed class MacFocusInputTests : IDisposable
{
    private const int LeftShift = 0xA0;
    private const int RightShift = 0xA1;
    private const int LeftOption = 0xA4;
    private const int LeftCommand = 0x5B;
    private const int RightCommand = 0x5C;

    public MacFocusInputTests() => HostWindowInput.SetFocused(false);

    public void Dispose() => HostWindowInput.SetFocused(false);

    [Fact]
    public void AModifierStillHeldWhenFocusReturnsIsPressedAgain()
    {
        HostWindowInput.SetFocused(true);
        HostWindowInput.SetKey(LeftShift, true);

        MacFocusInput.Changed(false, 0);
        Assert.Empty(PressedKeys());

        MacFocusInput.Changed(true, MacModifierKeys.FlagShift | MacModifierKeys.DeviceLeftShift);
        Assert.True(HostWindowInput.Focused);
        Assert.Equal([LeftShift], PressedKeys());

        // Its release arrives as the usual flags-changed event.
        Assert.True(MacModifierKeys.TryRoute(MacVirtualKeyCodeShift, 0, out var key, out var down));
        HostWindowInput.SetKey(key, down);
        Assert.Empty(PressedKeys());
    }

    [Fact]
    public void EachSideHeldIsPressedFromItsDeviceBit()
    {
        MacFocusInput.Changed(
            true,
            MacModifierKeys.FlagShift | MacModifierKeys.DeviceRightShift |
            MacModifierKeys.FlagCommand | MacModifierKeys.DeviceLeftCommand | MacModifierKeys.DeviceRightCommand);

        Assert.Equal([LeftCommand, RightCommand, RightShift], PressedKeys());
    }

    [Fact]
    public void FlagsWithoutDeviceBitsPressTheLeftKeyOnly()
    {
        MacFocusInput.Changed(true, MacModifierKeys.FlagOption);

        Assert.Equal([LeftOption], PressedKeys());
    }

    [Fact]
    public void TheRightKeysReleaseLetsGoOfTheLeftKeyPressedForFlagsWithoutDeviceBits()
    {
        // The user holds Right Option; the session's flags say only "Option".
        MacFocusInput.Changed(true, MacModifierKeys.FlagOption);
        Assert.Equal([LeftOption], PressedKeys());

        // Its release is Right Option's flags-changed event: the left key pressed for it goes up too.
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.RightOption, 0);
        Assert.Empty(PressedKeys());
    }

    [Fact]
    public void TwoKeysOfAFamilyFromASourceWithoutDeviceBitsAreBothReleasedWhenTheFlagClears()
    {
        MacFocusInput.Changed(true, 0);

        // Left Shift, then Right Shift, with only the family flag.
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.Shift, MacModifierKeys.FlagShift);
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.RightShift, MacModifierKeys.FlagShift);
        Assert.Equal([LeftShift, RightShift], PressedKeys());

        // Right Shift let go first: the flag still says Shift, so it reads as held until the family's flag clears.
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.RightShift, MacModifierKeys.FlagShift);
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.Shift, 0);
        Assert.Empty(PressedKeys());

        // Other families are left alone.
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.Command, MacModifierKeys.FlagCommand);
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.RightShift, MacModifierKeys.FlagShift | MacModifierKeys.FlagCommand);
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.Shift, MacModifierKeys.FlagCommand);
        Assert.Equal([LeftCommand], PressedKeys());
    }

    [Fact]
    public void AnEventWithDeviceBitsSettlesWhichSideIsHeld()
    {
        MacFocusInput.Changed(true, MacModifierKeys.FlagShift);
        Assert.Equal([LeftShift], PressedKeys());

        // Right Shift pressed with both sides' bits: the left one really is held and stays.
        MacFocusInput.ModifierChanged(
            MacVirtualKeyCode.RightShift,
            MacModifierKeys.FlagShift | MacModifierKeys.DeviceLeftShift | MacModifierKeys.DeviceRightShift);
        Assert.Equal([LeftShift, RightShift], PressedKeys());
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.RightShift, MacModifierKeys.FlagShift | MacModifierKeys.DeviceLeftShift);
        Assert.Equal([LeftShift], PressedKeys());
        MacFocusInput.ModifierChanged(MacVirtualKeyCode.Shift, 0);
        Assert.Empty(PressedKeys());

        // Held Command reported without bits, then Right Command pressed with only its own bit: the left one was not held.
        MacFocusInput.Changed(true, MacModifierKeys.FlagCommand);
        MacFocusInput.ModifierChanged(
            MacVirtualKeyCode.RightCommand, MacModifierKeys.FlagCommand | MacModifierKeys.DeviceRightCommand);
        Assert.Equal([RightCommand], PressedKeys());
    }

    [Fact]
    public void CapsLockOnAndNothingHeldPressNothing()
    {
        MacFocusInput.Changed(true, MacModifierKeys.FlagCapsLock);

        Assert.Empty(PressedKeys());
    }

    [Fact]
    public void TheWindowServerAnswersWhatIsHeldNow()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        // Whatever is held on this Mac right now; the call must resolve and answer without taking anything.
        _ = MacModifierKeys.CurrentFlags();
    }

    private const ushort MacVirtualKeyCodeShift = MacVirtualKeyCode.Shift;

    private static int[] PressedKeys()
    {
        Span<int> keys = stackalloc int[32];
        var count = HostWindowInput.CopyState(keys, out _, out _, out _);
        var pressed = keys[..count].ToArray();
        Array.Sort(pressed);
        return pressed;
    }
}
