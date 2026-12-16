// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Pad;
using SharpEmu.Platform.MacOS.Input;

namespace SharpEmu.Platform.MacOS.Windowing;

/// <summary>
/// Modifier keys from <c>NSEventTypeFlagsChanged</c>: AppKit sends no key-down or key-up for Shift, Control, Option,
/// Command or Caps Lock, only the new modifier flags and the key code of the key that changed. The side is read from the
/// device-dependent bits (IOKit's <c>NX_DEVICE*KEYMASK</c>), so both sides held together and released one at a time each
/// get their own press and release. Events without device bits (synthesised by some tools) fall back to the
/// device-independent flag of the family; such a flag stays set while either side is held, so the release of the first of
/// two keys of a family reads as held, and both sides are released when the family's flag clears
/// (<see cref="MacFocusInput.ModifierChanged"/>).
/// </summary>
internal static partial class MacModifierKeys
{
    // NSEventModifierFlags (device independent).
    internal const ulong FlagCapsLock = 1 << 16;
    internal const ulong FlagShift = 1 << 17;
    internal const ulong FlagControl = 1 << 18;
    internal const ulong FlagOption = 1 << 19;
    internal const ulong FlagCommand = 1 << 20;

    // IOKit NX_DEVICE*KEYMASK (device dependent, in the low 16 bits).
    internal const ulong DeviceLeftControl = 0x0001;
    internal const ulong DeviceLeftShift = 0x0002;
    internal const ulong DeviceRightShift = 0x0004;
    internal const ulong DeviceLeftCommand = 0x0008;
    internal const ulong DeviceRightCommand = 0x0010;
    internal const ulong DeviceLeftOption = 0x0020;
    internal const ulong DeviceRightOption = 0x0040;
    internal const ulong DeviceRightControl = 0x2000;

    private static (ulong Device, ulong Family, ulong FamilyDevices)? Masks(ushort keyCode) => keyCode switch
    {
        MacVirtualKeyCode.Shift => (DeviceLeftShift, FlagShift, DeviceLeftShift | DeviceRightShift),
        MacVirtualKeyCode.RightShift => (DeviceRightShift, FlagShift, DeviceLeftShift | DeviceRightShift),
        MacVirtualKeyCode.Control => (DeviceLeftControl, FlagControl, DeviceLeftControl | DeviceRightControl),
        MacVirtualKeyCode.RightControl => (DeviceRightControl, FlagControl, DeviceLeftControl | DeviceRightControl),
        MacVirtualKeyCode.Option => (DeviceLeftOption, FlagOption, DeviceLeftOption | DeviceRightOption),
        MacVirtualKeyCode.RightOption => (DeviceRightOption, FlagOption, DeviceLeftOption | DeviceRightOption),
        MacVirtualKeyCode.Command => (DeviceLeftCommand, FlagCommand, DeviceLeftCommand | DeviceRightCommand),
        MacVirtualKeyCode.RightCommand => (DeviceRightCommand, FlagCommand, DeviceLeftCommand | DeviceRightCommand),
        _ => null,
    };

    /// <summary>
    /// The guest key and its new state for a flags-changed event of a held modifier (not Caps Lock, see
    /// <see cref="MacCapsLockPulse"/>); false for keys that are not modifiers or have no guest key.
    /// </summary>
    internal static bool TryRoute(ushort keyCode, ulong modifierFlags, out int virtualKey, out bool down)
    {
        down = false;
        virtualKey = 0;
        if (Masks(keyCode) is not { } masks || !MacKeyMap.TryMapVirtualKey(keyCode, out virtualKey))
        {
            return false;
        }

        down = (modifierFlags & masks.FamilyDevices) != 0
            ? (modifierFlags & masks.Device) != 0
            : (modifierFlags & masks.Family) != 0;
        return true;
    }

    internal static bool IsCapsLock(ushort keyCode) => keyCode == MacVirtualKeyCode.CapsLock;

    /// <summary>Every held modifier key, left before right (Caps Lock is a lock, see <see cref="MacCapsLockPulse"/>).</summary>
    internal static ReadOnlySpan<ushort> HeldModifierKeyCodes =>
    [
        MacVirtualKeyCode.Shift, MacVirtualKeyCode.RightShift,
        MacVirtualKeyCode.Control, MacVirtualKeyCode.RightControl,
        MacVirtualKeyCode.Option, MacVirtualKeyCode.RightOption,
        MacVirtualKeyCode.Command, MacVirtualKeyCode.RightCommand,
    ];

    /// <summary>
    /// Whether <paramref name="modifierFlags"/> (a state, not an event) hold the modifier <paramref name="keyCode"/>:
    /// its device bit, or with no device bits for its family the family flag, which then counts as the left key only.
    /// </summary>
    internal static bool IsHeld(ushort keyCode, ulong modifierFlags)
    {
        if (Masks(keyCode) is not { } masks)
        {
            return false;
        }

        return (modifierFlags & masks.FamilyDevices) != 0
            ? (modifierFlags & masks.Device) != 0
            : (modifierFlags & masks.Family) != 0 && (masks.Device & LeftDevices) != 0;
    }

    private const ulong LeftDevices = DeviceLeftShift | DeviceLeftControl | DeviceLeftOption | DeviceLeftCommand;

    /// <summary>
    /// The family of the modifier <paramref name="keyCode"/>: its device-independent flag, both sides' device bits, the
    /// left key with its device bit, and the right key.
    /// </summary>
    internal static bool TryGetFamily(
        ushort keyCode, out ulong family, out ulong familyDevices, out ushort leftKeyCode, out ulong leftDevice,
        out ushort rightKeyCode)
    {
        family = familyDevices = leftDevice = 0;
        leftKeyCode = rightKeyCode = 0;
        if (Masks(keyCode) is not { } masks)
        {
            return false;
        }

        family = masks.Family;
        familyDevices = masks.FamilyDevices;
        leftDevice = masks.FamilyDevices & LeftDevices;
        (leftKeyCode, rightKeyCode) = family switch
        {
            FlagShift => (MacVirtualKeyCode.Shift, MacVirtualKeyCode.RightShift),
            FlagControl => (MacVirtualKeyCode.Control, MacVirtualKeyCode.RightControl),
            FlagOption => (MacVirtualKeyCode.Option, MacVirtualKeyCode.RightOption),
            _ => (MacVirtualKeyCode.Command, MacVirtualKeyCode.RightCommand),
        };
        return true;
    }

    // kCGEventSourceStateCombinedSessionState: every source of the login session, what AppKit's events report.
    private const int CombinedSessionState = 0;

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial ulong CGEventSourceFlagsState(int stateId);

    /// <summary>The modifier flags held now, device bits included, read from the window server (nothing is grabbed).</summary>
    internal static ulong CurrentFlags() => CGEventSourceFlagsState(CombinedSessionState);
}

/// <summary>
/// The window's focus as the guest's keyboard sees it, and the held modifiers' flags-changed events. Losing focus
/// releases every key (keys let go in another window send this one no key-up). AppKit sends no flags-changed event for a
/// modifier that is already down when focus returns, so gaining it presses the modifiers the window server reports held
/// at that moment; their release then arrives as the usual flags-changed event.
/// </summary>
/// <remarks>
/// Flags without device bits for a family say only that some key of it is held, so the left key is pressed. When the
/// user was holding the right one, its release arrives as the right key's: the left key pressed for it is released by
/// the next flags-changed event of that family that is a release, clears the family's flag, or carries device bits
/// (which say whether the left key really is held). All of it runs on the window thread.
/// </remarks>
internal static class MacFocusInput
{
    // Families (device-independent flags) whose left key was pressed at focus gain from flags without device bits.
    private static ulong _sidelessFamilies;

    /// <summary>The window became or stopped being the key window; <paramref name="modifierFlags"/> are held now.</summary>
    internal static void Changed(bool focused, ulong modifierFlags)
    {
        _sidelessFamilies = 0;
        HostWindowInput.SetFocused(focused);
        if (!focused)
        {
            return;
        }

        foreach (var keyCode in MacModifierKeys.HeldModifierKeyCodes)
        {
            if (!MacModifierKeys.IsHeld(keyCode, modifierFlags) ||
                !MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey))
            {
                continue;
            }

            HostWindowInput.SetKey(virtualKey, true);
            if (MacModifierKeys.TryGetFamily(keyCode, out var family, out var familyDevices, out _, out _, out _) &&
                (modifierFlags & familyDevices) == 0)
            {
                _sidelessFamilies |= family;
            }
        }
    }

    /// <summary>A flags-changed event of a held modifier (Caps Lock excluded): its key's new state to the guest.</summary>
    internal static void ModifierChanged(ushort keyCode, ulong modifierFlags)
    {
        if (!MacModifierKeys.TryRoute(keyCode, modifierFlags, out var virtualKey, out var down))
        {
            return;
        }

        HostWindowInput.SetKey(virtualKey, down);
        if (!MacModifierKeys.TryGetFamily(
                keyCode, out var family, out var familyDevices, out var leftKeyCode, out var leftDevice, out var rightKeyCode))
        {
            return;
        }

        if ((modifierFlags & family) == 0)
        {
            // No key of the family is held. Without device bits the release of the first of two held keys read as held
            // (the family's flag was still set), so both sides are let go here; nothing of the family is left to settle.
            _sidelessFamilies &= ~family;
            foreach (var sideKeyCode in (ReadOnlySpan<ushort>)[leftKeyCode, rightKeyCode])
            {
                if (MacKeyMap.TryMapVirtualKey(sideKeyCode, out var sideKey))
                {
                    HostWindowInput.SetKey(sideKey, false);
                }
            }

            return;
        }

        if ((_sidelessFamilies & family) == 0 ||
            (down && (modifierFlags & family) != 0 && (modifierFlags & familyDevices) == 0))
        {
            return;
        }

        // The left key pressed without knowing the side: this event settles it.
        _sidelessFamilies &= ~family;
        if ((modifierFlags & leftDevice) == 0 && MacKeyMap.TryMapVirtualKey(leftKeyCode, out var leftKey))
        {
            HostWindowInput.SetKey(leftKey, false);
        }
    }
}

/// <summary>
/// Caps Lock as a key. Upstream delivers one press and release per physical press (SDL on Windows; SDL's Cocoa backend
/// delivers none). macOS reports only the lock's toggles, one flags-changed event per physical press and none for the
/// release, so each toggle becomes a press held for <see cref="HoldTicks"/> (longer than the split's input period and a
/// guest frame, so a polling game sees it) and then released by the window's pass.
/// </summary>
internal sealed class MacCapsLockPulse(long holdTicks)
{
    private long _releaseAt;

    public long HoldTicks { get; } = holdTicks;

    public bool Held => _releaseAt != 0;

    /// <summary>A toggle at <paramref name="now"/>: true when the key goes down (false while a press is still held).</summary>
    public bool Toggle(long now)
    {
        var wasHeld = Held;
        _releaseAt = now + HoldTicks;
        return !wasHeld;
    }

    /// <summary>The window's pass: true once when the held press is due for release.</summary>
    public bool ReleaseDue(long now)
    {
        if (_releaseAt == 0 || now < _releaseAt)
        {
            return false;
        }

        _releaseAt = 0;
        return true;
    }
}

/// <summary>What the window reads from an <c>NSEvent</c> for the guest: one place, so tests run it on real AppKit events.</summary>
internal static class MacInputEvents
{
    /// <summary>A flags-changed event of a held modifier: its guest key and new state (Caps Lock excluded).</summary>
    internal static bool TryReadModifier(nint nsEvent, out ushort keyCode, out int virtualKey, out bool down)
    {
        ReadModifier(nsEvent, out keyCode, out var flags);
        return MacModifierKeys.TryRoute(keyCode, flags, out virtualKey, out down);
    }

    /// <summary>A flags-changed event's key code and modifier flags.</summary>
    internal static void ReadModifier(nint nsEvent, out ushort keyCode, out ulong modifierFlags)
    {
        keyCode = MacObjC.SendUShort(nsEvent, MacObjC.Selector("keyCode"));
        modifierFlags = (ulong)MacObjC.SendUInt(nsEvent, MacObjC.Selector("modifierFlags"));
    }

    /// <summary>A mouse motion event's hardware deltas (points, y down as SDL's <c>yrel</c>) and its uptime in seconds.</summary>
    internal static void ReadMotion(nint nsEvent, out double deltaX, out double deltaY, out double seconds)
    {
        deltaX = MacObjC.SendDouble(nsEvent, MacObjC.Selector("deltaX"));
        deltaY = MacObjC.SendDouble(nsEvent, MacObjC.Selector("deltaY"));
        seconds = MacObjC.SendDouble(nsEvent, MacObjC.Selector("timestamp"));
    }

    /// <summary>A mouse button event's guest pseudo-key (<see cref="MacPointerRouting.MouseButtonKey"/>).</summary>
    internal static int? ReadButtonKey(nint nsEvent) =>
        MacPointerRouting.MouseButtonKey(MacObjC.SendInt(nsEvent, MacObjC.Selector("buttonNumber")));
}

/// <summary>Who gets a pointer event in the game window.</summary>
internal enum MacPointerOwner
{
    /// <summary>The cursor is held for immersive mouse: buttons are guest keys, motion is mouse look.</summary>
    Game,

    /// <summary>The performance overlay is being edited or a widget is under the cursor.</summary>
    Overlay,

    /// <summary>The system menu is open.</summary>
    Menu,

    /// <summary>Nothing owns it: the overlay's widgets first, then the window (a double-click toggles fullscreen) and AppKit.</summary>
    Window,
}

internal static class MacPointerRouting
{
    /// <summary>
    /// The precedence: a held cursor belongs to the game (it is never held while the menu is open or the overlay is
    /// edited, <see cref="CaptureAllowed"/>); otherwise the overlay when it wants the pointer, then the open menu, then
    /// the window.
    /// </summary>
    internal static MacPointerOwner Owner(bool captured, bool menuOpen, bool overlayWantsPointer) =>
        captured ? MacPointerOwner.Game
        : overlayWantsPointer ? MacPointerOwner.Overlay
        : menuOpen ? MacPointerOwner.Menu
        : MacPointerOwner.Window;

    /// <summary>
    /// The window's part of the capture rule on top of upstream's (game side wants it, focus): the menu shown in this
    /// window and the overlay's edit mode need the cursor, so neither may be under a held cursor.
    /// </summary>
    internal static bool CaptureAllowed(bool gameWants, bool menuOpen, bool overlayEditing) =>
        gameWants && !menuOpen && !overlayEditing;

    /// <summary>
    /// <c>-[NSEvent buttonNumber]</c> to upstream's pseudo-keys (<see cref="KeyboardLayout"/>): 0 left, 1 right, 2 middle,
    /// 3 back, 4 forward; other buttons have none.
    /// </summary>
    internal static int? MouseButtonKey(long buttonNumber) => buttonNumber switch
    {
        0 => KeyboardLayout.LeftMouseButton,
        1 => KeyboardLayout.RightMouseButton,
        2 => KeyboardLayout.MiddleMouseButton,
        3 => KeyboardLayout.BackMouseButton,
        4 => KeyboardLayout.ForwardMouseButton,
        _ => null,
    };
}

/// <summary>
/// <c>-[NSEvent timestamp]</c> (seconds of system uptime) to a <c>Stopwatch</c> timestamp: the event's age against the
/// uptime read with the window pass's <c>Stopwatch</c> sample, so the result is right whatever clock <c>Stopwatch</c>
/// uses, as upstream's <c>EventTimestamp</c> does for SDL's nanosecond stamps.
/// </summary>
internal static class MacEventClock
{
    internal static long ToStopwatch(double eventSeconds, double uptimeNow, long ticksNow, long frequency)
    {
        if (!double.IsFinite(eventSeconds) || !double.IsFinite(uptimeNow))
        {
            return ticksNow;
        }

        var age = Math.Max(0, uptimeNow - eventSeconds);
        return ticksNow - (long)(age * frequency);
    }

    /// <summary>
    /// Whether a motion event belongs to the current hold: stamped at or after it began. An unknown hold time (NaN uptime)
    /// or event time takes the event.
    /// </summary>
    internal static bool IsAfterHold(double eventSeconds, double heldSinceSeconds) =>
        !double.IsFinite(eventSeconds) || double.IsNaN(heldSinceSeconds) || eventSeconds >= heldSinceSeconds;
}

/// <summary>
/// The cursor hold for immersive mouse. <c>CGAssociateMouseAndMouseCursorPosition(false)</c> stops the mouse from
/// moving the cursor while AppKit keeps reporting the hardware motion in <c>-[NSEvent deltaX]</c>/<c>deltaY</c>, the
/// cursor is hidden with <c>NSCursor</c> (balanced by the window), and the cursor is first warped to the content view's
/// centre so held clicks land in the game window wherever the cursor was when the window took focus. AppKit has no relative-mouse API of its own; this is what SDL's
/// Cocoa backend does for <c>SDL_SetWindowRelativeMouseMode</c>. GameController's <c>GCMouse</c> reports raw deltas too,
/// but needs Objective-C blocks and still leaves the cursor free, so it adds nothing here.
/// </summary>
internal static partial class MacCursorHold
{
    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    internal static partial int CGAssociateMouseAndMouseCursorPosition(int connected);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    internal static partial int CGWarpMouseCursorPosition(MacPoint point);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    internal static partial int CGCursorIsVisible();

    /// <summary>
    /// The content view's centre in Quartz global coordinates (origin top-left of the primary screen, y down) from the
    /// window's frame (AppKit screen coordinates, origin bottom-left of the primary screen, y up), the view's frame in
    /// the window and the primary screen's height.
    /// </summary>
    internal static MacPoint ContentCentre(MacRect windowFrame, MacRect viewFrame, double primaryScreenHeight) => new()
    {
        X = windowFrame.Origin.X + viewFrame.Origin.X + viewFrame.Size.Width / 2,
        Y = primaryScreenHeight - (windowFrame.Origin.Y + viewFrame.Origin.Y + viewFrame.Size.Height / 2),
    };
}
