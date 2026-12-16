// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Pad;
using SharpEmu.Platform.MacOS;
using SharpEmu.Platform.MacOS.Input;
using SharpEmu.Platform.MacOS.Windowing;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

/// <summary>
/// The macOS window's keyboard modifiers, mouse buttons, mouse motion and cursor hold (upstream #1244, immersive keyboard
/// and mouse). The routing is pure; the <c>NSEvent</c> readers run on real AppKit events made from Quartz events.
/// </summary>
public sealed partial class MacInputRoutingTests
{
    private const ulong LeftShiftDown = MacModifierKeys.FlagShift | MacModifierKeys.DeviceLeftShift;
    private const ulong RightShiftDown = MacModifierKeys.FlagShift | MacModifierKeys.DeviceRightShift;

    [Theory]
    [InlineData(MacVirtualKeyCode.Shift, MacModifierKeys.FlagShift | MacModifierKeys.DeviceLeftShift, 0xA0)]
    [InlineData(MacVirtualKeyCode.RightShift, MacModifierKeys.FlagShift | MacModifierKeys.DeviceRightShift, 0xA1)]
    [InlineData(MacVirtualKeyCode.Control, MacModifierKeys.FlagControl | MacModifierKeys.DeviceLeftControl, 0xA2)]
    [InlineData(MacVirtualKeyCode.RightControl, MacModifierKeys.FlagControl | MacModifierKeys.DeviceRightControl, 0xA3)]
    [InlineData(MacVirtualKeyCode.Option, MacModifierKeys.FlagOption | MacModifierKeys.DeviceLeftOption, 0xA4)]
    [InlineData(MacVirtualKeyCode.RightOption, MacModifierKeys.FlagOption | MacModifierKeys.DeviceRightOption, 0xA5)]
    [InlineData(MacVirtualKeyCode.Command, MacModifierKeys.FlagCommand | MacModifierKeys.DeviceLeftCommand, 0x5B)]
    [InlineData(MacVirtualKeyCode.RightCommand, MacModifierKeys.FlagCommand | MacModifierKeys.DeviceRightCommand, 0x5C)]
    public void EachModifierPressAndReleaseReachesItsGuestKey(ushort keyCode, ulong pressedFlags, int expectedKey)
    {
        Assert.True(MacModifierKeys.TryRoute(keyCode, pressedFlags, out var key, out var down));
        Assert.Equal(expectedKey, key);
        Assert.True(down);

        Assert.True(MacModifierKeys.TryRoute(keyCode, 0, out key, out down));
        Assert.Equal(expectedKey, key);
        Assert.False(down);
    }

    [Fact]
    public void BothShiftsHeldReleaseOneAtATime()
    {
        const ulong both = LeftShiftDown | MacModifierKeys.DeviceRightShift;
        Assert.True(MacModifierKeys.TryRoute(MacVirtualKeyCode.RightShift, both, out var key, out var down));
        Assert.Equal((0xA1, true), (key, down));

        // Left released while right stays held: the family flag is still set, the left device bit is not.
        Assert.True(MacModifierKeys.TryRoute(MacVirtualKeyCode.Shift, RightShiftDown, out key, out down));
        Assert.Equal((0xA0, false), (key, down));

        Assert.True(MacModifierKeys.TryRoute(MacVirtualKeyCode.RightShift, 0, out key, out down));
        Assert.Equal((0xA1, false), (key, down));
    }

    [Fact]
    public void AnEventWithoutDeviceBitsFollowsTheFamilyFlag()
    {
        Assert.True(MacModifierKeys.TryRoute(MacVirtualKeyCode.Option, MacModifierKeys.FlagOption, out var key, out var down));
        Assert.Equal((0xA4, true), (key, down));
    }

    [Theory]
    [InlineData(MacVirtualKeyCode.CapsLock)]
    [InlineData(MacVirtualKeyCode.A)]
    [InlineData(MacVirtualKeyCode.F6)]
    public void KeysThatAreNotHeldModifiersAreNotRoutedAsModifiers(ushort keyCode)
    {
        Assert.False(MacModifierKeys.TryRoute(keyCode, LeftShiftDown, out _, out _));
    }

    [Fact]
    public void EachCapsLockToggleIsOnePressReleasedOnce()
    {
        var pulse = new MacCapsLockPulse(holdTicks: 100);
        Assert.True(pulse.Toggle(1_000));
        Assert.True(pulse.Held);
        Assert.False(pulse.ReleaseDue(1_099));
        // A second toggle while the press is held extends it, no second press.
        Assert.False(pulse.Toggle(1_050));
        Assert.False(pulse.ReleaseDue(1_149));
        Assert.True(pulse.ReleaseDue(1_150));
        Assert.False(pulse.ReleaseDue(2_000));
        Assert.False(pulse.Held);
        Assert.True(pulse.Toggle(3_000));
    }

    [Theory]
    [InlineData(0L, KeyboardLayout.LeftMouseButton)]
    [InlineData(1L, KeyboardLayout.RightMouseButton)]
    [InlineData(2L, KeyboardLayout.MiddleMouseButton)]
    [InlineData(3L, KeyboardLayout.BackMouseButton)]
    [InlineData(4L, KeyboardLayout.ForwardMouseButton)]
    public void AppKitButtonNumbersAreUpstreamsMouseKeys(long buttonNumber, int expected)
    {
        Assert.Equal(expected, MacPointerRouting.MouseButtonKey(buttonNumber));
    }

    [Theory]
    [InlineData(5L)]
    [InlineData(31L)]
    [InlineData(-1L)]
    public void OtherButtonsHaveNoKey(long buttonNumber)
    {
        Assert.Null(MacPointerRouting.MouseButtonKey(buttonNumber));
    }

    [Theory]
    [InlineData(true, true, true, (int)MacPointerOwner.Game)]
    [InlineData(false, true, true, (int)MacPointerOwner.Overlay)]
    [InlineData(false, true, false, (int)MacPointerOwner.Menu)]
    [InlineData(false, false, false, (int)MacPointerOwner.Window)]
    public void AHeldCursorBelongsToTheGameThenOverlayMenuWindow(bool captured, bool menuOpen, bool overlay, int expected)
    {
        Assert.Equal((MacPointerOwner)expected, MacPointerRouting.Owner(captured, menuOpen, overlay));
    }

    [Theory]
    [InlineData(true, false, false, true)]
    [InlineData(false, false, false, false)]
    [InlineData(true, true, false, false)]
    [InlineData(true, false, true, false)]
    public void TheCursorIsNeverHeldUnderTheMenuOrTheOverlayEditor(bool gameWants, bool menuOpen, bool editing, bool expected)
    {
        Assert.Equal(expected, MacPointerRouting.CaptureAllowed(gameWants, menuOpen, editing));
    }

    [Fact]
    public void EventTimesBecomeStopwatchTimesByTheirAge()
    {
        const long frequency = 1_000_000_000;
        Assert.Equal(5_000_000_000 - 250_000_000, MacEventClock.ToStopwatch(99.75, 100.0, 5_000_000_000, frequency));
        // An event stamped after the sample is not in the future.
        Assert.Equal(5_000_000_000, MacEventClock.ToStopwatch(100.5, 100.0, 5_000_000_000, frequency));
        Assert.Equal(5_000_000_000, MacEventClock.ToStopwatch(double.NaN, 100.0, 5_000_000_000, frequency));
        Assert.Equal(5_000_000_000, MacEventClock.ToStopwatch(99.0, double.NaN, 5_000_000_000, frequency));
    }

    [Fact]
    public void MotionQueuedBeforeTheHoldIsNotMouseLook()
    {
        Assert.False(MacEventClock.IsAfterHold(99.9, 100.0));
        Assert.True(MacEventClock.IsAfterHold(100.0, 100.0));
        Assert.True(MacEventClock.IsAfterHold(100.1, 100.0));
        Assert.True(MacEventClock.IsAfterHold(double.NaN, 100.0));
        Assert.True(MacEventClock.IsAfterHold(99.0, double.NaN));
        // No hold yet (the window starts at +infinity): nothing counts.
        Assert.False(MacEventClock.IsAfterHold(1e9, double.PositiveInfinity));
    }

    [Fact]
    public void TheHeldCursorGoesToTheContentCentreInQuartzCoordinates()
    {
        // A 800x600 content view under a 28-point title bar, window bottom-left at (100, 200) on a 1080-point screen.
        var window = new MacRect { Origin = new MacPoint { X = 100, Y = 200 }, Size = new MacSize { Width = 800, Height = 628 } };
        var view = new MacRect { Origin = new MacPoint { X = 0, Y = 0 }, Size = new MacSize { Width = 800, Height = 600 } };
        var centre = MacCursorHold.ContentCentre(window, view, 1080);
        Assert.Equal(500, centre.X);
        Assert.Equal(1080 - (200 + 300), centre.Y);
    }

    // ---- Real AppKit events (Quartz events turned into NSEvents, as the window server hands them to the window) ----

    private const uint QuartzFlagsChanged = 12;
    private const uint QuartzMouseMoved = 5;
    private const uint QuartzOtherMouseDown = 25;
    private const int QuartzMouseDeltaX = 4;
    private const int QuartzMouseDeltaY = 5;

    [Theory]
    [InlineData(MacVirtualKeyCode.RightShift, MacModifierKeys.FlagShift | MacModifierKeys.DeviceRightShift, 0xA1, true)]
    [InlineData(MacVirtualKeyCode.Shift, MacModifierKeys.FlagShift | MacModifierKeys.DeviceRightShift, 0xA0, false)]
    [InlineData(MacVirtualKeyCode.RightControl, MacModifierKeys.FlagControl | MacModifierKeys.DeviceRightControl, 0xA3, true)]
    [InlineData(MacVirtualKeyCode.Command, MacModifierKeys.FlagCommand | MacModifierKeys.DeviceLeftCommand, 0x5B, true)]
    [InlineData(MacVirtualKeyCode.RightOption, 0UL, 0xA5, false)]
    public void ARealFlagsChangedEventReachesTheGuestKeyAndState(ushort keyCode, ulong flags, int expectedKey, bool expectedDown)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        WithAppKitEvent(
            () =>
            {
                var quartz = CGEventCreateKeyboardEvent(0, keyCode, true);
                CGEventSetType(quartz, QuartzFlagsChanged);
                CGEventSetFlags(quartz, flags);
                return quartz;
            },
            nsEvent =>
            {
                Assert.Equal(12u, (uint)MacObjC.SendUInt(nsEvent, MacObjC.Selector("type")));
                Assert.True(MacInputEvents.TryReadModifier(nsEvent, out var readCode, out var key, out var down));
                Assert.Equal(keyCode, readCode);
                Assert.Equal((expectedKey, expectedDown), (key, down));
            });
    }

    [Fact]
    public void ARealMouseMoveCarriesItsDeltasAndAnUptimeStamp()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        WithAppKitEvent(
            () =>
            {
                var quartz = CGEventCreateMouseEvent(0, QuartzMouseMoved, default, 0);
                CGEventSetIntegerValueField(quartz, QuartzMouseDeltaX, 7);
                CGEventSetIntegerValueField(quartz, QuartzMouseDeltaY, -3);
                // The window server stamps real events with the uptime clock; this one is stamped the same way.
                CGEventSetTimestamp(quartz, (ulong)(Stopwatch.GetTimestamp() * (1_000_000_000.0 / Stopwatch.Frequency)));
                return quartz;
            },
            nsEvent =>
            {
                MacInputEvents.ReadMotion(nsEvent, out var deltaX, out var deltaY, out var seconds);
                Assert.Equal(7, deltaX);
                // Quartz and AppKit both count y down for mouse motion, as SDL's yrel does.
                Assert.Equal(-3, deltaY);
                var uptime = MacObjC.SendDouble(
                    MacObjC.Send(MacObjC.Class("NSProcessInfo"), MacObjC.Selector("processInfo")), MacObjC.Selector("systemUptime"));
                Assert.InRange(uptime - seconds, 0, 5);
                // The stamp converts to a Stopwatch time at most the event's age before now.
                var now = Stopwatch.GetTimestamp();
                var ticks = MacEventClock.ToStopwatch(seconds, uptime, now, Stopwatch.Frequency);
                Assert.InRange(now - ticks, 0, 5 * Stopwatch.Frequency);
            });
    }

    [Theory]
    [InlineData(2u, KeyboardLayout.MiddleMouseButton)]
    [InlineData(3u, KeyboardLayout.BackMouseButton)]
    [InlineData(4u, KeyboardLayout.ForwardMouseButton)]
    public void ARealOtherButtonPressReachesItsGuestKey(uint button, int expected)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        WithAppKitEvent(
            () => CGEventCreateMouseEvent(0, QuartzOtherMouseDown, default, button),
            nsEvent =>
            {
                Assert.Equal(25u, (uint)MacObjC.SendUInt(nsEvent, MacObjC.Selector("type")));
                Assert.Equal(expected, MacInputEvents.ReadButtonKey(nsEvent));
            });
    }

    [Fact]
    public void TheCursorHoldEntryPointsResolveInCoreGraphics()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        // Re-associating the mouse with the cursor is the state a session starts in, so the call changes nothing here;
        // detaching and warping are left to a real window session (they would move this machine's cursor).
        Assert.Equal(0, MacCursorHold.CGAssociateMouseAndMouseCursorPosition(1));
        var coreGraphics = NativeLibrary.Load(MacObjC.CoreGraphicsFramework);
        Assert.True(NativeLibrary.TryGetExport(coreGraphics, "CGWarpMouseCursorPosition", out _));
        _ = MacCursorHold.CGCursorIsVisible();
    }

    private static void WithAppKitEvent(Func<nint> createQuartzEvent, Action<nint> check)
    {
        NativeLibrary.Load(MacObjC.AppKitFramework);
        var pool = MacObjC.objc_autoreleasePoolPush();
        var quartz = createQuartzEvent();
        try
        {
            Assert.NotEqual(0, quartz);
            var nsEvent = MacObjC.Send(MacObjC.Class("NSEvent"), MacObjC.Selector("eventWithCGEvent:"), quartz);
            Assert.NotEqual(0, nsEvent);
            check(nsEvent);
        }
        finally
        {
            if (quartz != 0)
            {
                CFRelease(quartz);
            }

            MacObjC.objc_autoreleasePoolPop(pool);
        }
    }

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial nint CGEventCreateKeyboardEvent(nint source, ushort keyCode, [MarshalAs(UnmanagedType.U1)] bool keyDown);

    // DllImport: the generated marshaller does not take the struct argument in this project.
    [DllImport(MacObjC.CoreGraphicsFramework)]
    private static extern nint CGEventCreateMouseEvent(nint source, uint type, MacPoint position, uint button);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial void CGEventSetType(nint quartzEvent, uint type);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial void CGEventSetFlags(nint quartzEvent, ulong flags);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial void CGEventSetIntegerValueField(nint quartzEvent, int field, long value);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial void CGEventSetTimestamp(nint quartzEvent, ulong timestamp);

    [LibraryImport(MacObjC.CoreGraphicsFramework)]
    private static partial void CFRelease(nint value);
}
