// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;

namespace SharpEmu.Libs.Pad;

internal static class TouchPadPress
{
    public static HostTouchPoint? Touch(bool left, bool right) =>
        left ? new HostTouchPoint(true, 0, 0.25f, 0.5f)
        : right ? new HostTouchPoint(true, 0, 0.75f, 0.5f)
        : null;
}

/// <summary>
/// The per-controller touch-pad half bindings of the input settings. Reading whether a
/// <see cref="JoystickSource"/> is held needs the host joystick API, so each input backend
/// does that itself (the SDL adapter's <c>JoystickSourceHost.IsHeld</c>).
/// </summary>
public static class TouchPadSettings
{
    public static TouchPadBindings TouchPadFor(this InputSettings settings, string? guid) =>
        TouchPadBindings.For(guid is null ? null : settings.Find(guid));
}

public readonly record struct TouchPadBindings(JoystickSource Left, JoystickSource Right)
{
    public bool IsBound => Left.Kind != JoystickSourceKind.None || Right.Kind != JoystickSourceKind.None;

    public static TouchPadBindings For(GamepadProfile? profile) =>
        profile is null ? default : new(JoystickSource.Parse(profile.TouchPadLeft), JoystickSource.Parse(profile.TouchPadRight));
}
