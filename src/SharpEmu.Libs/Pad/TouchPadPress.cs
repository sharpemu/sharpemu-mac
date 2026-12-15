// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SDL;
using static SDL.SDL3;

namespace SharpEmu.Libs.Pad;

internal static class TouchPadPress
{
    public static HostTouchPoint? Touch(bool left, bool right) =>
        left ? new HostTouchPoint(true, 0, 0.25f, 0.5f)
        : right ? new HostTouchPoint(true, 0, 0.75f, 0.5f)
        : null;
}

internal static class JoystickSourceHost
{
    public static unsafe bool IsHeld(this JoystickSource source, SDL_Joystick* joystick) => source.Kind switch
    {
        JoystickSourceKind.Button => (bool)SDL_GetJoystickButton(joystick, source.Index),
        JoystickSourceKind.Hat => (SDL_GetJoystickHat(joystick, source.Index) & source.Value) != 0,
        JoystickSourceKind.AxisAbove => SDL_GetJoystickAxis(joystick, source.Index) > source.Value,
        JoystickSourceKind.AxisBelow => SDL_GetJoystickAxis(joystick, source.Index) < source.Value,
        _ => false,
    };

    public static TouchPadBindings TouchPadFor(this InputSettings settings, string? guid) =>
        TouchPadBindings.For(guid is null ? null : settings.Find(guid));
}

internal readonly record struct TouchPadBindings(JoystickSource Left, JoystickSource Right)
{
    public bool IsBound => Left.Kind != JoystickSourceKind.None || Right.Kind != JoystickSourceKind.None;

    public static TouchPadBindings For(GamepadProfile? profile) =>
        profile is null ? default : new(JoystickSource.Parse(profile.TouchPadLeft), JoystickSource.Parse(profile.TouchPadRight));
}
