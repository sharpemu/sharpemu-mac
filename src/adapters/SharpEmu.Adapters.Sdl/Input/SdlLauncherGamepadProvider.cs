// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;

namespace SharpEmu.Adapters.Sdl.Input;

/// <summary>Adapts the SDL launcher pad to <see cref="ILauncherGamepadProvider"/>.</summary>
public sealed class SdlLauncherGamepadProvider : ILauncherGamepadProvider
{
    public static SdlLauncherGamepadProvider Instance { get; } = new();

    public void EnsureStarted() => SdlLauncherGamepad.EnsureStarted();

    public bool TryGetState(out HostGamepadState state) => SdlLauncherGamepad.TryGetState(out state);

    public void Shutdown() => SdlLauncherGamepad.Shutdown();

    public bool ListControllers(List<ConnectedController> destination) => SdlLauncherGamepad.ListControllers(destination);

    public bool TryReadController(uint controllerId, RawControllerInputs inputs, GamepadProfile? profile, out HostGamepadState state) =>
        SdlLauncherGamepad.TryReadController(controllerId, inputs, profile, out state);

    public void ReleaseController() => SdlLauncherGamepad.ReleaseController();

    public string? GetMapping(uint controllerId) => SdlLauncherGamepad.GetMapping(controllerId);

    public bool IsNavigating(uint controllerId) => SdlLauncherGamepad.IsNavigating(controllerId);

    public void SetMappings(InputSettings mappings) => SdlLauncherGamepad.SetMappings(mappings);

    // SDL names joystick elements by index only; the page shows "Button 3", as upstream does.
    public string? NameSource(uint controllerId, string source) => null;
}
