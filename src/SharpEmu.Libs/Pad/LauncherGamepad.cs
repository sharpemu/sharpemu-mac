// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;

namespace SharpEmu.Libs.Pad;

/// <summary>
/// One launcher-navigation gamepad implementation: GameController.framework on macOS, SDL on
/// Windows and Linux. The platform package registers its own, so this facade names neither.
/// </summary>
/// <remarks>
/// The provider is polled from the launcher's dispatcher thread, which GameController requires
/// (it must be touched from the main thread) and SDL tolerates. Output (rumble, lightbar,
/// adaptive triggers) is deliberately outside this contract — the launcher only reads
/// navigation input, and a running session owns the pad's outputs. Every provider also serves the controller-mapping
/// page (<see cref="ILauncherControllerMapper"/>), so the launcher has one code path on every platform.
/// </remarks>
public interface ILauncherGamepadProvider : ILauncherControllerMapper
{
    void EnsureStarted();

    bool TryGetState(out HostGamepadState state);

    void Shutdown();
}

/// <summary>One controller the launcher can map: the backend's device id, its name, its identity and whether the
/// backend recognises it as a gamepad (a standard layout) rather than a bare joystick.</summary>
/// <param name="Id">The backend's id for the device while it stays connected.</param>
/// <param name="Guid">The stable device identity <see cref="InputSettings"/> keys per-controller profiles by.</param>
/// <param name="Path">The backend's device path, which tells two identical controllers apart; null when it has none.</param>
public readonly record struct ConnectedController(uint Id, string Name, string Guid, string? Path, bool IsGamepad);

/// <summary>A controller's raw elements, as the binding capture reads them: buttons, axes and hats by index.</summary>
public sealed class RawControllerInputs
{
    public bool[] Buttons { get; private set; } = [];

    public short[] Axes { get; private set; } = [];

    public byte[] Hats { get; private set; } = [];

    public void CopyTo(RawControllerInputs destination)
    {
        destination.Resize(Buttons.Length, Axes.Length, Hats.Length);
        Buttons.CopyTo(destination.Buttons, 0);
        Axes.CopyTo(destination.Axes, 0);
        Hats.CopyTo(destination.Hats, 0);
    }

    public void Resize(int buttons, int axes, int hats)
    {
        if (Buttons.Length != buttons)
        {
            Buttons = new bool[buttons];
        }

        if (Axes.Length != axes)
        {
            Axes = new short[axes];
        }

        if (Hats.Length != hats)
        {
            Hats = new byte[hats];
        }
    }
}

/// <summary>
/// What the launcher's controller-mapping page needs from an input backend beyond navigation: the connected
/// controllers, their raw elements for binding capture, the backend's default mapping and the user's profiles.
/// </summary>
/// <remarks>
/// Every <see cref="ILauncherGamepadProvider"/> implements it: SDL on Windows and Linux forwards to SDL's joystick and
/// game-controller API; GameController.framework on macOS exposes its logical elements as a fixed raw layout and
/// evaluates the same binding strings itself (<see cref="RawControllerMapping"/>). Raw sources (<c>b3</c>, <c>a2</c>,
/// <c>h0.1</c>) are backend-specific, which is why profiles are keyed by a controller identity
/// (<see cref="ConnectedController.Guid"/>) that each backend makes in its own namespace: a profile written by one backend
/// never applies on another and is kept untouched. Called from the launcher's dispatcher thread.
/// </remarks>
public interface ILauncherControllerMapper
{
    /// <summary>Fills <paramref name="destination"/> with the connected controllers. False when the backend cannot list
    /// them right now (a running game holds the devices); the page then says the controllers are in use.</summary>
    bool ListControllers(List<ConnectedController> destination);

    /// <summary>Reads one controller for the page: its raw elements into <paramref name="inputs"/> and, when the backend
    /// knows its layout, its mapped state with <paramref name="profile"/>'s dead zones and touch-pad halves applied.
    /// Keeps the device open for the next read until <see cref="ReleaseController"/>. False when it is gone.</summary>
    bool TryReadController(uint controllerId, RawControllerInputs inputs, GamepadProfile? profile, out HostGamepadState state);

    /// <summary>Closes the device <see cref="TryReadController"/> opened.</summary>
    void ReleaseController();

    /// <summary>The backend's default mapping for the controller, as an SDL game-controller mapping string; null when it
    /// has none (an unrecognised joystick).</summary>
    string? GetMapping(uint controllerId);

    /// <summary>Whether this controller is one the launcher is navigating with, so a binding capture from it must not
    /// also move the menu.</summary>
    bool IsNavigating(uint controllerId);

    /// <summary>Applies the user's per-controller profiles to navigation and to the backend's default mappings.</summary>
    void SetMappings(InputSettings mappings);

    /// <summary>A readable name for a raw source of the controller (<c>b3</c>, <c>+a2</c>, <c>h0.1</c>) when the backend
    /// knows what the element is; null when it only knows the index, and the page then shows the index.</summary>
    string? NameSource(uint controllerId, string source);
}

/// <summary>
/// Gamepad polling for launcher menu navigation, routed to whichever
/// <see cref="ILauncherGamepadProvider"/> the application composed in. With no provider
/// registered the launcher simply reports no pad.
/// </summary>
public static class LauncherGamepad
{
    private static readonly object Gate = new();
    private static ILauncherGamepadProvider? _provider;

    /// <summary>Installs the launcher's pad reader. Called once from the composition root.</summary>
    public static void RegisterProvider(ILauncherGamepadProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        lock (Gate)
        {
            _provider = provider;
        }
    }

    /// <summary>Removes the registered provider, so a test leaves the launcher as it found it.</summary>
    internal static void ResetForTests()
    {
        lock (Gate)
        {
            _provider = null;
        }
    }

    public static void EnsureStarted() => Provider?.EnsureStarted();

    public static bool TryGetState(out HostGamepadState state)
    {
        if (Provider is { } provider)
        {
            return provider.TryGetState(out state);
        }

        state = default;
        return false;
    }

    public static void Shutdown() => Provider?.Shutdown();

    /// <summary>The registered provider's controller-mapping surface; null only when no provider is registered.</summary>
    public static ILauncherControllerMapper? ControllerMapper => Provider;

    private static ILauncherGamepadProvider? Provider
    {
        get
        {
            lock (Gate)
            {
                return _provider;
            }
        }
    }
}
