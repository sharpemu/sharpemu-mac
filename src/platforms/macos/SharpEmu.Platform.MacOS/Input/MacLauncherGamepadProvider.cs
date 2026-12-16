// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.Versioning;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;

namespace SharpEmu.Platform.MacOS.Input;

/// <summary>
/// The macOS launcher pad and controller-mapping backend: GameController.framework, read without the output path (no
/// rumble, lightbar or adaptive triggers) because a running session owns the pad's outputs.
/// </summary>
/// <remarks>
/// Controllers are presented in the fixed raw layout of <see cref="MacControllerLayout"/> and identified by its
/// macOS-namespaced identity; their binding strings are evaluated by <see cref="RawControllerMapping"/>, the same code
/// the game's reader uses, so what the page's test shows is what the game reads. GameController is main-thread only:
/// every call arrives on the launcher's dispatcher thread (the main thread on macOS); the lock only orders a
/// <see cref="Shutdown"/> from another thread against them. A game running at the same time does not hold the
/// controllers on macOS (GameController serves every process; input goes to the focused one), so the list stays
/// available while a game runs.
/// </remarks>
[SupportedOSPlatform("macos")]
public sealed class MacLauncherGamepadProvider : ILauncherGamepadProvider
{
    public static MacLauncherGamepadProvider Instance { get; } = new();

    private readonly object _gate = new();
    private readonly Func<IGameControllerSource> _createSource;
    private readonly RawControllerInputs _navigationInputs = new();
    private IGameControllerSource? _source;
    private MacControllerReader? _reader;
    private InputSettings _mappings = new();
    private uint? _navigationId;
    private uint? _inspectedId;

    private MacLauncherGamepadProvider()
        : this(static () => new GameControllerSource())
    {
    }

    internal MacLauncherGamepadProvider(Func<IGameControllerSource> createSource) => _createSource = createSource;

    public void EnsureStarted()
    {
        lock (_gate)
        {
            if (_source is null)
            {
                _source = _createSource();
                _reader = new MacControllerReader(_source);
            }
        }
    }

    public bool TryGetState(out HostGamepadState state)
    {
        state = default;
        lock (_gate)
        {
            if (_reader is not { } reader)
            {
                return false;
            }

            reader.Refresh();
            if (reader.Choose(_mappings) is not { } device)
            {
                _navigationId = null;
                return false;
            }

            _navigationId = device.Id;
            return reader.TryRead(device, _mappings.Find(device.Guid), _navigationInputs, out state);
        }
    }

    public void Shutdown()
    {
        lock (_gate)
        {
            (_source as IDisposable)?.Dispose();
            _source = null;
            _reader = null;
            _navigationId = null;
            _inspectedId = null;
        }
    }

    public bool ListControllers(List<ConnectedController> destination)
    {
        destination.Clear();
        lock (_gate)
        {
            if (_reader is not { } reader)
            {
                // Not started: the launcher starts the provider before it polls, so this is a call before startup.
                return false;
            }

            reader.Refresh();
            foreach (var device in reader.Devices)
            {
                destination.Add(new ConnectedController(device.Id, device.Name, device.Guid, device.Path, IsGamepad: true));
            }

            return true;
        }
    }

    public bool TryReadController(uint controllerId, RawControllerInputs inputs, GamepadProfile? profile, out HostGamepadState state)
    {
        state = default;
        lock (_gate)
        {
            if (_reader is not { } reader)
            {
                return false;
            }

            // The list refreshes twice a second; a controller unplugged since then must read as gone now.
            reader.Refresh();
            if (!reader.TryFind(controllerId, out var device))
            {
                _inspectedId = null;
                return false;
            }

            _inspectedId = controllerId;
            return reader.TryRead(device, profile, inputs, out state);
        }
    }

    // GameController keeps no per-reader device state to close; forgetting the id is the release.
    public void ReleaseController()
    {
        lock (_gate)
        {
            _inspectedId = null;
        }
    }

    public string? GetMapping(uint controllerId)
    {
        lock (_gate)
        {
            return TryFind(controllerId, out var device) ? MacControllerReader.DefaultMapping(device) : null;
        }
    }

    public bool IsNavigating(uint controllerId)
    {
        lock (_gate)
        {
            return _navigationId == controllerId;
        }
    }

    public void SetMappings(InputSettings mappings)
    {
        ArgumentNullException.ThrowIfNull(mappings);
        lock (_gate)
        {
            _mappings = mappings.Clone();
        }
    }

    public string? NameSource(uint controllerId, string source)
    {
        lock (_gate)
        {
            return TryFind(controllerId, out var device) ? _reader!.NameSource(device, source) : null;
        }
    }

    // The last snapshot, refreshed once when it does not hold the id (a call before the first list, or a controller
    // connected since). Under _gate.
    private bool TryFind(uint controllerId, out GameControllerDevice device)
    {
        device = default;
        if (_reader is not { } reader)
        {
            return false;
        }

        if (reader.TryFind(controllerId, out device))
        {
            return true;
        }

        reader.Refresh();
        return reader.TryFind(controllerId, out device);
    }

    /// <summary>The controller the page is reading, for tests.</summary>
    internal uint? InspectedId
    {
        get
        {
            lock (_gate)
            {
                return _inspectedId;
            }
        }
    }
}
