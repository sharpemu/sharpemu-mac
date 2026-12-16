// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;

namespace SharpEmu.Platform.MacOS.Input;

/// <summary>
/// The controller choice and the per-controller profile, shared by the game's pad reader
/// (<see cref="MacGameControllerGamepad"/>) and the launcher (<see cref="MacLauncherGamepadProvider"/>) so both pick
/// the same controller and read it the same way. Source-agnostic: tests drive it with a scripted
/// <see cref="IGameControllerSource"/>. Not thread-safe; each owner calls it from its one GameController thread.
/// </summary>
internal sealed class MacControllerReader(IGameControllerSource source)
{
    private static readonly SharpEmu.Logging.SharpEmuLogger Log = SharpEmu.Logging.SharpEmuLog.For("Pad");
    private static long _rejectedMappings;
    private readonly List<GameControllerDevice> _devices = new();
    private readonly Dictionary<string, RawControllerMapping> _mappings = new(StringComparer.Ordinal);

    public IGameControllerSource Source { get; } = source;

    /// <summary>Binding strings, process-wide, that held fields no evaluation could use.</summary>
    public static long RejectedMappings => Interlocked.Read(ref _rejectedMappings);

    /// <summary>The connected controllers as of the last <see cref="Refresh"/>.</summary>
    public IReadOnlyList<GameControllerDevice> Devices => _devices;

    public void Refresh() => Source.Snapshot(_devices);

    public bool TryFind(uint id, out GameControllerDevice device)
    {
        foreach (var candidate in _devices)
        {
            if (candidate.Id == id)
            {
                device = candidate;
                return true;
            }
        }

        device = default;
        return false;
    }

    /// <summary>
    /// The controller the game reads, as the SDL reader chooses one: none in keyboard-only mode; else the chosen device
    /// (identity and path, then identity alone); else, until it connects, the first DualSense or DualShock 4 (whose
    /// PS5-only features then light up), else the first controller. Null when none is connected.
    /// </summary>
    public GameControllerDevice? Choose(InputSettings settings)
    {
        if (settings.KeyboardOnly)
        {
            return null;
        }

        GameControllerDevice? best = null;
        var bestRank = -1;
        foreach (var device in _devices)
        {
            var rank = Rank(device, settings);
            if (rank > bestRank)
            {
                best = device;
                bestRank = rank;
            }
        }

        return best;
    }

    /// <summary>Choice rank, higher wins: 4 chosen identity and path, 3 chosen identity, 1 a Sony pad, 0 any other.</summary>
    public static int Rank(in GameControllerDevice device, InputSettings settings)
    {
        if (settings.Device is { } chosen && string.Equals(device.Guid, chosen, StringComparison.OrdinalIgnoreCase))
        {
            return settings.DevicePath is { } path && string.Equals(device.Path, path, StringComparison.Ordinal) ? 4 : 3;
        }

        return device.Type is HostGamepadType.DualSense or HostGamepadType.DualShock4 ? 1 : 0;
    }

    /// <summary>The binding string a controller reads with: its profile's, else the default for its elements.</summary>
    public static string BindingsFor(in GameControllerDevice device, GamepadProfile? profile) =>
        profile?.Bindings ?? MacControllerLayout.DefaultBindings(device.Elements);

    /// <summary>
    /// Reads one controller: its raw elements into <paramref name="inputs"/> and its PS5 pad state with
    /// <paramref name="profile"/>'s bindings, stick dead zones and touch-pad halves applied. Type set; motion, touch,
    /// battery and input profile are the caller's. False when the controller has disconnected.
    /// </summary>
    public bool TryRead(in GameControllerDevice device, GamepadProfile? profile, RawControllerInputs inputs, out HostGamepadState state)
    {
        if (!Source.TryRead(device, inputs))
        {
            state = default;
            return false;
        }

        state = MappingFor(BindingsFor(device, profile)).Map(
            inputs,
            profile?.DeadZones ?? default,
            TouchPadBindings.For(profile),
            device.Name) with
        {
            Type = device.Type,
        };
        return true;
    }

    /// <summary>The SDL-syntax mapping string the launcher shows as this controller's default.</summary>
    public static string DefaultMapping(in GameControllerDevice device) =>
        $"{device.Guid},{device.Name.Replace(',', ' ')},{MacControllerLayout.DefaultBindings(device.Elements)},";

    /// <summary>GameController's localized name for the element a raw source names: a stick axis also says which axis,
    /// a half axis gets its sign. Inversion (<c>~</c>) is left to the page, which words it for every backend.</summary>
    public string? NameSource(in GameControllerDevice device, string source)
    {
        var parsed = JoystickSource.Parse(source);
        if (parsed.Kind == JoystickSourceKind.None)
        {
            return null;
        }

        var kind = parsed.Kind switch
        {
            JoystickSourceKind.Button => 'b',
            JoystickSourceKind.Hat => 'h',
            _ => 'a',
        };
        var selector = MacControllerLayout.ElementSelector(kind, parsed.Index, parsed.Kind == JoystickSourceKind.Hat ? parsed.Value : 0);
        // A stick's axes have no names of their own in GameController; the stick has.
        if (kind == 'a' && parsed.Index < MacControllerLayout.TriggerAxisStart && selector is not null)
        {
            selector = selector[..selector.IndexOf('.')];
        }

        if (selector is null || Source.ElementName(device, selector) is not { Length: > 0 } name)
        {
            return null;
        }

        if (kind == 'a' && parsed.Index < MacControllerLayout.TriggerAxisStart)
        {
            name += parsed.Index % 2 == 0 ? " ↔" : " ↕";
        }

        return source[0] switch
        {
            '+' => name + " +",
            '-' => name + " −",
            _ => name,
        };
    }

    private RawControllerMapping MappingFor(string bindings)
    {
        if (!_mappings.TryGetValue(bindings, out var mapping))
        {
            if (_mappings.Count >= 32)
            {
                _mappings.Clear();
            }

            mapping = RawControllerMapping.Parse(bindings);
            _mappings[bindings] = mapping;
            if (mapping.RejectedFields.Count != 0)
            {
                Interlocked.Increment(ref _rejectedMappings);
                Log.Warn($"Controller mapping fields that name no PS5 input or no element were ignored: {string.Join(',', mapping.RejectedFields)}");
            }
        }

        return mapping;
    }
}
