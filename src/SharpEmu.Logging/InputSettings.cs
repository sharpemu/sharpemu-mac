// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using SharpEmu.Logging;

namespace SharpEmu.Libs.Pad;

// The launcher settings (SharpEmu.Application, which references only SharpEmu.Logging) persist
// InputSettings, so the input-settings contract and the pure data it validates against live in
// this neutral assembly. The namespace stays SharpEmu.Libs.Pad so the emulator, the adapters and
// the GUI name these types exactly as upstream does; the SDL- and HLE-bound parts stay in Libs.

public readonly record struct StickDeadZones(float Left, float Right);

public sealed class GamepadProfile
{
    public string Guid { get; set; } = string.Empty;

    public string Name { get; set; } = string.Empty;

    public string? Bindings { get; set; }

    public int LeftDeadZone { get; set; }

    public int RightDeadZone { get; set; }

    public string? TouchPadLeft { get; set; }

    public string? TouchPadRight { get; set; }

    public Dictionary<string, int[]>? Keys { get; set; }

    [JsonIgnore]
    public bool IsDefault =>
        Bindings is null && LeftDeadZone == 0 && RightDeadZone == 0 && TouchPadLeft is null && TouchPadRight is null && Keys is null;

    [JsonIgnore]
    public StickDeadZones DeadZones => new(LeftDeadZone / 100f, RightDeadZone / 100f);

    [JsonIgnore]
    public string? SdlMapping =>
        string.IsNullOrWhiteSpace(Bindings) ? null : $"{Guid},{Name.Replace(',', ' ')},{Bindings.Trim().TrimEnd(',')},";

    public static bool IsValidGuid(string? guid) => guid is { Length: 32 } && guid.All(char.IsAsciiHexDigit);
}

public sealed class InputSettings
{
    public const string EnvironmentVariable = "SHARPEMU_INPUT";
    public const string KeyboardDevice = "keyboard";
    public const int MaximumDeadZone = 90;
    public const int MinimumMouseSensitivity = 10;
    public const int MaximumMouseSensitivity = 400;
    public const int DefaultMouseSensitivity = 100;

    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public string? Device { get; set; }

    public string? DevicePath { get; set; }

    public string? DeviceName { get; set; }

    public List<GamepadProfile> Gamepads { get; set; } = new();

    public Dictionary<string, int[]>? Keyboard { get; set; }

    public bool ImmersiveMouse { get; set; }

    public int MouseSensitivity { get; set; } = DefaultMouseSensitivity;

    public bool InvertMouseY { get; set; }

    [JsonIgnore]
    public bool KeyboardOnly => string.Equals(Device, KeyboardDevice, StringComparison.OrdinalIgnoreCase);

    [JsonIgnore]
    public bool IsDefault => Device is null && Gamepads.Count == 0 && Keyboard is null && !ImmersiveMouse;

    public static InputSettings FromEnvironment() => Parse(Environment.GetEnvironmentVariable(EnvironmentVariable));

    public static InputSettings Parse(string? json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            return new InputSettings();
        }

        try
        {
            return (JsonSerializer.Deserialize<InputSettings>(json) ?? new InputSettings()).Normalize();
        }
        catch (JsonException exception)
        {
            Log.Warn($"{EnvironmentVariable} does not hold valid input settings, so the default input applies: {exception.Message}");
            return new InputSettings();
        }
    }

    /// <summary>
    /// Parses settings another process sent: unlike <see cref="Parse"/>, text that is not settings is refused (false, with
    /// the reason) instead of turning into the defaults.
    /// </summary>
    public static bool TryParse(string? json, out InputSettings settings, out string error)
    {
        settings = new InputSettings();
        if (string.IsNullOrWhiteSpace(json))
        {
            error = "the settings are empty";
            return false;
        }

        try
        {
            if (JsonSerializer.Deserialize<InputSettings>(json) is not { } parsed)
            {
                error = "the settings are null";
                return false;
            }

            settings = parsed.Normalize();
            error = string.Empty;
            return true;
        }
        catch (Exception exception) when (exception is JsonException or NotSupportedException or ArgumentException or InvalidOperationException)
        {
            error = exception.Message;
            return false;
        }
    }

    public string? ToEnvironment() => IsDefault ? null : Serialize();

    public string Serialize() => JsonSerializer.Serialize(this, SerializerOptions);

    public InputSettings Clone() => Parse(Serialize());

    public GamepadProfile? Find(string guid) =>
        Gamepads.FirstOrDefault(profile => string.Equals(profile.Guid, guid, StringComparison.OrdinalIgnoreCase));

    public StickDeadZones DeadZonesFor(string? guid) => guid is not null && Find(guid) is { } profile ? profile.DeadZones : default;

    public byte ProfileSlot(string? guid)
    {
        var index = guid is null ? -1 : Gamepads.FindIndex(profile => string.Equals(profile.Guid, guid, StringComparison.OrdinalIgnoreCase));
        return index is >= 0 and < byte.MaxValue ? (byte)(index + 1) : (byte)0;
    }

    public InputSettings Normalize()
    {
        Gamepads = (Gamepads ?? [])
            .OfType<GamepadProfile>()
            .Where(profile => GamepadProfile.IsValidGuid(profile.Guid))
            .GroupBy(profile => profile.Guid, StringComparer.OrdinalIgnoreCase)
            .Select(group => group.Last())
            .ToList();
        foreach (var profile in Gamepads)
        {
            profile.Name ??= string.Empty;
            profile.LeftDeadZone = Math.Clamp(profile.LeftDeadZone, 0, MaximumDeadZone);
            profile.RightDeadZone = Math.Clamp(profile.RightDeadZone, 0, MaximumDeadZone);
            profile.TouchPadLeft = JoystickSource.Parse(profile.TouchPadLeft).Kind == JoystickSourceKind.None ? null : profile.TouchPadLeft;
            profile.TouchPadRight = JoystickSource.Parse(profile.TouchPadRight).Kind == JoystickSourceKind.None ? null : profile.TouchPadRight;
        }

        Keyboard = NormalizeKeys(Keyboard);
        MouseSensitivity = Math.Clamp(MouseSensitivity, MinimumMouseSensitivity, MaximumMouseSensitivity);
        foreach (var profile in Gamepads)
        {
            profile.Keys = NormalizeKeys(profile.Keys) is { Count: > 0 } keys ? keys : null;
        }

        Device = KeyboardOnly ? KeyboardDevice : GamepadProfile.IsValidGuid(Device) ? Device : null;
        if (Device is null || KeyboardOnly || string.IsNullOrEmpty(DevicePath))
        {
            DevicePath = null;
        }

        if (Device is null || KeyboardOnly)
        {
            DeviceName = null;
        }

        return this;
    }

    private static Dictionary<string, int[]>? NormalizeKeys(Dictionary<string, int[]>? keys) =>
        keys?
            .Where(entry => KeyboardKeyDefaults.DefaultKeys.ContainsKey(entry.Key))
            .ToDictionary(
                entry => entry.Key,
                entry => (entry.Value ?? []).Where(key => key is > 0 and < 256 && !KeyboardKeyDefaults.ReservedKeys.Contains(key)).Distinct().ToArray(),
                StringComparer.Ordinal);
}

public enum JoystickSourceKind : byte
{
    None,
    Button,
    Hat,
    AxisAbove,
    AxisBelow,
}

public readonly record struct JoystickSource(JoystickSourceKind Kind, int Index, int Value)
{
    private const int HalfAxis = 16384;

    public static JoystickSource Parse(string? source)
    {
        if (string.IsNullOrEmpty(source))
        {
            return default;
        }

        if (source[0] == 'b' && TryIndex(source.AsSpan(1), out var button))
        {
            return new JoystickSource(JoystickSourceKind.Button, button, 0);
        }

        if (source[0] == 'h' && source.IndexOf('.') is > 1 and var dot &&
            TryIndex(source.AsSpan(1, dot - 1), out var hat) && TryIndex(source.AsSpan(dot + 1), out var mask) && mask is > 0 and < 16)
        {
            return new JoystickSource(JoystickSourceKind.Hat, hat, mask);
        }

        var inverted = source.EndsWith('~');
        var text = source.AsSpan(0, source.Length - (inverted ? 1 : 0));
        var half = text.Length > 0 && text[0] is '+' or '-' ? text[0] : '\0';
        text = half == '\0' ? text : text[1..];
        if (text.Length < 2 || text[0] != 'a' || !TryIndex(text[1..], out var axis) || (half != '\0' && inverted))
        {
            return default;
        }

        return half switch
        {
            '+' => new JoystickSource(JoystickSourceKind.AxisAbove, axis, HalfAxis),
            '-' => new JoystickSource(JoystickSourceKind.AxisBelow, axis, -HalfAxis),
            _ => new JoystickSource(inverted ? JoystickSourceKind.AxisBelow : JoystickSourceKind.AxisAbove, axis, 0),
        };
    }

    private static bool TryIndex(ReadOnlySpan<char> text, out int value) =>
        int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value);
}

/// <summary>The keyboard defaults and reserved keys <see cref="InputSettings.Normalize"/> validates against; <c>KeyboardLayout</c> exposes the same tables.</summary>
public static class KeyboardKeyDefaults
{
    public static IReadOnlyList<int> ReservedKeys { get; } = [0x70, 0x71, 0x72, 0x74, 0x79, 0x7A, 0x7B];

    public static IReadOnlyDictionary<string, int[]> DefaultKeys { get; } = new Dictionary<string, int[]>(StringComparer.Ordinal)
    {
        ["a"] = [0x5A, 0x0D],
        ["b"] = [0x58, 0x1B],
        ["x"] = [0x43],
        ["y"] = [0x56],
        ["leftshoulder"] = [0x51],
        ["rightshoulder"] = [0x45],
        ["lefttrigger"] = [0x52],
        ["righttrigger"] = [0x46],
        ["leftstick"] = [],
        ["rightstick"] = [],
        ["start"] = [0x09, 0x08],
        ["back"] = [],
        ["touchpad"] = [],
        ["touchpad-left"] = [0x54],
        ["touchpad-right"] = [0x59],
        ["dpup"] = [0x26],
        ["dpdown"] = [0x28],
        ["dpleft"] = [0x25],
        ["dpright"] = [0x27],
        ["-leftx"] = [0x41],
        ["+leftx"] = [0x44],
        ["-lefty"] = [0x57],
        ["+lefty"] = [0x53],
        ["-rightx"] = [0x4A],
        ["+rightx"] = [0x4C],
        ["-righty"] = [0x49],
        ["+righty"] = [0x4B],
    };
}
