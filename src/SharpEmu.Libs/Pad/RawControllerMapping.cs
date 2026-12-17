// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SharpEmu.Logging;

namespace SharpEmu.Libs.Pad;

/// <summary>Reads a <see cref="JoystickSource"/> from a controller's raw elements, with the thresholds the SDL adapter
/// uses on an SDL joystick, so a touch-pad half or button bound to the same source behaves the same on every backend.</summary>
public static class RawJoystickSource
{
    /// <summary>Whether the source is held; also false when the controller has no such element (see
    /// <see cref="Exists"/>).</summary>
    public static bool IsHeld(this JoystickSource source, RawControllerInputs inputs) => source.Kind switch
    {
        JoystickSourceKind.Button => (uint)source.Index < (uint)inputs.Buttons.Length && inputs.Buttons[source.Index],
        JoystickSourceKind.Hat => (uint)source.Index < (uint)inputs.Hats.Length && (inputs.Hats[source.Index] & source.Value) != 0,
        JoystickSourceKind.AxisAbove => (uint)source.Index < (uint)inputs.Axes.Length && inputs.Axes[source.Index] > source.Value,
        JoystickSourceKind.AxisBelow => (uint)source.Index < (uint)inputs.Axes.Length && inputs.Axes[source.Index] < source.Value,
        _ => false,
    };

    /// <summary>Whether the controller has the element the source names.</summary>
    public static bool Exists(this JoystickSource source, RawControllerInputs inputs) => source.Kind switch
    {
        JoystickSourceKind.Button => (uint)source.Index < (uint)inputs.Buttons.Length,
        JoystickSourceKind.Hat => (uint)source.Index < (uint)inputs.Hats.Length,
        JoystickSourceKind.AxisAbove or JoystickSourceKind.AxisBelow => (uint)source.Index < (uint)inputs.Axes.Length,
        _ => true,
    };
}

/// <summary>
/// A per-controller binding string in SDL game-controller mapping syntax (<c>a:b0,leftx:a0,dpup:h0.1,lefttrigger:+a2</c>),
/// evaluated against the controller's raw elements into the PS5 pad state. SDL applies these strings itself; a backend
/// without SDL (GameController.framework on macOS) evaluates the same strings here, so <see cref="GamepadProfile.Bindings"/>
/// keeps one format on every platform and the launcher's binding capture (<c>ControllerMapping.DetectSource</c>) writes
/// sources this class reads.
/// </summary>
/// <remarks>
/// Semantics follow SDL's: a button or hat source drives an axis to the end of its output range while held; a full axis
/// drives a trigger over its whole travel and a half axis (<c>+a2</c>) over its half; an inverted axis (<c>a0~</c>) is
/// negated; an axis source presses a button past the middle of its input range (<see cref="RawJoystickSource"/>). When
/// several sources drive one axis the strongest wins, which keeps <c>-leftx:b1,+leftx:b2</c> pairs working while polled.
/// Fields that name no PS5 input or no raw source are kept out of the evaluation and reported in
/// <see cref="RejectedFields"/>; SDL's metadata fields (<c>platform</c>, <c>crc</c>, <c>hint</c>) and its inputs the PS5
/// pad lacks (paddles, <c>misc2</c>+) are accepted and ignored.
/// </remarks>
public sealed class RawControllerMapping
{
    private const int HalfAxisThreshold = 64;
    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");
    private static long _missingSourceReads;

    private static readonly Dictionary<string, HostGamepadButtons> ButtonTargets = new(StringComparer.Ordinal)
    {
        ["a"] = HostGamepadButtons.Cross,
        ["b"] = HostGamepadButtons.Circle,
        ["x"] = HostGamepadButtons.Square,
        ["y"] = HostGamepadButtons.Triangle,
        ["leftshoulder"] = HostGamepadButtons.L1,
        ["rightshoulder"] = HostGamepadButtons.R1,
        ["leftstick"] = HostGamepadButtons.L3,
        ["rightstick"] = HostGamepadButtons.R3,
        ["start"] = HostGamepadButtons.Options,
        ["back"] = HostGamepadButtons.Create,
        ["guide"] = HostGamepadButtons.Ps,
        ["touchpad"] = HostGamepadButtons.TouchPad,
        ["misc1"] = HostGamepadButtons.Mic,
        ["dpup"] = HostGamepadButtons.Up,
        ["dpdown"] = HostGamepadButtons.Down,
        ["dpleft"] = HostGamepadButtons.Left,
        ["dpright"] = HostGamepadButtons.Right,
    };

    private static readonly string[] AxisTargets = ["leftx", "lefty", "rightx", "righty", "lefttrigger", "righttrigger"];

    private static readonly HashSet<string> IgnoredFields = new(StringComparer.Ordinal)
    {
        "platform", "crc", "hint", "type", "face", "sdk>=", "sdk<=",
        "paddle1", "paddle2", "paddle3", "paddle4", "misc2", "misc3", "misc4", "misc5", "misc6",
    };

    private readonly Binding[] _bindings;
    private int _missingSourceLogged;

    private RawControllerMapping(string bindings, Binding[] parsed, IReadOnlyList<string> rejected)
    {
        Bindings = bindings;
        _bindings = parsed;
        RejectedFields = rejected;
    }

    /// <summary>The binding string this mapping was parsed from.</summary>
    public string Bindings { get; }

    /// <summary>Fields of <see cref="Bindings"/> that name no PS5 input or no raw source; never evaluated.</summary>
    public IReadOnlyList<string> RejectedFields { get; }

    /// <summary>Reads, process-wide, whose mapping named an element the controller does not have.</summary>
    public static long MissingSourceReads => Interlocked.Read(ref _missingSourceReads);

    public static RawControllerMapping Parse(string? bindings)
    {
        var text = bindings ?? string.Empty;
        var parsed = new List<Binding>();
        var rejected = new List<string>();
        foreach (var raw in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var colon = raw.IndexOf(':');
            if (colon <= 0)
            {
                rejected.Add(raw);
                continue;
            }

            var target = raw[..colon];
            var sourceText = raw[(colon + 1)..];
            if (IgnoredFields.Contains(target))
            {
                continue;
            }

            var outputHalf = target[0] is '+' or '-' ? target[0] : '\0';
            var targetName = outputHalf == '\0' ? target : target[1..];
            var source = ParseSource(sourceText, out var sourceHalf, out var inverted);
            if (source.Kind == JoystickSourceKind.None)
            {
                rejected.Add(raw);
                continue;
            }

            if (outputHalf == '\0' && ButtonTargets.TryGetValue(targetName, out var button))
            {
                parsed.Add(new Binding(button, -1, '\0', source, sourceHalf, inverted));
                continue;
            }

            var axis = Array.IndexOf(AxisTargets, targetName);
            if (axis >= 0 && !(outputHalf != '\0' && axis >= 4))
            {
                parsed.Add(new Binding(HostGamepadButtons.None, axis, outputHalf, source, sourceHalf, inverted));
                continue;
            }

            rejected.Add(raw);
        }

        return new RawControllerMapping(text, [.. parsed], rejected);
    }

    /// <summary>The number of bound sources that name an element <paramref name="inputs"/> does not have.</summary>
    public int CountMissingSources(RawControllerInputs inputs)
    {
        var missing = 0;
        foreach (var binding in _bindings)
        {
            if (!binding.Source.Exists(inputs))
            {
                missing++;
            }
        }

        return missing;
    }

    /// <summary>
    /// The PS5 pad state the bindings produce from <paramref name="inputs"/>, with the stick dead zones and the touch-pad
    /// half bindings applied. Type, connection, motion, touch, battery and input profile are the caller's.
    /// </summary>
    /// <param name="owner">Names the controller in the one warning logged when a source names a missing element.</param>
    public HostGamepadState Map(RawControllerInputs inputs, StickDeadZones deadZones, TouchPadBindings touchPad, string owner)
    {
        var buttons = HostGamepadButtons.None;
        Span<int> axes = stackalloc int[AxisTargets.Length];
        var missing = 0;
        foreach (var binding in _bindings)
        {
            if (!binding.Source.Exists(inputs))
            {
                missing++;
                continue;
            }

            if (binding.Button != HostGamepadButtons.None)
            {
                if (binding.Source.IsHeld(inputs))
                {
                    buttons |= binding.Button;
                }

                continue;
            }

            if (AxisValue(binding, inputs) is { } value && Math.Abs(value) > Math.Abs(axes[binding.Axis]))
            {
                axes[binding.Axis] = value;
            }
        }

        if (missing != 0)
        {
            Interlocked.Increment(ref _missingSourceReads);
            if (Interlocked.Exchange(ref _missingSourceLogged, 1) == 0)
            {
                Log.Warn($"The mapping of {owner} binds {missing} element(s) the controller does not have; they read as released: {Bindings}");
            }
        }

        if (touchPad.Left.IsHeld(inputs))
        {
            buttons |= HostGamepadButtons.TouchPadLeft;
        }

        if (touchPad.Right.IsHeld(inputs))
        {
            buttons |= HostGamepadButtons.TouchPadRight;
        }

        var leftTrigger = ToTriggerByte(ClampShort(axes[4]));
        var rightTrigger = ToTriggerByte(ClampShort(axes[5]));
        if (leftTrigger > HalfAxisThreshold)
        {
            buttons |= HostGamepadButtons.L2;
        }

        if (rightTrigger > HalfAxisThreshold)
        {
            buttons |= HostGamepadButtons.R2;
        }

        var (leftX, leftY) = StickDeadZone.Apply(ClampShort(axes[0]), ClampShort(axes[1]), deadZones.Left);
        var (rightX, rightY) = StickDeadZone.Apply(ClampShort(axes[2]), ClampShort(axes[3]), deadZones.Right);
        return new HostGamepadState(
            Connected: true,
            Buttons: buttons,
            LeftX: ToStickByte(leftX),
            LeftY: ToStickByte(leftY),
            RightX: ToStickByte(rightX),
            RightY: ToStickByte(rightY),
            LeftTrigger: leftTrigger,
            RightTrigger: rightTrigger);
    }

    // The SDL adapter's 16-bit axis to pad byte conversions, bit for bit, so stick centres and trigger ramps do not
    // move with the backend.
    public static byte ToStickByte(short value) => (byte)Math.Clamp(((value + 32768) * 255 + 32767) / 65535, 0, 255);

    public static byte ToTriggerByte(short value) => (byte)Math.Clamp(value * 255 / 32767, 0, 255);

    private static int? AxisValue(in Binding binding, RawControllerInputs inputs)
    {
        var trigger = binding.Axis >= 4;
        int input;
        bool halfInput;
        if (binding.Source.Kind is JoystickSourceKind.Button or JoystickSourceKind.Hat)
        {
            if (!binding.Source.IsHeld(inputs))
            {
                return null;
            }

            return binding.OutputHalf == '-' ? -32768 : 32767;
        }

        var raw = (int)inputs.Axes[binding.Source.Index];
        switch (binding.SourceHalf)
        {
            case '+':
                input = Math.Max(0, raw);
                halfInput = true;
                break;
            case '-':
                input = Math.Min(32767, -Math.Min(0, raw));
                halfInput = true;
                break;
            default:
                input = binding.Inverted ? Math.Clamp(-raw, -32768, 32767) : raw;
                halfInput = false;
                break;
        }

        if (binding.OutputHalf != '\0' || trigger)
        {
            var magnitude = halfInput ? input : (input + 32768) / 2;
            return binding.OutputHalf == '-' ? -magnitude : magnitude;
        }

        return halfInput ? (input * 2) - 32767 : input;
    }

    private static JoystickSource ParseSource(string text, out char half, out bool inverted)
    {
        half = text.Length > 0 && text[0] is '+' or '-' ? text[0] : '\0';
        inverted = text.EndsWith('~');
        return JoystickSource.Parse(text);
    }

    private static short ClampShort(int value) => (short)Math.Clamp(value, short.MinValue, short.MaxValue);

    private readonly record struct Binding(
        HostGamepadButtons Button,
        int Axis,
        char OutputHalf,
        JoystickSource Source,
        char SourceHalf,
        bool Inverted);
}
