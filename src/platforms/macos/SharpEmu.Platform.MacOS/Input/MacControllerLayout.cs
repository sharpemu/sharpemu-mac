// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using SharpEmu.HLE.Host;

namespace SharpEmu.Platform.MacOS.Input;

/// <summary>One logical GameController element: where it sits in the raw layout and which profile selector reads it.</summary>
internal readonly record struct MacControllerElement(string Selector, string SdlTarget);

/// <summary>
/// The raw layout macOS controllers are presented in. GameController.framework exposes logical elements (button A, the
/// left thumbstick) rather than device indices, so the launcher's binding capture and the binding strings
/// (<see cref="SharpEmu.Libs.Pad.GamepadProfile.Bindings"/>, SDL syntax) index this fixed table instead: <c>b0</c> is
/// always button A, <c>a4</c> always the left trigger, <c>h0</c> the d-pad. The order never changes (a profile saved
/// today reads the same next year); new elements are only ever appended. Elements a controller lacks keep their index
/// and read as released. Pure, unit tested.
/// </summary>
/// <remarks>
/// Raw axes follow SDL joysticks so the launcher's capture logic applies unchanged: sticks are signed 16-bit with Y
/// growing downward (GameController's Y grows upward and is negated), triggers rest at -32768 and reach 32767 fully
/// pulled. The d-pad is hat 0 with SDL's direction bits (1 up, 2 right, 4 down, 8 left).
/// </remarks>
internal static class MacControllerLayout
{
    public const int HatUp = 1;
    public const int HatRight = 2;
    public const int HatDown = 4;
    public const int HatLeft = 8;

    /// <summary>Bumped only if the identity scheme ever changes; part of every <see cref="Guid"/>.</summary>
    private const byte IdentityVersion = 1;

    public static IReadOnlyList<MacControllerElement> Buttons { get; } =
    [
        new("buttonA", "a"),
        new("buttonB", "b"),
        new("buttonX", "x"),
        new("buttonY", "y"),
        new("leftShoulder", "leftshoulder"),
        new("rightShoulder", "rightshoulder"),
        new("leftThumbstickButton", "leftstick"),
        new("rightThumbstickButton", "rightstick"),
        // GameController names the two system buttons after their Xbox meaning: buttonOptions is Create/Share
        // (SDL's back), buttonMenu is Options/Start.
        new("buttonOptions", "back"),
        new("buttonMenu", "start"),
        new("buttonHome", "guide"),
        new("touchpadButton", "touchpad"),
        new("paddleButton1", "paddle1"),
        new("paddleButton2", "paddle2"),
        new("paddleButton3", "paddle3"),
        new("paddleButton4", "paddle4"),
        // The Xbox Series share button, which SDL also maps to misc1.
        new("buttonShare", "misc1"),
    ];

    public static IReadOnlyList<MacControllerElement> Axes { get; } =
    [
        new("leftThumbstick.xAxis", "leftx"),
        new("leftThumbstick.yAxis", "lefty"),
        new("rightThumbstick.xAxis", "rightx"),
        new("rightThumbstick.yAxis", "righty"),
        new("leftTrigger", "lefttrigger"),
        new("rightTrigger", "righttrigger"),
    ];

    public const int HatCount = 1;

    public const int TriggerAxisStart = 4;

    /// <summary>Bit per element a controller has: buttons from bit 0, axes from bit 32, the d-pad at bit 48.</summary>
    public static ulong ButtonBit(int index) => 1UL << index;

    public static ulong AxisBit(int index) => 1UL << (32 + index);

    public const ulong DpadBit = 1UL << 48;

    /// <summary>
    /// The default binding string for a controller with <paramref name="elements"/>: every element it has, bound to the
    /// PS5 input of the same meaning. What <c>GetMapping</c> reports and what a controller without a profile reads with.
    /// </summary>
    public static string DefaultBindings(ulong elements)
    {
        var fields = new List<string>();
        for (var index = 0; index < Buttons.Count; index++)
        {
            if ((elements & ButtonBit(index)) != 0)
            {
                fields.Add($"{Buttons[index].SdlTarget}:b{index.ToString(CultureInfo.InvariantCulture)}");
            }
        }

        if ((elements & DpadBit) != 0)
        {
            fields.Add($"dpup:h0.{HatUp}");
            fields.Add($"dpright:h0.{HatRight}");
            fields.Add($"dpdown:h0.{HatDown}");
            fields.Add($"dpleft:h0.{HatLeft}");
        }

        for (var index = 0; index < Axes.Count; index++)
        {
            if ((elements & AxisBit(index)) != 0)
            {
                fields.Add($"{Axes[index].SdlTarget}:a{index.ToString(CultureInfo.InvariantCulture)}");
            }
        }

        return string.Join(',', fields);
    }

    /// <summary>
    /// The controller identity profiles are keyed by: 32 hex digits like an SDL GUID, so the shared settings format
    /// accepts it, but in a namespace of its own. Bytes 0-1 hold "GC" where SDL stores a bus type (SDL never uses
    /// 0x4347), bytes 14-15 the identity version where SDL stores its driver signature, and the middle a SHA-256 prefix
    /// of the product category, the profile class and the element set. A Windows or Linux profile therefore never
    /// matches a macOS controller (its raw indices mean other elements there) and stays in the settings untouched, and
    /// the reverse. Model-level like SDL's GUID: two pads GameController presents identically share one profile, which
    /// is right because their raw layout is identical; the Bluetooth name the user gave a pad is left out so renaming it
    /// keeps its profile.
    /// </summary>
    public static string Guid(string? productCategory, string? profileClass, ulong elements)
    {
        var identity = Encoding.UTF8.GetBytes(
            $"{productCategory ?? string.Empty}\n{profileClass ?? string.Empty}\n{elements.ToString("X16", CultureInfo.InvariantCulture)}");
        var hash = SHA256.HashData(identity);
        Span<byte> guid = stackalloc byte[16];
        guid[0] = (byte)'G';
        guid[1] = (byte)'C';
        hash.AsSpan(0, 12).CopyTo(guid[2..14]);
        guid[14] = IdentityVersion;
        guid[15] = 0;
        return Convert.ToHexStringLower(guid);
    }

    /// <summary>Whether <paramref name="guid"/> is a macOS GameController identity (see <see cref="Guid"/>).</summary>
    public static bool IsMacIdentity(string? guid) =>
        guid is { Length: 32 } && guid.StartsWith("4743", StringComparison.OrdinalIgnoreCase);

    /// <summary>The device path that tells identical controllers apart: their order among the connected controllers
    /// with the same identity.</summary>
    public static string Path(int twinIndex) => $"gc:{twinIndex.ToString(CultureInfo.InvariantCulture)}";

    /// <summary>Raw stick axis from a GameController value in [-1, 1]; <paramref name="flip"/> negates Y.</summary>
    public static short StickAxis(float value, bool flip)
    {
        var scaled = (int)MathF.Round(Math.Clamp(flip ? -value : value, -1f, 1f) * 32767f);
        return (short)Math.Clamp(scaled, short.MinValue, short.MaxValue);
    }

    /// <summary>Raw trigger axis from a GameController value in [0, 1]: -32768 at rest, 32767 fully pulled.</summary>
    public static short TriggerAxis(float value) =>
        (short)Math.Clamp((int)MathF.Round((Math.Clamp(value, 0f, 1f) * 65535f) - 32768f), short.MinValue, short.MaxValue);

    /// <summary>The d-pad hat value from its four directions.</summary>
    public static byte Hat(bool up, bool right, bool down, bool left) =>
        (byte)((up ? HatUp : 0) | (right ? HatRight : 0) | (down ? HatDown : 0) | (left ? HatLeft : 0));

    /// <summary>The profile selector of the element a raw source names, for its readable name; null when the index is
    /// outside the layout.</summary>
    public static string? ElementSelector(char kind, int index, int hatDirection = 0) => kind switch
    {
        'b' when (uint)index < (uint)Buttons.Count => Buttons[index].Selector,
        'a' when (uint)index < (uint)Axes.Count => Axes[index].Selector,
        'h' when index == 0 => hatDirection switch
        {
            HatUp => "dpad.up",
            HatRight => "dpad.right",
            HatDown => "dpad.down",
            HatLeft => "dpad.left",
            _ => "dpad",
        },
        _ => null,
    };

    /// <summary>The pad type a profile class or GCProductCategory names; pure.</summary>
    public static HostGamepadType TypeOf(string? profileClass, string? productCategory) => profileClass switch
    {
        "GCDualSenseGamepad" => HostGamepadType.DualSense,
        "GCDualShockGamepad" => HostGamepadType.DualShock4,
        "GCXboxGamepad" => HostGamepadType.Xbox,
        _ => MacGameControllerGamepad.MapProductCategory(productCategory),
    };
}
