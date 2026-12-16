// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.Versioning;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;

namespace SharpEmu.Platform.MacOS.Input;

/// <summary>
/// Gamepad input and output through GameController.framework — the macOS
/// replacement for the SDL gamepad path.
/// </summary>
/// <remarks>
/// GameController wants the main thread: controller connect/disconnect arrives as
/// main-queue notifications and the profile snapshots are read from the run loop.
/// This type is therefore created and polled exclusively from the AppKit window
/// loop (<see cref="Windowing.MacHostWindow"/>), and the <see cref="IHostGamepadOutput"/>
/// calls that arrive from guest threads only record intent under a lock; the
/// polling tick applies it. Connect/disconnect is detected by comparing
/// <c>+[GCController controllers]</c> each tick (<see cref="GameControllerSource"/>)
/// rather than by installing an NSNotificationCenter observer, which keeps this
/// file free of Objective-C subclassing while still reacting within one frame.
///
/// The controller and its mapping follow the launcher's input settings
/// (<see cref="LiveInputSettings"/>, updated while the game runs): the chosen
/// device, its binding string, stick dead zones and touch-pad halves, and its
/// profile slot (<see cref="HostGamepadState.InputProfile"/>), exactly as the SDL
/// window applies them; the active controller is reported for the in-game menu.
///
/// <c>GCController.shouldMonitorBackgroundEvents</c> is deliberately left alone:
/// the SDL window only fed the guest while focused, and
/// <see cref="HostWindowInput.SetFocused"/> keeps those semantics.
/// </remarks>
[SupportedOSPlatform("macos")]
internal sealed class MacGameControllerGamepad : IHostGamepadOutput, IDisposable
{
    private readonly object _outputGate = new();
    private readonly IGameControllerSource _source;
    private readonly IDisposable? _ownedSource;
    private readonly MacControllerReader _reader;
    private readonly Func<InputSettings> _settings;
    private readonly RawControllerInputs _inputs = new();

    private GameControllerDevice? _device;
    private InputSettings? _profileSettings;
    private GamepadProfile? _padProfile;
    private byte _profileSlot;
    private nint _controller;
    private nint _profile;
    private string _name = "GameController gamepad";
    private HostGamepadType _type = HostGamepadType.Generic;
    private bool _supportsAdaptiveTriggers;
    private bool _supportsTouchpad;

    private MacHapticMotor? _leftHandle;
    private MacHapticMotor? _rightHandle;
    private MacHapticMotor? _leftTriggerMotor;
    private MacHapticMotor? _rightTriggerMotor;

    // Pending output state, written by guest threads and applied on the main thread.
    private byte _largeMotor;
    private byte _smallMotor;
    private byte _leftTriggerRumble;
    private byte _rightTriggerRumble;
    private bool _rumbleDirty;
    // Timed rumble (SetHapticRumble) layered over the steady motors until it expires, as the SDL adapter does.
    private byte _hapticLargeMotor;
    private byte _hapticSmallMotor;
    private long _hapticExpiresAt;
    private bool _hapticApplied;
    private uint _lightbar = 0x000040;
    private bool _lightbarDirty = true;
    private HostAdaptiveTriggerEffect? _pendingLeftEffect;
    private HostAdaptiveTriggerEffect? _pendingRightEffect;
    private bool _effectsDirty;
    private bool _disposed;

    private readonly bool _outputEnabled;

    public MacGameControllerGamepad()
        : this(new GameControllerSource(), outputEnabled: true, settings: null, ownsSource: true)
    {
    }

    /// <param name="source">Where controllers come from: GameController in the app, a scripted source in tests.</param>
    /// <param name="outputEnabled">False when nothing may drive the pad's rumble, lightbar or triggers.</param>
    /// <param name="settings">The input settings; null reads <see cref="LiveInputSettings.Current"/> and polls its
    /// channel for live changes.</param>
    internal MacGameControllerGamepad(IGameControllerSource source, bool outputEnabled, Func<InputSettings>? settings, bool ownsSource = false)
    {
        _source = source;
        _ownedSource = ownsSource ? source as IDisposable : null;
        _reader = new MacControllerReader(source);
        _outputEnabled = outputEnabled;
        _settings = settings ?? PollLiveSettings;
    }

    public bool IsConnected => _device is not null;

    /// <summary>The controller being read, for tests and diagnostics.</summary>
    internal GameControllerDevice? Device => _device;

    private static InputSettings PollLiveSettings()
    {
        LiveInputSettings.Poll(Stopwatch.GetTimestamp());
        return LiveInputSettings.Current;
    }

    /// <summary>
    /// One tick of the window loop: follows the input settings, reconciles the
    /// connected controller, applies queued output, and publishes a fresh
    /// snapshot to <see cref="HostWindowInput"/>. Main thread only.
    /// </summary>
    public void Poll()
    {
        if (_disposed)
        {
            return;
        }

        var pool = MacObjC.objc_autoreleasePoolPush();
        try
        {
            if (!TryReadState(out var state))
            {
                HostWindowInput.ClearGamepad();
                return;
            }

            if (_outputEnabled)
            {
                ApplyPendingOutput();
            }

            HostWindowInput.SetGamepad(_name, state);
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[PAD][WARN] GameController poll failed: {exception.Message}");
        }
        finally
        {
            MacObjC.objc_autoreleasePoolPop(pool);
        }
    }

    /// <summary>Chooses the controller and reads it with its profile. Main thread only.</summary>
    internal bool TryReadState(out HostGamepadState state)
    {
        state = default;
        var settings = _settings();
        SyncConnectedController(settings);
        if (_device is not { } device)
        {
            return false;
        }

        if (!ReferenceEquals(settings, _profileSettings))
        {
            _profileSettings = settings;
            _padProfile = settings.Find(device.Guid);
            _profileSlot = settings.ProfileSlot(device.Guid);
        }

        if (!_reader.TryRead(device, _padProfile, _inputs, out state))
        {
            Console.Error.WriteLine("[PAD][INFO] GameController gamepad disconnected.");
            CloseController();
            return false;
        }

        state = state with
        {
            InputProfile = _profileSlot,
            // GameController exposes no wired/wireless transport for a pad, so
            // the guest sees Unknown rather than a guess.
            Connection = HostGamepadConnection.Unknown,
            Motion = ReadMotion(),
            Touch = ReadTouch(),
            BatteryPercent = ReadBatteryPercent(),
        };
        return true;
    }

    // ---- Connection ----

    private void SyncConnectedController(InputSettings settings)
    {
        _reader.Refresh();
        var chosen = _reader.Choose(settings);
        if (_device is { } current)
        {
            var stillConnected = _reader.TryFind(current.Id, out _);
            if (stillConnected && chosen is { } better && better.Id != current.Id &&
                MacControllerReader.Rank(better, settings) <= MacControllerReader.Rank(current, settings))
            {
                return;
            }

            if (stillConnected && chosen?.Id == current.Id)
            {
                return;
            }

            Console.Error.WriteLine(stillConnected
                ? "[PAD][INFO] GameController gamepad released for the chosen controller."
                : "[PAD][INFO] GameController gamepad disconnected.");
            CloseController();
        }

        if (chosen is { } selected)
        {
            OpenController(selected, settings);
        }
    }

    private void OpenController(in GameControllerDevice device, InputSettings settings)
    {
        _device = device;
        _profileSettings = null;
        _controller = device.Controller == 0 ? 0 : MacObjC.Send(device.Controller, MacObjC.Selector("retain"));
        _profile = device.Profile == 0 ? 0 : MacObjC.Send(device.Profile, MacObjC.Selector("retain"));
        _type = device.Type;
        _name = device.Name;
        _supportsAdaptiveTriggers = _profile != 0 && _type == HostGamepadType.DualSense &&
            MacObjC.Responds(
                MacObjC.Send(_profile, MacObjC.Selector("leftTrigger")),
                "setModeOff");
        _supportsTouchpad = _profile != 0 && MacObjC.Responds(_profile, "touchpadPrimary");
        CreateHaptics();
        var motionFed = _outputEnabled && _controller != 0 && MacMotionFeed.Attach(_controller);
        // A fresh pad starts from the configured lightbar colour and silent motors.
        lock (_outputGate)
        {
            _lightbarDirty = true;
            _rumbleDirty = true;
            _effectsDirty = _supportsAdaptiveTriggers;
        }

        LiveInputSettings.SetActiveController(device.Guid, device.Name);
        if (settings.Device is not null && MacControllerReader.Rank(device, settings) < 3)
        {
            Console.Error.WriteLine($"[PAD][INFO] The chosen controller is not connected; {device.Name} is used until it is.");
        }

        Console.Error.WriteLine(
            $"[PAD][INFO] GameController gamepad connected: {_name} type={_type} " +
            $"adaptive_triggers={_supportsAdaptiveTriggers} touchpad={_supportsTouchpad} motion_feed={motionFed} " +
            $"profile={(settings.Find(device.Guid) is null ? "default" : "custom")}");
    }

    /// <summary>GCProductCategory* string to host pad type. Pure — unit tested.</summary>
    internal static HostGamepadType MapProductCategory(string? productCategory) => productCategory switch
    {
        "DualSense" => HostGamepadType.DualSense,
        "DualShock 4" => HostGamepadType.DualShock4,
        // GCProductCategoryXboxOne ("Xbox One") also names the Series X|S pads.
        { } category when category.StartsWith("Xbox", StringComparison.Ordinal) => HostGamepadType.Xbox,
        _ => HostGamepadType.Generic,
    };

    private void CreateHaptics()
    {
        if (!_outputEnabled || _controller == 0)
        {
            return;
        }

        var haptics = MacObjC.Send(_controller, MacObjC.Selector("haptics"));
        if (haptics == 0)
        {
            Console.Error.WriteLine("[PAD][INFO] GameController gamepad has no haptics; rumble is disabled.");
            return;
        }

        _leftHandle = MacHapticMotor.TryCreate(haptics, "GCHapticsLocalityLeftHandle", "left handle");
        _rightHandle = MacHapticMotor.TryCreate(haptics, "GCHapticsLocalityRightHandle", "right handle");
        _leftTriggerMotor = MacHapticMotor.TryCreate(haptics, "GCHapticsLocalityLeftTrigger", "left trigger");
        _rightTriggerMotor = MacHapticMotor.TryCreate(haptics, "GCHapticsLocalityRightTrigger", "right trigger");
    }

    private void CloseController()
    {
        if (_outputEnabled && _controller != 0)
        {
            MacMotionFeed.Detach(_controller);
        }

        _leftHandle?.Dispose();
        _rightHandle?.Dispose();
        _leftTriggerMotor?.Dispose();
        _rightTriggerMotor?.Dispose();
        _leftHandle = null;
        _rightHandle = null;
        _leftTriggerMotor = null;
        _rightTriggerMotor = null;

        MacObjC.Release(_profile);
        MacObjC.Release(_controller);
        _profile = 0;
        _controller = 0;
        _device = null;
        _profileSettings = null;
        _padProfile = null;
        _profileSlot = 0;
        _type = HostGamepadType.Generic;
        _supportsAdaptiveTriggers = false;
        _supportsTouchpad = false;
        LiveInputSettings.SetActiveController(null, null);
        HostWindowInput.ClearGamepad();
    }

    // ---- Input ----

    private HostMotionState ReadMotion()
    {
        if (_controller == 0)
        {
            return default;
        }

        var motion = MacObjC.Send(_controller, MacObjC.Selector("motion"));
        if (motion == 0)
        {
            return default;
        }

        var hasAcceleration = MacMotionFeed.TryReadAcceleration(motion, out var acceleration);
        var hasRotation = MacMotionFeed.HasRotationRate(motion);
        if (!hasAcceleration && !hasRotation)
        {
            return default;
        }

        // GCMotion reports acceleration in g; SDL_SENSOR_ACCEL reported m/s^2, so
        // scale to keep guest-visible magnitudes identical.
        acceleration.X *= StandardGravity;
        acceleration.Y *= StandardGravity;
        acceleration.Z *= StandardGravity;

        // GCMotion rotationRate is radians/second, the same unit SDL's gyro used.
        var rotation = hasRotation
            ? MacObjC.SendVector3(motion, MacObjC.Selector("rotationRate"))
            : default;
        return new HostMotionState(
            true,
            (float)acceleration.X,
            (float)acceleration.Y,
            (float)acceleration.Z,
            (float)rotation.X,
            (float)rotation.Y,
            (float)rotation.Z);
    }

    private const double StandardGravity = 9.80665;

    private static float ReadAxis(nint owner, string selector)
    {
        if (owner == 0)
        {
            return 0f;
        }

        var input = MacObjC.Send(owner, MacObjC.Selector(selector));
        return input == 0 ? 0f : MacObjC.SendFloat(input, MacObjC.Selector("value"));
    }

    private HostTouchState ReadTouch()
    {
        if (!_supportsTouchpad)
        {
            return default;
        }

        return new HostTouchState(
            ReadTouchPoint("touchpadPrimary", 0),
            ReadTouchPoint("touchpadSecondary", 1));
    }

    /// <summary>
    /// GameController models the DualSense/DualShock touchpad as two direction
    /// pads and exposes no explicit "finger down" flag, so a non-zero position
    /// (or a pressed touchpad button) stands in for contact. A finger resting at
    /// the exact centre therefore reads as lifted — the one touchpad behaviour
    /// that is weaker than the SDL path.
    /// </summary>
    private HostTouchPoint ReadTouchPoint(string selector, byte id)
    {
        var pad = MacObjC.Send(_profile, MacObjC.Selector(selector));
        if (pad == 0)
        {
            return default;
        }

        var x = ReadAxis(pad, "xAxis");
        var y = ReadAxis(pad, "yAxis");
        if (x == 0f && y == 0f)
        {
            return default;
        }

        return new HostTouchPoint(
            true,
            id,
            Math.Clamp((x + 1f) / 2f, 0f, 1f),
            Math.Clamp((1f - y) / 2f, 0f, 1f));
    }

    private byte ReadBatteryPercent()
    {
        if (_controller == 0 || !MacObjC.Responds(_controller, "battery"))
        {
            return 0;
        }

        var battery = MacObjC.Send(_controller, MacObjC.Selector("battery"));
        if (battery == 0)
        {
            return 0;
        }

        var level = MacObjC.SendFloat(battery, MacObjC.Selector("batteryLevel"));
        return (byte)Math.Clamp((int)MathF.Round(level * 100f), 0, 100);
    }

    // ---- Output (IHostGamepadOutput) ----

    public void SetRumble(byte largeMotor, byte smallMotor)
    {
        lock (_outputGate)
        {
            _largeMotor = largeMotor;
            _smallMotor = smallMotor;
            _rumbleDirty = true;
        }
    }

    public void SetHapticRumble(byte largeMotor, byte smallMotor, uint durationMs)
    {
        lock (_outputGate)
        {
            _hapticLargeMotor = largeMotor;
            _hapticSmallMotor = smallMotor;
            _hapticExpiresAt = Environment.TickCount64 + durationMs;
            _rumbleDirty = true;
        }
    }

    public void SetTriggerRumble(byte? leftTrigger, byte? rightTrigger)
    {
        lock (_outputGate)
        {
            if (leftTrigger is { } left)
            {
                _leftTriggerRumble = left;
            }

            if (rightTrigger is { } right)
            {
                _rightTriggerRumble = right;
            }

            _rumbleDirty = true;
        }
    }

    public void SetAdaptiveTriggerEffect(
        HostAdaptiveTriggerEffect? leftTrigger,
        HostAdaptiveTriggerEffect? rightTrigger)
    {
        lock (_outputGate)
        {
            if (leftTrigger is { } left)
            {
                _pendingLeftEffect = left;
            }

            if (rightTrigger is { } right)
            {
                _pendingRightEffect = right;
            }

            _effectsDirty = true;
            // Pads without adaptive triggers fall back to trigger rumble at the
            // effect's own fallback strength, exactly as the SDL path did.
            if (!_supportsAdaptiveTriggers)
            {
                if (leftTrigger is { } fallbackLeft)
                {
                    _leftTriggerRumble = fallbackLeft.FallbackStrength;
                }

                if (rightTrigger is { } fallbackRight)
                {
                    _rightTriggerRumble = fallbackRight.FallbackStrength;
                }

                _rumbleDirty = true;
            }
        }
    }

    public void SetLightbar(byte red, byte green, byte blue)
    {
        lock (_outputGate)
        {
            _lightbar = (uint)((red << 16) | (green << 8) | blue);
            _lightbarDirty = true;
        }
    }

    public void ResetLightbar() => SetLightbar(0, 0, 64);

    private void ApplyPendingOutput()
    {
        byte largeMotor;
        byte smallMotor;
        byte leftTriggerRumble;
        byte rightTriggerRumble;
        uint lightbar;
        bool rumbleDirty;
        bool lightbarDirty;
        bool effectsDirty;
        HostAdaptiveTriggerEffect? leftEffect;
        HostAdaptiveTriggerEffect? rightEffect;
        lock (_outputGate)
        {
            var hapticActive = _hapticExpiresAt - Environment.TickCount64 > 0
                && (_hapticLargeMotor | _hapticSmallMotor) != 0;
            if (_hapticApplied && !hapticActive)
            {
                _rumbleDirty = true; // the timed rumble ran out: drop back to the steady motors
            }

            _hapticApplied = hapticActive;
            largeMotor = Math.Max(_largeMotor, hapticActive ? _hapticLargeMotor : (byte)0);
            smallMotor = Math.Max(_smallMotor, hapticActive ? _hapticSmallMotor : (byte)0);
            leftTriggerRumble = _leftTriggerRumble;
            rightTriggerRumble = _rightTriggerRumble;
            lightbar = _lightbar;
            rumbleDirty = _rumbleDirty;
            lightbarDirty = _lightbarDirty;
            effectsDirty = _effectsDirty;
            leftEffect = _pendingLeftEffect;
            rightEffect = _pendingRightEffect;
            _rumbleDirty = false;
            _lightbarDirty = false;
            _effectsDirty = false;
        }

        if (rumbleDirty)
        {
            _leftHandle?.SetIntensity(largeMotor);
            _rightHandle?.SetIntensity(smallMotor);
            _leftTriggerMotor?.SetIntensity(leftTriggerRumble);
            _rightTriggerMotor?.SetIntensity(rightTriggerRumble);
        }

        if (lightbarDirty)
        {
            ApplyLightbar(lightbar);
        }

        if (effectsDirty && _supportsAdaptiveTriggers)
        {
            if (leftEffect is { } left)
            {
                ApplyAdaptiveTrigger("leftTrigger", MacAdaptiveTriggerMapping.Map(left));
            }

            if (rightEffect is { } right)
            {
                ApplyAdaptiveTrigger("rightTrigger", MacAdaptiveTriggerMapping.Map(right));
            }
        }
    }

    private void ApplyLightbar(uint color)
    {
        var light = MacObjC.Send(_controller, MacObjC.Selector("light"));
        var colorClass = MacObjC.Class("GCColor");
        if (light == 0 || colorClass == 0)
        {
            return;
        }

        var value = MacObjC.SendInitWithRgb(
            MacObjC.Send(colorClass, MacObjC.Selector("alloc")),
            MacObjC.Selector("initWithRed:green:blue:"),
            ((color >> 16) & 0xFF) / 255f,
            ((color >> 8) & 0xFF) / 255f,
            (color & 0xFF) / 255f);
        if (value == 0)
        {
            return;
        }

        try
        {
            MacObjC.SendVoid(light, MacObjC.Selector("setColor:"), value);
        }
        finally
        {
            MacObjC.Release(value);
        }
    }

    /// <summary>
    /// Issues the mapped GCDualSenseAdaptiveTrigger call. The positional setters
    /// (per-zone resistance/amplitude), which match the guest payload exactly, are
    /// used when the OS has them; otherwise the single-boundary setters take the
    /// first active zone and the peak level.
    /// </summary>
    private void ApplyAdaptiveTrigger(string triggerSelector, MacAdaptiveTriggerCommand command)
    {
        var trigger = MacObjC.Send(_profile, MacObjC.Selector(triggerSelector));
        if (trigger == 0)
        {
            return;
        }

        switch (command.Mode)
        {
            case MacAdaptiveTriggerMode.Feedback:
                if (command.HasPositions &&
                    MacObjC.Responds(trigger, "setModeFeedbackWithResistiveStrengths:"))
                {
                    MacObjC.SendVoidTriggerPositions(
                        trigger,
                        MacObjC.Selector("setModeFeedbackWithResistiveStrengths:"),
                        MacTriggerPositions.FromSpan(command.Positions));
                    return;
                }

                MacObjC.SendVoidFloat2(
                    trigger,
                    MacObjC.Selector("setModeFeedbackWithStartPosition:resistiveStrength:"),
                    command.StartPosition,
                    command.Strength);
                return;

            case MacAdaptiveTriggerMode.Weapon:
                MacObjC.SendVoidFloat3(
                    trigger,
                    MacObjC.Selector("setModeWeaponWithStartPosition:endPosition:resistiveStrength:"),
                    command.StartPosition,
                    command.EndPosition,
                    command.Strength);
                return;

            case MacAdaptiveTriggerMode.Vibration:
                if (command.HasPositions &&
                    MacObjC.Responds(trigger, "setModeVibrationWithAmplitudes:frequency:"))
                {
                    MacObjC.SendVoidTriggerPositionsFloat(
                        trigger,
                        MacObjC.Selector("setModeVibrationWithAmplitudes:frequency:"),
                        MacTriggerPositions.FromSpan(command.Positions),
                        command.Frequency);
                    return;
                }

                MacObjC.SendVoidFloat3(
                    trigger,
                    MacObjC.Selector("setModeVibrationWithStartPosition:amplitude:frequency:"),
                    command.StartPosition,
                    command.Strength,
                    command.Frequency);
                return;

            default:
                MacObjC.SendVoid(trigger, MacObjC.Selector("setModeOff"));
                return;
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        var pool = MacObjC.objc_autoreleasePoolPush();
        try
        {
            if (_controller != 0 && _supportsAdaptiveTriggers)
            {
                ApplyAdaptiveTrigger("leftTrigger", MacAdaptiveTriggerCommand.Off);
                ApplyAdaptiveTrigger("rightTrigger", MacAdaptiveTriggerCommand.Off);
            }

            if (_device is not null)
            {
                CloseController();
            }

            _ownedSource?.Dispose();
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[PAD][WARN] GameController teardown failed: {exception.Message}");
        }
        finally
        {
            MacObjC.objc_autoreleasePoolPop(pool);
        }
    }
}
