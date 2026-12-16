// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;
using SharpEmu.Logging;

namespace SharpEmu.Platform.MacOS.Input;

/// <summary>One connected controller as the macOS readers see it.</summary>
/// <param name="Id">Stable while the controller stays connected; never reused within the process.</param>
/// <param name="Controller">The retained <c>GCController</c>; 0 for a test source.</param>
/// <param name="Profile">Its retained <c>extendedGamepad</c> profile; 0 for a test source.</param>
/// <param name="Elements">The elements it has (<see cref="MacControllerLayout"/> bits).</param>
internal readonly record struct GameControllerDevice(
    uint Id,
    nint Controller,
    nint Profile,
    string Name,
    string Guid,
    string Path,
    HostGamepadType Type,
    ulong Elements);

/// <summary>
/// Where the macOS readers get controllers from: GameController.framework in the app (<see cref="GameControllerSource"/>),
/// a scripted source in tests, so the selection and mapping logic runs without a device.
/// </summary>
internal interface IGameControllerSource
{
    /// <summary>Fills <paramref name="destination"/> with the connected controllers in GameController's order.</summary>
    void Snapshot(List<GameControllerDevice> destination);

    /// <summary>Reads the controller's raw elements into the fixed layout. False when it has disconnected.</summary>
    bool TryRead(in GameControllerDevice device, RawControllerInputs inputs);

    /// <summary>GameController's localized name of an element (<see cref="MacControllerLayout.ElementSelector"/>);
    /// null when the controller does not name it.</summary>
    string? ElementName(in GameControllerDevice device, string selector);
}

/// <summary>
/// The GameController.framework source. Main thread only, as GameController requires (the launcher's dispatcher
/// thread, the native window loop). Each controller in <c>+[GCController controllers]</c> is retained with its profile
/// while it stays in that array, so its id and handles stay valid between snapshots even if it disconnects mid-read
/// (a disconnected GCController reads its last values; the next snapshot drops it).
/// </summary>
[SupportedOSPlatform("macos")]
internal sealed class GameControllerSource : IGameControllerSource, IDisposable
{
    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");
    private static long _unusableControllers;

    private readonly object _gate = new();
    private readonly List<Tracked> _tracked = new();
    private readonly List<Tracked> _order = new();
    private readonly HashSet<nint> _reportedUnusable = new();
    private uint _nextId = 1;
    private bool _disposed;

    public GameControllerSource()
    {
        // Loading the framework is what makes +[GCController controllers] and the GC* classes resolvable.
        NativeLibrary.TryLoad(MacObjC.GameControllerFramework, out _);
    }

    /// <summary>Controllers seen without an extended gamepad profile (a Siri remote, a micro gamepad): not listed, not read.</summary>
    public static long UnusableControllers => Interlocked.Read(ref _unusableControllers);

    public void Snapshot(List<GameControllerDevice> destination)
    {
        destination.Clear();
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            var pool = MacObjC.objc_autoreleasePoolPush();
            try
            {
                Reconcile();
                foreach (var tracked in _tracked)
                {
                    destination.Add(tracked.Device);
                }
            }
            finally
            {
                MacObjC.objc_autoreleasePoolPop(pool);
            }
        }
    }

    public bool TryRead(in GameControllerDevice device, RawControllerInputs inputs)
    {
        lock (_gate)
        {
            if (_disposed || device.Profile == 0 || !IsTracked(device.Id))
            {
                return false;
            }

            var pool = MacObjC.objc_autoreleasePoolPush();
            try
            {
                Read(device.Profile, inputs);
                return true;
            }
            finally
            {
                MacObjC.objc_autoreleasePoolPop(pool);
            }
        }
    }

    public string? ElementName(in GameControllerDevice device, string selector)
    {
        lock (_gate)
        {
            if (_disposed || device.Profile == 0 || !IsTracked(device.Id))
            {
                return null;
            }

            var pool = MacObjC.objc_autoreleasePoolPush();
            try
            {
                var element = Resolve(device.Profile, selector);
                return element != 0 && MacObjC.Responds(element, "localizedName")
                    ? MacObjC.ReadNsString(MacObjC.Send(element, MacObjC.Selector("localizedName")))
                    : null;
            }
            finally
            {
                MacObjC.objc_autoreleasePoolPop(pool);
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            foreach (var tracked in _tracked)
            {
                Release(tracked);
            }

            _tracked.Clear();
        }
    }

    private bool IsTracked(uint id)
    {
        foreach (var tracked in _tracked)
        {
            if (tracked.Device.Id == id)
            {
                return true;
            }
        }

        return false;
    }

    private void Reconcile()
    {
        var controllerClass = MacObjC.Class("GCController");
        var controllers = controllerClass == 0 ? 0 : MacObjC.Send(controllerClass, MacObjC.Selector("controllers"));
        var count = MacObjC.ArrayCount(controllers);

        // Drop the ones no longer connected; membership in +controllers is the connection state.
        for (var index = _tracked.Count - 1; index >= 0; index--)
        {
            if (controllers == 0 || !MacObjC.SendBool(controllers, MacObjC.Selector("containsObject:"), _tracked[index].Device.Controller))
            {
                Log.Info($"GameController controller disconnected: {_tracked[index].Device.Name}");
                Release(_tracked[index]);
                _tracked.RemoveAt(index);
            }
        }

        var order = _order;
        order.Clear();
        for (nuint index = 0; index < count; index++)
        {
            var controller = MacObjC.ArrayObjectAt(controllers, index);
            var existing = _tracked.Find(tracked => tracked.Device.Controller == controller);
            if (existing is not null)
            {
                order.Add(existing);
                continue;
            }

            var profile = MacObjC.Send(controller, MacObjC.Selector("extendedGamepad"));
            if (profile == 0)
            {
                if (_reportedUnusable.Add(controller))
                {
                    Interlocked.Increment(ref _unusableControllers);
                    Log.Warn("A GameController controller without an extended gamepad profile is connected; it cannot drive the PS5 pad and is not listed.");
                }

                continue;
            }

            var device = Describe(controller, profile, _nextId++);
            var added = new Tracked(device with
            {
                Controller = MacObjC.Send(controller, MacObjC.Selector("retain")),
                Profile = MacObjC.Send(profile, MacObjC.Selector("retain")),
            });
            Log.Info($"GameController controller connected: {device.Name} type={device.Type} elements=0x{device.Elements:X}");
            order.Add(added);
        }

        // Identical controllers are told apart by their order among their twins (the device path).
        _tracked.Clear();
        var twins = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var tracked in order)
        {
            var twin = twins.TryGetValue(tracked.Device.Guid, out var seen) ? seen : 0;
            twins[tracked.Device.Guid] = twin + 1;
            tracked.Device = tracked.Device with { Path = MacControllerLayout.Path(twin) };
            _tracked.Add(tracked);
        }

        order.Clear();
    }

    private static GameControllerDevice Describe(nint controller, nint profile, uint id)
    {
        var elements = 0UL;
        for (var index = 0; index < MacControllerLayout.Buttons.Count; index++)
        {
            if (Resolve(profile, MacControllerLayout.Buttons[index].Selector) != 0)
            {
                elements |= MacControllerLayout.ButtonBit(index);
            }
        }

        for (var index = 0; index < MacControllerLayout.Axes.Count; index++)
        {
            if (Resolve(profile, MacControllerLayout.Axes[index].Selector) != 0)
            {
                elements |= MacControllerLayout.AxisBit(index);
            }
        }

        if (Resolve(profile, "dpad") != 0)
        {
            elements |= MacControllerLayout.DpadBit;
        }

        var profileClass =
            MacObjC.IsKindOf(profile, "GCDualSenseGamepad") ? "GCDualSenseGamepad"
            : MacObjC.IsKindOf(profile, "GCDualShockGamepad") ? "GCDualShockGamepad"
            : MacObjC.IsKindOf(profile, "GCXboxGamepad") ? "GCXboxGamepad"
            : "GCExtendedGamepad";
        var category = MacObjC.ReadNsString(MacObjC.Send(controller, MacObjC.Selector("productCategory")));
        var name = MacObjC.ReadNsString(MacObjC.Send(controller, MacObjC.Selector("vendorName")));
        return new GameControllerDevice(
            id,
            controller,
            profile,
            string.IsNullOrWhiteSpace(name) ? category ?? "GameController gamepad" : name,
            MacControllerLayout.Guid(category, profileClass, elements),
            MacControllerLayout.Path(0),
            MacControllerLayout.TypeOf(profileClass, category),
            elements);
    }

    // Reads the layout from the profile. Optional elements answer nil (or the selector is missing on a profile class
    // that lacks them) and read as released.
    private static void Read(nint profile, RawControllerInputs inputs)
    {
        inputs.Resize(MacControllerLayout.Buttons.Count, MacControllerLayout.Axes.Count, MacControllerLayout.HatCount);
        for (var index = 0; index < MacControllerLayout.Buttons.Count; index++)
        {
            inputs.Buttons[index] = IsPressed(Resolve(profile, MacControllerLayout.Buttons[index].Selector));
        }

        for (var index = 0; index < MacControllerLayout.Axes.Count; index++)
        {
            var element = Resolve(profile, MacControllerLayout.Axes[index].Selector);
            var value = element == 0 ? 0f : MacObjC.SendFloat(element, MacObjC.Selector("value"));
            inputs.Axes[index] = index >= MacControllerLayout.TriggerAxisStart
                ? MacControllerLayout.TriggerAxis(value)
                : MacControllerLayout.StickAxis(value, flip: index % 2 == 1);
        }

        var dpad = Resolve(profile, "dpad");
        inputs.Hats[0] = dpad == 0
            ? (byte)0
            : MacControllerLayout.Hat(
                IsPressed(Resolve(dpad, "up")),
                IsPressed(Resolve(dpad, "right")),
                IsPressed(Resolve(dpad, "down")),
                IsPressed(Resolve(dpad, "left")));
    }

    private static bool IsPressed(nint button) =>
        button != 0 && MacObjC.SendBool(button, MacObjC.Selector("isPressed"));

    private static readonly Dictionary<string, nint[]> SelectorPaths = new(StringComparer.Ordinal);
    private static readonly nint RespondsToSelector = MacObjC.Selector("respondsToSelector:");

    // Follows a dotted selector path ("leftThumbstick.xAxis"), checking each hop answers it. Selectors are registered
    // once per path: this runs for every element on every poll.
    private static nint Resolve(nint owner, string path)
    {
        nint[] selectors;
        lock (SelectorPaths)
        {
            if (!SelectorPaths.TryGetValue(path, out selectors!))
            {
                selectors = Array.ConvertAll(path.Split('.'), MacObjC.Selector);
                SelectorPaths[path] = selectors;
            }
        }

        var current = owner;
        foreach (var selector in selectors)
        {
            if (current == 0 || !MacObjC.SendBool(current, RespondsToSelector, selector))
            {
                return 0;
            }

            current = MacObjC.Send(current, selector);
        }

        return current;
    }

    private static void Release(Tracked tracked)
    {
        MacObjC.Release(tracked.Device.Profile);
        MacObjC.Release(tracked.Device.Controller);
    }

    private sealed class Tracked(GameControllerDevice device)
    {
        public GameControllerDevice Device { get; set; } = device;
    }
}
