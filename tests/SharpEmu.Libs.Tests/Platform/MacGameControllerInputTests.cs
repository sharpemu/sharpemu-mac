// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.GUI;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.Tests.Pad;
using SharpEmu.Platform.MacOS.Input;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

/// <summary>A scripted GameController: controllers in the fixed macOS raw layout, no device, no Objective-C.</summary>
internal sealed class FakeGameControllerSource : IGameControllerSource
{
    private readonly List<(GameControllerDevice Device, RawControllerInputs Inputs)> _controllers = new();
    private uint _nextId = 1;

    public Dictionary<string, string> ElementNames { get; } = new(StringComparer.Ordinal);

    public GameControllerDevice Connect(string category, HostGamepadType type, ulong elements = AllElements, string name = "Test pad")
    {
        var guid = MacControllerLayout.Guid(category, type.ToString(), elements);
        var twin = _controllers.Count(entry => entry.Device.Guid == guid);
        var device = new GameControllerDevice(_nextId++, 0, 0, name, guid, MacControllerLayout.Path(twin), type, elements);
        var inputs = new RawControllerInputs();
        inputs.Resize(MacControllerLayout.Buttons.Count, MacControllerLayout.Axes.Count, MacControllerLayout.HatCount);
        inputs.Axes[MacControllerLayout.TriggerAxisStart] = short.MinValue;
        inputs.Axes[MacControllerLayout.TriggerAxisStart + 1] = short.MinValue;
        _controllers.Add((device, inputs));
        return device;
    }

    public const ulong AllElements = 0x1_003F_0001_FFFFUL;

    public RawControllerInputs Inputs(in GameControllerDevice device)
    {
        var id = device.Id;
        return _controllers.Single(entry => entry.Device.Id == id).Inputs;
    }

    public void Disconnect(in GameControllerDevice device)
    {
        var id = device.Id;
        _controllers.RemoveAll(entry => entry.Device.Id == id);
    }

    public void Snapshot(List<GameControllerDevice> destination)
    {
        destination.Clear();
        destination.AddRange(_controllers.Select(entry => entry.Device));
    }

    public bool TryRead(in GameControllerDevice device, RawControllerInputs inputs)
    {
        var id = device.Id;
        var index = _controllers.FindIndex(entry => entry.Device.Id == id);
        if (index < 0)
        {
            return false;
        }

        _controllers[index].Inputs.CopyTo(inputs);
        return true;
    }

    public string? ElementName(in GameControllerDevice device, string selector) => ElementNames.GetValueOrDefault(selector);
}

/// <summary>
/// The macOS twins of <c>SdlGamepadInputTests</c>: the same profiles, read through the GameController reader with a
/// scripted controller source, must give the same PS5 pad state the SDL reader gives.
/// </summary>
[Collection(HostWindowInputCollection.Name)]
public sealed class MacGameControllerInputTests
{
    private readonly FakeGameControllerSource _source = new();

    private HostGamepadState Read(InputSettings settings)
    {
        using var gamepad = new MacGameControllerGamepad(_source, outputEnabled: false, () => settings);
        Assert.True(gamepad.TryReadState(out var state));
        return state;
    }

    [Fact]
    public void MappingTurnsAControllerIntoThePs5InputsItBinds()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic);
        var inputs = _source.Inputs(pad);
        inputs.Buttons[3] = true;
        inputs.Axes[2] = short.MaxValue;
        inputs.Axes[0] = short.MinValue;
        inputs.Hats[0] = MacControllerLayout.HatUp;

        var state = Read(new InputSettings
        {
            Gamepads = [new GamepadProfile { Guid = pad.Guid, Name = "Mapping test pad", Bindings = "a:b3,lefttrigger:+a2,leftx:a0~,dpup:h0.1" }],
        });

        Assert.Equal(HostGamepadButtons.Cross | HostGamepadButtons.Up | HostGamepadButtons.L2, state.Buttons);
        Assert.Equal((byte)255, state.LeftTrigger);
        Assert.Equal((byte)255, state.LeftX);
        Assert.Equal((byte)128, state.LeftY);
    }

    [Fact]
    public void TheChosenControllerIsReadWhenAPs5PadIsAlsoConnected()
    {
        var dualSense = _source.Connect("DualSense", HostGamepadType.DualSense);
        var chosen = _source.Connect("Gamepad", HostGamepadType.Generic);
        using var gamepad = new MacGameControllerGamepad(_source, outputEnabled: false, () => new InputSettings { Device = chosen.Guid });
        Assert.True(gamepad.TryReadState(out _));
        Assert.Equal(chosen.Id, gamepad.Device!.Value.Id);

        // Without a choice the PS5 pad wins, as on SDL.
        using var automatic = new MacGameControllerGamepad(_source, outputEnabled: false, () => new InputSettings());
        Assert.True(automatic.TryReadState(out var state));
        Assert.Equal(dualSense.Id, automatic.Device!.Value.Id);
        Assert.Equal(HostGamepadType.DualSense, state.Type);
    }

    // Reads through HostPlatform.Current, which the macOS host creates only in an x64 process (MacOSHost.Create).
    [NativeX64Fact]
    public void ATouchPadHalfBindingPressesTheTouchPadOnThatHalf()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic);
        _source.Inputs(pad).Buttons[5] = true;
        HostWindowInput.Connect();
        try
        {
            var state = Read(new InputSettings { Gamepads = [new GamepadProfile { Guid = pad.Guid, TouchPadRight = "b5" }] });
            HostWindowInput.SetGamepad("Touch test pad", state);
            var dialog = PadExports.ReadHostDialogState();
            Assert.Equal(
                HostGamepadButtons.TouchPadRight,
                state.Buttons & (HostGamepadButtons.TouchPadLeft | HostGamepadButtons.TouchPadRight));
            Assert.Equal(OrbisPadButton.TouchPad, dialog.Buttons & OrbisPadButton.TouchPad);
            Assert.Equal(new HostTouchPoint(true, 0, 0.75f, 0.5f), dialog.Touch.First);
            Assert.False(dialog.Touch.Second.Active);
        }
        finally
        {
            HostWindowInput.Disconnect();
        }
    }

    [Fact]
    public void WithoutAProfileEveryElementReadsAsTheInputOfTheSameMeaning()
    {
        var pad = _source.Connect("DualSense", HostGamepadType.DualSense);
        var inputs = _source.Inputs(pad);
        inputs.Buttons[0] = true;  // button A: cross
        inputs.Buttons[8] = true;  // buttonOptions: create
        inputs.Buttons[11] = true; // touchpad button
        inputs.Hats[0] = MacControllerLayout.Hat(up: false, right: true, down: true, left: false);
        inputs.Axes[1] = short.MaxValue; // left stick pushed down (raw Y grows downward)
        inputs.Axes[MacControllerLayout.TriggerAxisStart + 1] = MacControllerLayout.TriggerAxis(1f);

        var state = Read(new InputSettings());

        Assert.Equal(
            HostGamepadButtons.Cross | HostGamepadButtons.Create | HostGamepadButtons.TouchPad |
            HostGamepadButtons.Right | HostGamepadButtons.Down | HostGamepadButtons.R2,
            state.Buttons);
        Assert.Equal((byte)255, state.LeftY);
        Assert.Equal((byte)128, state.LeftX);
        Assert.Equal((byte)0, state.LeftTrigger);
        Assert.Equal((byte)255, state.RightTrigger);
        Assert.Equal((byte)0, state.InputProfile);
    }

    [Fact]
    public void DeadZonesAndTheProfileSlotFollowTheControllersProfile()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic);
        _source.Inputs(pad).Axes[0] = MacControllerLayout.StickAxis(0.3f, flip: false);
        var other = new GamepadProfile { Guid = MacControllerLayout.Guid("Other", "x", 1), LeftDeadZone = 0 };
        var settings = new InputSettings { Gamepads = [other, new GamepadProfile { Guid = pad.Guid, LeftDeadZone = 40 }] }.Normalize();

        var state = Read(settings);

        Assert.Equal((byte)128, state.LeftX);
        Assert.Equal((byte)2, state.InputProfile);
        Assert.Equal(settings.ProfileSlot(pad.Guid), state.InputProfile);
    }

    [Fact]
    public void KeyboardOnlyReadsNoController()
    {
        _source.Connect("Gamepad", HostGamepadType.Generic);
        using var gamepad = new MacGameControllerGamepad(_source, outputEnabled: false, () => new InputSettings { Device = InputSettings.KeyboardDevice });
        Assert.False(gamepad.TryReadState(out _));
        Assert.Null(gamepad.Device);
    }

    [Fact]
    public void AnUnpluggedControllerIsReleasedAndTheNextOneTakesOver()
    {
        var first = _source.Connect("Gamepad", HostGamepadType.Generic);
        var second = _source.Connect("Gamepad", HostGamepadType.Generic);
        using var gamepad = new MacGameControllerGamepad(_source, outputEnabled: false, () => new InputSettings());
        Assert.True(gamepad.TryReadState(out _));
        Assert.Equal(first.Id, gamepad.Device!.Value.Id);
        Assert.Equal("gc:1", second.Path);

        _source.Disconnect(first);
        Assert.True(gamepad.TryReadState(out _));
        Assert.Equal(second.Id, gamepad.Device!.Value.Id);

        _source.Disconnect(second);
        Assert.False(gamepad.TryReadState(out _));
        Assert.Null(gamepad.Device);
    }

    [Fact]
    public void AnElementTheControllerLacksIsCountedAndReadsReleased()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic);
        var before = RawControllerMapping.MissingSourceReads;

        var state = Read(new InputSettings { Gamepads = [new GamepadProfile { Guid = pad.Guid, Bindings = "a:b40,b:h3.1,leftx:a9" }] });

        Assert.Equal(HostGamepadButtons.None, state.Buttons);
        Assert.Equal((byte)128, state.LeftX);
        Assert.True(RawControllerMapping.MissingSourceReads > before);
    }

    [Fact]
    public void ASettingsFileFromWindowsKeepsItsProfilesAndAppliesNoneOfThemHere()
    {
        // An SDL GUID (USB DualSense) with SDL joystick indices, as Windows writes it.
        const string sdlGuid = "030000004c050000e60c000000016800";
        var pad = _source.Connect("DualSense", HostGamepadType.DualSense);
        _source.Inputs(pad).Buttons[1] = true; // button B: circle by default; SDL's "a:b1" must not apply
        var json = $$$"""
            {"Device":"{{{sdlGuid}}}","DevicePath":"\\\\?\\HID#VID_054C","Gamepads":[
              {"Guid":"{{{sdlGuid}}}","Name":"DualSense","Bindings":"a:b1,b:b2,platform:Windows","LeftDeadZone":20,"TouchPadLeft":"b13","Keys":{"a":[32]}},
              {"Guid":"{{{pad.Guid}}}","Name":"DualSense","RightDeadZone":5}]}
            """;

        var settings = InputSettings.Parse(json);
        Assert.False(MacControllerLayout.IsMacIdentity(sdlGuid));
        Assert.Equal(2, settings.Gamepads.Count);

        // The chosen Windows controller is absent here: the Mac pad is read with its own (mac) profile.
        var state = Read(settings);
        Assert.Equal(HostGamepadButtons.Circle, state.Buttons);
        Assert.Equal((byte)2, state.InputProfile);

        // Saving on the Mac writes the Windows profile back field for field.
        var saved = InputSettings.Parse(settings.Serialize());
        var windows = saved.Find(sdlGuid)!;
        Assert.Equal("a:b1,b:b2,platform:Windows", windows.Bindings);
        Assert.Equal(20, windows.LeftDeadZone);
        Assert.Equal("b13", windows.TouchPadLeft);
        Assert.Equal([32], windows.Keys!["a"]);
        Assert.Equal(sdlGuid, saved.Device);
    }

    [Fact]
    public void AMacProfileIsAValidControllerIdentityOnEveryPlatform()
    {
        var guid = MacControllerLayout.Guid("DualSense", "GCDualSenseGamepad", FakeGameControllerSource.AllElements);
        Assert.True(GamepadProfile.IsValidGuid(guid));
        Assert.True(MacControllerLayout.IsMacIdentity(guid));
        Assert.Equal(guid, MacControllerLayout.Guid("DualSense", "GCDualSenseGamepad", FakeGameControllerSource.AllElements));
        Assert.NotEqual(guid, MacControllerLayout.Guid("DualSense", "GCDualSenseGamepad", FakeGameControllerSource.AllElements & ~1UL));
        Assert.NotEqual(guid, MacControllerLayout.Guid("Xbox One", "GCXboxGamepad", FakeGameControllerSource.AllElements));

        // A Windows or Linux launcher parses and keeps it (InputSettings.Normalize drops only invalid identities).
        var settings = InputSettings.Parse("{\"Gamepads\":[{\"Guid\":\"" + guid + "\",\"Bindings\":\"a:b1\",\"LeftDeadZone\":10}]}");
        Assert.Equal("a:b1", Assert.Single(settings.Gamepads).Bindings);
    }

    [Fact]
    public void TheLayoutNeverReordersItsElements()
    {
        // Saved profiles index this table: an element may be appended, never moved.
        Assert.Equal(
            ["buttonA", "buttonB", "buttonX", "buttonY", "leftShoulder", "rightShoulder", "leftThumbstickButton",
             "rightThumbstickButton", "buttonOptions", "buttonMenu", "buttonHome", "touchpadButton", "paddleButton1",
             "paddleButton2", "paddleButton3", "paddleButton4", "buttonShare"],
            MacControllerLayout.Buttons.Select(element => element.Selector));
        Assert.Equal(
            ["leftThumbstick.xAxis", "leftThumbstick.yAxis", "rightThumbstick.xAxis", "rightThumbstick.yAxis", "leftTrigger", "rightTrigger"],
            MacControllerLayout.Axes.Select(element => element.Selector));
        Assert.Equal(short.MinValue, MacControllerLayout.TriggerAxis(0f));
        Assert.Equal(short.MaxValue, MacControllerLayout.TriggerAxis(1f));
        Assert.Equal((short)-32767, MacControllerLayout.StickAxis(1f, flip: true));
    }

    // ---- The launcher's mapping page backend ----

    private MacLauncherGamepadProvider StartedProvider()
    {
        var provider = new MacLauncherGamepadProvider(() => _source);
        provider.EnsureStarted();
        return provider;
    }

    [Fact]
    public void TheProviderListsControllersWithTheirIdentityAndTellsTwinsApart()
    {
        var first = _source.Connect("DualSense", HostGamepadType.DualSense, name: "DualSense Wireless Controller");
        var second = _source.Connect("DualSense", HostGamepadType.DualSense, name: "DualSense Wireless Controller");
        var provider = StartedProvider();
        var listed = new List<ConnectedController>();

        Assert.True(provider.ListControllers(listed));

        Assert.Equal(
            [
                new ConnectedController(first.Id, "DualSense Wireless Controller", first.Guid, "gc:0", true),
                new ConnectedController(second.Id, "DualSense Wireless Controller", second.Guid, "gc:1", true),
            ],
            listed);
        Assert.Equal(first.Guid, second.Guid);
    }

    [Fact]
    public void TheBindingFlowCapturesAGameControllerElementAndTheGameReadsIt()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic, name: "Test, pad");
        var provider = StartedProvider();
        var rest = new RawControllerInputs();
        Assert.True(provider.TryReadController(pad.Id, rest, null, out var unmapped));
        Assert.Equal(pad.Id, provider.InspectedId);
        Assert.Equal((byte)0, unmapped.LeftTrigger);

        // The page's default comes from GetMapping, in SDL mapping syntax.
        var profile = ControllerMapping.FromSdl(pad.Guid, pad.Name, provider.GetMapping(pad.Id));
        Assert.Equal(MacControllerLayout.DefaultBindings(pad.Elements) + ",", profile.Bindings);
        Assert.Equal("b0", ControllerMapping.Binding(profile.Bindings, "a"));
        Assert.Equal("a4", ControllerMapping.Binding(profile.Bindings, "lefttrigger"));

        // The user pulls the right trigger while binding Cross: the capture names the raw axis.
        _source.Inputs(pad).Axes[MacControllerLayout.TriggerAxisStart + 1] = short.MaxValue;
        var now = new RawControllerInputs();
        Assert.True(provider.TryReadController(pad.Id, now, null, out _));
        var source = ControllerMapping.DetectSource(rest, now, ControllerInputKind.Button);
        Assert.Equal("a5", source);
        ControllerMapping.SetControllerBinding(profile, null, "a", source);
        var settings = new InputSettings { Gamepads = [profile] };
        provider.SetMappings(settings);

        // The page's test and the game read the binding the same way.
        Assert.True(provider.TryReadController(pad.Id, now, settings.Find(pad.Guid), out var mapped));
        Assert.True((mapped.Buttons & HostGamepadButtons.Cross) != 0);
        var game = Read(settings);
        Assert.True((game.Buttons & HostGamepadButtons.Cross) != 0);
        Assert.Equal(mapped.Buttons, game.Buttons);

        provider.ReleaseController();
        Assert.Null(provider.InspectedId);
    }

    [Fact]
    public void ARemovedControllerReadsAsGoneAtOnce()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic);
        var provider = StartedProvider();
        var inputs = new RawControllerInputs();
        Assert.True(provider.TryReadController(pad.Id, inputs, null, out _));

        _source.Disconnect(pad);

        Assert.False(provider.TryReadController(pad.Id, inputs, null, out _));
        Assert.Null(provider.GetMapping(pad.Id));
        Assert.Null(provider.InspectedId);
    }

    [Fact]
    public void NavigationReadsTheChosenControllerWithItsProfile()
    {
        var first = _source.Connect("Gamepad", HostGamepadType.Generic);
        var chosen = _source.Connect("Xbox One", HostGamepadType.Xbox);
        _source.Inputs(chosen).Buttons[2] = true;
        var provider = StartedProvider();
        provider.SetMappings(new InputSettings
        {
            Device = chosen.Guid,
            Gamepads = [new GamepadProfile { Guid = chosen.Guid, Bindings = "a:b2" }],
        });

        Assert.True(provider.TryGetState(out var state));

        Assert.Equal(HostGamepadButtons.Cross, state.Buttons);
        Assert.True(provider.IsNavigating(chosen.Id));
        Assert.False(provider.IsNavigating(first.Id));
    }

    [Fact]
    public void SourcesAreNamedWithGameControllersElementNames()
    {
        var pad = _source.Connect("DualSense", HostGamepadType.DualSense);
        _source.ElementNames["buttonA"] = "Cross";
        _source.ElementNames["leftThumbstick"] = "Left Stick";
        _source.ElementNames["dpad.up"] = "D-pad Up";
        var provider = StartedProvider();

        Assert.Equal("Cross", provider.NameSource(pad.Id, "b0"));
        Assert.Equal("Left Stick ↕", provider.NameSource(pad.Id, "a1"));
        Assert.Equal("Left Stick ↔ +", provider.NameSource(pad.Id, "+a0"));
        Assert.Equal("D-pad Up", provider.NameSource(pad.Id, "h0.1"));
        Assert.Null(provider.NameSource(pad.Id, "b2"));
        Assert.Null(provider.NameSource(pad.Id, "b99"));
        Assert.Equal("Cross", ControllerMapping.DescribeSource("b0", source => provider.NameSource(pad.Id, source)));
    }

    [Fact]
    public void TheLauncherFacadeServesTheMappingPageThroughTheMacProvider()
    {
        var pad = _source.Connect("Gamepad", HostGamepadType.Generic);
        var provider = StartedProvider();
        LauncherGamepad.RegisterProvider(provider);
        try
        {
            Assert.Same(provider, LauncherGamepad.ControllerMapper);
            var listed = new List<ConnectedController>();
            Assert.True(LauncherGamepad.ControllerMapper!.ListControllers(listed));
            Assert.Equal(pad.Guid, Assert.Single(listed).Guid);
        }
        finally
        {
            LauncherGamepad.ResetForTests();
        }

        Assert.Null(LauncherGamepad.ControllerMapper);
    }

    // The one test that calls GameController.framework itself: it loads, +[GCController controllers] answers and every
    // listed controller reads in the layout. With no controller attached it proves the calls, not a device's values.
    [Fact]
    public void TheRealGameControllerSourceListsAndReadsWhatIsConnected()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var provider = new MacLauncherGamepadProvider(() => new GameControllerSource());
        provider.EnsureStarted();
        try
        {
            var listed = new List<ConnectedController>();
            Assert.True(provider.ListControllers(listed));
            Console.WriteLine($"[PAD-TEST] GameController lists {listed.Count} controller(s).");
            foreach (var controller in listed)
            {
                Assert.True(MacControllerLayout.IsMacIdentity(controller.Guid));
                var inputs = new RawControllerInputs();
                Assert.True(provider.TryReadController(controller.Id, inputs, null, out var state));
                Assert.Equal(MacControllerLayout.Buttons.Count, inputs.Buttons.Length);
                Assert.True(state.Connected);
                Assert.NotNull(provider.GetMapping(controller.Id));
            }

            provider.TryGetState(out _);
        }
        finally
        {
            provider.Shutdown();
        }
    }
}
