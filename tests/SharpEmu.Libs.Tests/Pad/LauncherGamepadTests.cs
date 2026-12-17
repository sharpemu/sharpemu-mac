// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Adapters.Sdl.Input;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;
using SharpEmu.Platform.MacOS.Input;
using Xunit;

namespace SharpEmu.Libs.Tests.Pad;

// Every launcher input backend serves the controller-mapping page (ILauncherGamepadProvider extends
// ILauncherControllerMapper), so the page has one code path on every platform and never an "unavailable" state.
public sealed class LauncherGamepadTests : IDisposable
{
    public void Dispose() => LauncherGamepad.ResetForTests();

    [Fact]
    public void WithoutAProviderThereIsNoMapper()
    {
        LauncherGamepad.ResetForTests();

        Assert.Null(LauncherGamepad.ControllerMapper);
    }

    [Fact]
    public void TheRegisteredProviderIsTheMapper()
    {
        var provider = new MappingProvider();
        LauncherGamepad.RegisterProvider(provider);

        Assert.Same(provider, LauncherGamepad.ControllerMapper);
    }

    [Theory]
    [InlineData(typeof(SdlLauncherGamepadProvider))]
    [InlineData(typeof(MacLauncherGamepadProvider))]
    public void EveryPlatformProviderMapsControllers(Type provider) =>
        Assert.True(typeof(ILauncherControllerMapper).IsAssignableFrom(provider));

    [Fact]
    public void OneControllerRecordAndOneRawInputTypeServeEveryBackend()
    {
        // The compile-fix phase left SDL-adapter copies of these; the GUI must see one type per concept.
        var types = new[] { typeof(SdlLauncherGamepadProvider).Assembly, typeof(MacLauncherGamepadProvider).Assembly, typeof(LauncherGamepad).Assembly }
            .SelectMany(assembly => assembly.GetTypes())
            .Where(type => type.Name is nameof(ConnectedController) or nameof(RawControllerInputs))
            .ToArray();
        Assert.Equal([typeof(ConnectedController), typeof(RawControllerInputs)], types.OrderBy(type => type.Name).ToArray());
    }

    private sealed class MappingProvider : ILauncherGamepadProvider
    {
        public void EnsureStarted()
        {
        }

        public bool TryGetState(out HostGamepadState state)
        {
            state = default;
            return false;
        }

        public void Shutdown()
        {
        }

        public bool ListControllers(List<ConnectedController> destination) => true;

        public bool TryReadController(uint controllerId, RawControllerInputs inputs, GamepadProfile? profile, out HostGamepadState state)
        {
            state = default;
            return false;
        }

        public void ReleaseController()
        {
        }

        public string? GetMapping(uint controllerId) => null;

        public bool IsNavigating(uint controllerId) => false;

        public void SetMappings(InputSettings mappings)
        {
        }

        public string? NameSource(uint controllerId, string source) => null;
    }
}
