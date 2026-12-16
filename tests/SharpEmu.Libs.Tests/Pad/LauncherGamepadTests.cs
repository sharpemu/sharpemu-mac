// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;
using Xunit;

namespace SharpEmu.Libs.Tests.Pad;

// The launcher's controller-mapping page is offered only when the composed input backend can serve it; otherwise the
// page says mapping is unavailable instead of showing an empty controller list.
public sealed class LauncherGamepadTests : IDisposable
{
    public void Dispose() => LauncherGamepad.ResetForTests();

    [Fact]
    public void WithoutAProviderControllerMappingIsUnsupported()
    {
        LauncherGamepad.ResetForTests();

        Assert.False(LauncherGamepad.SupportsControllerMapping);
        Assert.Null(LauncherGamepad.ControllerMapper);
    }

    [Fact]
    public void ANavigationOnlyProviderDoesNotSupportControllerMapping()
    {
        LauncherGamepad.RegisterProvider(new NavigationOnlyProvider());

        Assert.False(LauncherGamepad.SupportsControllerMapping);
        Assert.Null(LauncherGamepad.ControllerMapper);
    }

    [Fact]
    public void AProviderWithAMapperSupportsControllerMapping()
    {
        var provider = new MappingProvider();
        LauncherGamepad.RegisterProvider(provider);

        Assert.True(LauncherGamepad.SupportsControllerMapping);
        Assert.Same(provider, LauncherGamepad.ControllerMapper);
    }

    private class NavigationOnlyProvider : ILauncherGamepadProvider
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
    }

    private sealed class MappingProvider : NavigationOnlyProvider, ILauncherControllerMapper
    {
        public bool ListControllers(List<ConnectedController> destination) => true;

        public bool TryReadController(uint controllerId, RawControllerInputs inputs, GamepadProfile? profile,
            out HostGamepadState state)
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
    }
}
