// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Platform.MacOS.Display;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

/// <summary>
/// CGDisplayMode geometry conversion. No CoreGraphics call is involved, so this
/// runs on any host.
/// </summary>
public sealed class MacDisplayCatalogTests
{
    [Fact]
    public void ModeGeometryIsCarriedThrough()
    {
        Assert.Equal(new HostDisplayMode(3840, 2160, 60), MacDisplayCatalog.Convert(3840, 2160, 60.0));
    }

    [Theory]
    [InlineData(59.94, 60)]
    [InlineData(119.88, 120)]
    [InlineData(23.976, 24)]
    [InlineData(0.4, 1)]
    public void FractionalRefreshRatesRoundAwayFromZero(double refreshRate, int expected)
    {
        Assert.Equal(expected, MacDisplayCatalog.Convert(1920, 1080, refreshRate)!.RefreshRate);
    }

    /// <summary>
    /// Built-in Apple panels report refresh rate 0 from CGDisplayModeGetRefreshRate.
    /// The catalog's consumers read 0 as "use the display default", so it must be
    /// preserved rather than invented as 60.
    /// </summary>
    [Fact]
    public void AZeroRefreshRateIsPreserved()
    {
        Assert.Equal(0, MacDisplayCatalog.Convert(3024, 1964, 0.0)!.RefreshRate);
    }

    [Theory]
    [InlineData(0, 1080)]
    [InlineData(1920, 0)]
    [InlineData(-1, 1080)]
    public void DegenerateModesAreDropped(int width, int height)
    {
        Assert.Null(MacDisplayCatalog.Convert(width, height, 60.0));
    }

    /// <summary>The desktop mode is the backing size: never smaller than the same mode's size in points.</summary>
    [Fact]
    public void TheDesktopModeIsInPixels()
    {
        if (!OperatingSystem.IsMacOS() || MacDisplayCatalog.TryQuery() is not { } displays)
        {
            return;
        }

        foreach (var display in displays)
        {
            var desktop = Assert.IsType<HostDisplayMode>(display.DesktopMode);
            Assert.Contains(display.Modes, mode => desktop.Width % mode.Width == 0 && desktop.Height % mode.Height == 0 &&
                desktop.Width / mode.Width == desktop.Height / mode.Height);
        }
    }

    [Theory]
    [InlineData(HostWindowMode.Windowed, 0, true, 3024, 1964)]
    [InlineData(HostWindowMode.Borderless, 1, true, 3840, 2160)]
    [InlineData(HostWindowMode.Borderless, 9, true, 3840, 2160)]
    [InlineData(HostWindowMode.ExclusiveFullscreen, 0, true, 1280, 720)]
    [InlineData(HostWindowMode.ExclusiveFullscreen, 0, false, 3024, 1964)]
    public void TheDisplaySizeIsTheModeTheGameIsShownIn(
        HostWindowMode windowMode, int displayIndex, bool exclusiveFullscreenSetsMode, int width, int height)
    {
        HostDisplayInfo[] displays =
        [
            new(0, "Built-in", [new(1512, 982, 120)]) { DesktopMode = new(3024, 1964, 120) },
            new(1, "TV", [new(1920, 1080, 60)]) { DesktopMode = new(3840, 2160, 60) },
        ];
        var options = new HostVideoOptions { Width = 1280, Height = 720, WindowMode = windowMode, DisplayIndex = displayIndex };

        Assert.Equal((width, height), HostVideoHost.DisplaySize(options, displays, exclusiveFullscreenSetsMode));
        Assert.Null(HostVideoHost.DisplaySize(options with { WindowMode = HostWindowMode.Windowed },
            [new HostDisplayInfo(0, "Unknown", [])], exclusiveFullscreenSetsMode));
    }
}
