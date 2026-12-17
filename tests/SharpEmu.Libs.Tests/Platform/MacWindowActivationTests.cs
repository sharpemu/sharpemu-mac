// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut;
using SharpEmu.Platform.MacOS.Windowing;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

/// <summary>
/// <c>SHARPEMU_WINDOW_BACKGROUND</c>: automated runs open the game window without taking the frontmost app, the key
/// window or the screen; every other value keeps the default (activate, key and front, configured mode).
/// </summary>
public sealed class MacWindowActivationTests
{
    [Theory]
    [InlineData("1")]
    [InlineData("true")]
    [InlineData("TRUE")]
    [InlineData(" 1 ")]
    public void OnValuesOpenTheWindowInTheBackground(string value)
    {
        var activation = MacWindowActivation.Parse(value);

        Assert.True(activation.Background);
        Assert.False(activation.ActivatesApplication);
        Assert.False(activation.OrdersFrontAsKey);
        Assert.False(activation.StartsFocused);
        Assert.Equal(HostWindowMode.Windowed, activation.OpeningMode(HostWindowMode.ExclusiveFullscreen));
        Assert.Equal(HostWindowMode.Windowed, activation.OpeningMode(HostWindowMode.Borderless));
        Assert.Equal(HostWindowMode.Windowed, activation.OpeningMode(HostWindowMode.Windowed));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("0")]
    [InlineData("false")]
    [InlineData("yes")]
    [InlineData("2")]
    public void EveryOtherValueKeepsTheDefault(string? value)
    {
        var activation = MacWindowActivation.Parse(value);

        Assert.False(activation.Background);
        Assert.True(activation.ActivatesApplication);
        Assert.True(activation.OrdersFrontAsKey);
        Assert.True(activation.StartsFocused);
        Assert.Equal(HostWindowMode.ExclusiveFullscreen, activation.OpeningMode(HostWindowMode.ExclusiveFullscreen));
        Assert.Equal(HostWindowMode.Borderless, activation.OpeningMode(HostWindowMode.Borderless));
        Assert.Equal(HostWindowMode.Windowed, activation.OpeningMode(HostWindowMode.Windowed));
    }
}
