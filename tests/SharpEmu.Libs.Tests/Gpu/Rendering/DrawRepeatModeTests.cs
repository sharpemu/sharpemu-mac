// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// SHARPEMU_DRAW_REPEAT is off unless asked for: unset and 0 take the full path for every draw, 1 turns the fast path
// on, verify and census keep their meaning, and anything else is refused loudly.
public sealed class DrawRepeatModeTests
{
    [Theory]
    [InlineData(null, DrawRepeat.RepeatMode.Off)]
    [InlineData("", DrawRepeat.RepeatMode.Off)]
    [InlineData("0", DrawRepeat.RepeatMode.Off)]
    [InlineData("off", DrawRepeat.RepeatMode.Off)]
    [InlineData("1", DrawRepeat.RepeatMode.On)]
    [InlineData(" On ", DrawRepeat.RepeatMode.On)]
    [InlineData("verify", DrawRepeat.RepeatMode.Verify)]
    [InlineData("census", DrawRepeat.RepeatMode.Census)]
    public void ParsesTheSwitch(string? value, DrawRepeat.RepeatMode expected) =>
        Assert.Equal(expected, DrawRepeat.Parse(value));

    [Fact]
    public void RefusesAnUnknownValue() =>
        Assert.Throws<InvalidOperationException>(() => DrawRepeat.Parse("2"));
}
