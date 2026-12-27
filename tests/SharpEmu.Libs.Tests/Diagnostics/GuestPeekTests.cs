// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Diagnostics;

public sealed class GuestPeekTests
{
    [Theory]
    [InlineData(null, GuestPeek.DefaultIntervalMs)]
    [InlineData("", GuestPeek.DefaultIntervalMs)]
    [InlineData("1", 1)]
    [InlineData("1000", 1000)]
    [InlineData("0", GuestPeek.DefaultIntervalMs)]
    [InlineData("1001", GuestPeek.DefaultIntervalMs)]
    [InlineData("-5", GuestPeek.DefaultIntervalMs)]
    [InlineData("fast", GuestPeek.DefaultIntervalMs)]
    public void ParseInterval_TakesOneToAThousandMilliseconds(string? text, int expected) =>
        Assert.Equal(expected, GuestPeek.ParseInterval(text));
}
