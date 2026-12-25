// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Libs.Tests.Diagnostics;

/// <summary>The start value of a live switch that is a limit in whole numbers.</summary>
public sealed class LiveSwitchBarTests
{
    [Theory]
    [InlineData(null, 64)]
    [InlineData("8", 8)]
    [InlineData(" 1 ", 1)]
    [InlineData("0", 64)]
    [InlineData("-3", 64)]
    [InlineData("many", 64)]
    [InlineData("100001", 64)]
    public void ABarKeepsItsDefaultUnlessGivenAWholeNumberInRange(string? value, int expected) =>
        Assert.Equal(expected, LiveSwitches.ParseBarEnvironment(value, 64));
}
