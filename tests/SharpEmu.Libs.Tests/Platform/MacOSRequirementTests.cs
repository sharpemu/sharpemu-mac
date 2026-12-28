// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.CLI;
using Xunit;

namespace SharpEmu.Libs.Tests.Platform;

public sealed class MacOSRequirementTests
{
    [Theory]
    [InlineData("15.7.2", "15.7")]
    [InlineData("26.4.1", "26.4")]
    [InlineData("16.4", "26.4")]
    public void AnOlderSystemIsRefusedByItsRealName(string system, string named) =>
        Assert.Equal($"SharpEmu needs macOS 26.5 or later; this Mac has macOS {named}.",
            MacOSRequirement.Refusal(new Version(system)));

    // 16.x is what macOS 26 calls itself to a program linked with an older SDK.
    [Theory]
    [InlineData("26.5")]
    [InlineData("16.5")]
    [InlineData("27.0")]
    [InlineData("27.2.1")]
    public void ThisSystemAndNewerOnesRun(string system) => Assert.Null(MacOSRequirement.Refusal(new Version(system)));
}
