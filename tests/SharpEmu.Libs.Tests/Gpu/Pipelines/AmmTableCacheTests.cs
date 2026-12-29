// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Gpu.Pipelines;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

/// <summary>
/// The resource cache is left out for tables in the AMM area (ShaderProgramCache.PointsIntoAmmArea) only in a title that
/// uses AMM: on macOS the arenas of other titles are moved to the same addresses (GuestVaHole).
/// </summary>
public sealed class AmmTableCacheTests
{
    private static readonly uint[] InTheArea = [0x4000_0000, 0x90, 7];
    private static readonly uint[] Outside = [0x4000_0000, 0x7, 0xC8];

    [Fact]
    public void TheAddressesCountOnlyOnceTheTitleUsesAmm()
    {
        // As a title that maps the area leaves it. Restored: another test of this process may have reserved it already.
        var reserved = typeof(AmprExports).GetField("_ammAreaReserved", BindingFlags.NonPublic | BindingFlags.Static)!;
        var before = reserved.GetValue(null);
        try
        {
            reserved.SetValue(null, false);
            Assert.False(ShaderProgramCache.PointsIntoAmmArea(InTheArea));
            reserved.SetValue(null, true);
            Assert.True(ShaderProgramCache.PointsIntoAmmArea(InTheArea));
            Assert.False(ShaderProgramCache.PointsIntoAmmArea(Outside));
        }
        finally
        {
            reserved.SetValue(null, before);
        }
    }
}
