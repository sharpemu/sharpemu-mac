// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Gpu.Pipelines;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

/// <summary>
/// The resource cache is left out for tables in the AMM area (ShaderProgramCache.PointsIntoAmmArea) only in a title that
/// uses AMM: on macOS the arenas of other titles are moved to the same addresses (GuestVaHole).
/// </summary>
[Collection("PartiallyResidentRanges")]
public sealed class AmmTableCacheTests : IDisposable
{
    private static readonly uint[] InTheArea = [0x4000_0000, 0x90, 7];
    private static readonly uint[] Outside = [0x4000_0000, 0x7, 0xC8];

    public AmmTableCacheTests() => PartiallyResidentRanges.ResetMirror();

    public void Dispose() => PartiallyResidentRanges.ResetMirror();

    [Fact]
    public void TheAddressesCountOnlyOnceTheTitleUsesAmm()
    {
        // Another test of this process may have reserved the area already; the GPU process of the split is only told.
        var reservedHere = AmprExports.ContainsAmmRange(AmprExports.AmmAreaStart, 1);
        Assert.Equal(reservedHere, ShaderProgramCache.PointsIntoAmmArea(InTheArea));

        // An aperture is no AMM area.
        _ = PartiallyResidentRanges.Mirror(new PartiallyResidentRanges.Range(1, AmprExports.AmmAreaStart, 0x1_0000, LazilyBacked: true));
        Assert.Equal(reservedHere, ShaderProgramCache.PointsIntoAmmArea(InTheArea));

        _ = PartiallyResidentRanges.Mirror(new PartiallyResidentRanges.Range(
            PartiallyResidentRanges.AmmArea, AmprExports.AmmAreaStart, 0x40_0000_0000, LazilyBacked: false));
        Assert.True(ShaderProgramCache.PointsIntoAmmArea(InTheArea));
        Assert.False(ShaderProgramCache.PointsIntoAmmArea(Outside));
    }
}
