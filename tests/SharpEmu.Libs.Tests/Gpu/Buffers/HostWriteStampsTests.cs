// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Buffers;

public sealed class HostWriteStampsTests
{
    private const ulong Address = 0x12_3456_0000;
    private const ulong Granule = 0x10000;

    [Fact]
    public void AStoreIsSeenByWhoeverLookedBeforeIt()
    {
        var stamps = new HostWriteStamps();
        var before = stamps.Ordinal;
        Assert.False(stamps.WrittenSince(Address, 16, before));

        stamps.Note(Address + Granule - 4, 8);
        Assert.True(stamps.WrittenSince(Address, 16, before));
        Assert.True(stamps.WrittenSince(Address + Granule, 16, before));
        Assert.False(stamps.WrittenSince(Address + (2 * Granule), 16, before));
        Assert.False(stamps.WrittenSince(Address - Granule, Granule, before));
        Assert.False(stamps.WrittenSince(Address, 16, stamps.Ordinal));
    }

    [Fact]
    public void ALaterStoreElsewhereDoesNotHideTheFirst()
    {
        var stamps = new HostWriteStamps();
        var before = stamps.Ordinal;
        stamps.Note(Address, 4);
        var between = stamps.Ordinal;
        stamps.Note(Address + (4 * Granule), 4);
        Assert.True(stamps.WrittenSince(Address, 4, before));
        Assert.False(stamps.WrittenSince(Address, 4, between));
        Assert.True(stamps.WrittenSince(Address + (4 * Granule), 4, between));
    }

    [Fact]
    public void AStoreOrALookOfManyGranulesCountsForEverything()
    {
        var stamps = new HostWriteStamps();
        var before = stamps.Ordinal;
        stamps.Note(Address, 512 * Granule);
        Assert.True(stamps.WrittenSince(0x1000, 4, before));

        var between = stamps.Ordinal;
        stamps.Note(0x1000, 4);
        Assert.True(stamps.WrittenSince(Address, 512 * Granule, between));
    }

    [Fact]
    public void AnEmptyStoreIsNone()
    {
        var stamps = new HostWriteStamps();
        stamps.Note(Address, 0);
        Assert.Equal(0, stamps.Ordinal);
    }
}
