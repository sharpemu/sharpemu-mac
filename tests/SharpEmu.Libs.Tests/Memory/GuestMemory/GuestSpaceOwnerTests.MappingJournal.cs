// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using Xunit;
using static SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport;

namespace SharpEmu.Libs.Tests.Memory.GuestMemory;

// The mapping journal (GuestSpaceOwner.TryCollectMappingChanges): the ranges the mapping changes after a version touched,
// none when nothing changed, and unknown (false) from the start or after a change that named no range.
public sealed unsafe partial class GuestSpaceOwnerTests
{
    [Fact]
    public void TheMappingJournalNamesTheRangesChangedSinceAVersion()
    {
        if (!Supported) return;
        var host = new FailingHostViews(HostViewMemory.Create());
        using var owner = new GuestSpaceOwner(host, BackingSize);
        var granularity = Math.Max(host.Granularity, Page);
        var address = ProbeGuestAddress(host, 4 * granularity);
        var changes = new List<(ulong Address, ulong Size)>();
        Assert.True(owner.TryReserveAddressRange(address, 4 * granularity));

        // From the start nothing is known; the answer still carries the version to start from.
        Assert.False(owner.TryCollectMappingChanges(long.MinValue, changes, out var start));
        Assert.True(owner.TryCollectMappingChanges(start, changes, out var same));
        Assert.Equal(start, same);
        Assert.Empty(changes);

        Assert.True(owner.MapShared(address, granularity, 0, HostPageProtection.ReadWrite, out _));
        Assert.True(owner.MapShared(address + 2 * granularity, granularity, granularity, HostPageProtection.ReadWrite, out _));
        Assert.True(owner.TryCollectMappingChanges(start, changes, out var mapped));
        Assert.Equal([(address, granularity), (address + 2 * granularity, granularity)], changes);

        Assert.True(owner.UnmapShared(address, granularity));
        Assert.True(owner.TryCollectMappingChanges(mapped, changes, out var unmapped));
        Assert.Equal([(address, granularity)], changes);
        Assert.True(unmapped > mapped);

        // Releasing every range names none: whatever was derived from the views is unknown again.
        owner.ReleaseAddressRanges();
        Assert.False(owner.TryCollectMappingChanges(unmapped, changes, out _));
    }
}
