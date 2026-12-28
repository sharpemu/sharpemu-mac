// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory.GpuMemory;

public sealed class GuestSpanTests
{
    [Theory]
    [InlineData(0UL, 0UL, true)]
    [InlineData(0UL, TrackerLayout.SpaceBytes, true)]
    [InlineData(0x1000UL, (TrackerLayout.SpaceBytes) - 0x1000, true)]
    [InlineData(TrackerLayout.SpaceBytes, 0UL, false)]
    [InlineData(0x1000UL, (TrackerLayout.SpaceBytes) - 0xFFF, false)]
    public void IsValid_ChecksTheGpuAddressSpaceBound(ulong address, ulong size, bool expected)
    {
        Assert.Equal(expected, new GuestSpan(address, size).IsValid);
    }

    // On a host that blocks the start of the application area a title's reservation, and the frame
    // buffers and PRT aperture inside it, end past the console's 0xFC_0000_0000 (and past 1 TiB): the
    // GPU memory trackers and the GPU process's replica of guest memory reach that far, and the
    // guest allocator arena starts above them.
    [Fact]
    public void TheTrackedSpaceCoversTheApplicationAreaOfAHostThatBlocksItsStart()
    {
        // 0x15C_0000_0000 on x64.
        Assert.Equal(GuestMemoryLayout.HostPlacementStart + 0xEC_0000_0000UL, GuestMemoryLayout.ShiftedUserAreaEnd);
        Assert.True(GuestMemoryLayout.UserAreaEnd < GuestMemoryLayout.ShiftedUserAreaEnd);
        Assert.True(GuestMemoryLayout.HostUserAreaEnd <= GuestMemoryLayout.ShiftedUserAreaEnd);
        Assert.True(GuestMemoryLayout.ShiftedUserAreaEnd <= TrackerLayout.SpaceBytes);
        Assert.True(new GuestSpan(GuestMemoryLayout.ShiftedUserAreaEnd - 0x4000, 0x4000).IsValid);
        Assert.True(GuestGpuMemoryHook.IsWithinGpuAddressSpace(GuestMemoryLayout.ShiftedUserAreaEnd - 0x4000, 0x4000));
        Assert.Equal(TrackerLayout.SpaceBytes, GuestReplica.DefaultWindowEnd);
        Assert.True(SplitBackingLayout.ArenaAddressFloor >= GuestMemoryLayout.ShiftedUserAreaEnd);
    }

    [Fact]
    public void End_IsAddressPlusSize()
    {
        Assert.Equal(0x3000UL, new GuestSpan(0x1000, 0x2000).End);
        Assert.Equal(GuestSpan.Empty, default(GuestSpan));
    }
}
