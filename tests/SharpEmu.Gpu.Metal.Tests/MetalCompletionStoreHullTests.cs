// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The hull test every reader of guest bytes makes against the completion-landed stores still owed
// (MetalRenderHost.CompletionStoresMayOverlap).
public sealed class MetalCompletionStoreHullTests
{
    [Theory]
    // A read running to the top of the address space wrapped to a small end and missed a store at the top.
    [InlineData(ulong.MaxValue - 3, 8UL, ulong.MaxValue - 16, ulong.MaxValue, true)]
    [InlineData(ulong.MaxValue - 0xFF, 0x1000UL, ulong.MaxValue - 0x80, ulong.MaxValue - 0x40, true)]
    [InlineData(0x1000UL, 0x100UL, 0x1100UL, 0x1200UL, false)]
    [InlineData(0x1000UL, 0x101UL, 0x1100UL, 0x1200UL, true)]
    [InlineData(0x1200UL, 0x10UL, 0x1100UL, 0x1200UL, false)]
    [InlineData(0x1100UL, 0UL, 0x1000UL, 0x1200UL, false)]
    // Nothing owed: the hull is empty.
    [InlineData(0x1000UL, 0x100UL, ulong.MaxValue, 0UL, false)]
    public void AReadMeetsTheHullOfTheOwedStores(ulong address, ulong size, ulong low, ulong high, bool expected) =>
        Assert.Equal(expected, MetalRenderHost.HullOverlaps(address, size, low, high));
}
