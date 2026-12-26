// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>How the GPU's idle time in front of a command buffer is divided (MetalRenderHost.GpuIdle.cs).</summary>
public sealed class MetalGpuIdleTests
{
    // The GPU finishes at 10 and starts the next buffer at 20.
    [Theory]
    [InlineData(5, 13, 18, 0, 3, 5, 2)]     // no wait; opened, then committed inside the idle time
    [InlineData(11, 13, 18, 1, 2, 5, 2)]    // the host waited for the GPU and woke at 11
    [InlineData(5, 8, 18, 0, 0, 8, 2)]      // opened while the GPU still ran
    [InlineData(5, 7, 9, 0, 0, 0, 10)]      // committed while it still ran: only the driver is left
    [InlineData(5, 13, 25, 0, 3, 7, 0)]     // the commit call returned after the GPU had started
    [InlineData(15, 13, 18, 5, 0, 3, 2)]    // a wait inside the recording: the time up to its end is the wait's
    [InlineData(0, 0, 0, 0, 0, 0, 10)]      // no time known
    public void EachPartOfTheIdleTimeIsCountedOnce(
        double waitEnded, double opened, double committed, double waking, double unrecorded, double held, double starting)
    {
        var parts = MetalRenderHost.PartGpuIdle(10, 20, waitEnded, opened, committed);

        Assert.Equal(new MetalRenderHost.GpuIdleParts(waking, unrecorded, held, starting), parts);
        Assert.Equal(10, parts.Waking + parts.Unrecorded + parts.Held + parts.Starting);
    }
}
