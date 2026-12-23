// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed class MetalPerfOverlayRefreshTests
{
    // An unchanged guest frame is presented again only when the overlay has something new to show: at 15 fps
    // a guest frame lasts 67 ms, and a refresh due before that costs a second full-screen present per frame.
    [Theory]
    [InlineData(67, false, 10, false)]
    [InlineData(99, false, 10, false)]
    [InlineData(100, false, 10, true)]
    [InlineData(33, false, 30, true)]
    [InlineData(32, true, 10, false)]
    [InlineData(33, true, 10, true)]
    [InlineData(16, true, 60, true)]
    [InlineData(16, false, 60, true)]
    public void AnUnchangedFrameIsPresentedAgainAtTheOverlaysRate(long sinceFilled, bool interaction, int liveHz, bool due) =>
        Assert.Equal(due, MetalV2Presenter.PerfOverlayRefreshDue(sinceFilled, interaction, liveHz));
}
