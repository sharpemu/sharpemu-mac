// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Action = SharpEmu.Gpu.Metal.V2.MetalV2Presenter.FlipHostAction;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A video-out flip before any GPU submission. The render host used to be created only by the first submission, so a
/// title that flips CPU-drawn frames first had every one refused and nothing reached the window (found by the gpuflip
/// synthetic guest: 120 flips, flip_attempts=0 in B). Once the window is started the flip creates the host; it never does
/// so without a window, after the window closed, or while the session shuts down.
/// </summary>
public sealed class MetalV2FlipHostTests
{
    [Fact]
    public void AFlipBeforeAnySubmissionCreatesTheHostOnceTheWindowIsStarted() =>
        Assert.Equal(Action.Create, MetalV2Presenter.DecideFlipHost(hostExists: false, windowStarted: true, closed: false, shutdownRequested: false));

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    [InlineData(true, true, true)]
    public void AFlipWithNoWindowOrAfterCloseOrDuringShutdownStartsNoHost(bool windowStarted, bool closed, bool shutdownRequested) =>
        Assert.Equal(Action.Refuse, MetalV2Presenter.DecideFlipHost(hostExists: false, windowStarted, closed, shutdownRequested));

    [Theory]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    [InlineData(false, false, false)]
    public void AnExistingHostTakesTheFlipAsBefore(bool windowStarted, bool closed, bool shutdownRequested) =>
        Assert.Equal(Action.Use, MetalV2Presenter.DecideFlipHost(hostExists: true, windowStarted, closed, shutdownRequested));
}
