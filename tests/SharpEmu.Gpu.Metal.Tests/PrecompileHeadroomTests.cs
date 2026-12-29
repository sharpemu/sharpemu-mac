// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// When the background shader precompile waits for the game: one tick is a microsecond here.
public sealed class PrecompileHeadroomTests
{
    private const long Second = 1_000_000;

    private readonly PrecompileHeadroom _headroom = new(Second);
    private long _now = 5 * Second;
    private long _idle;
    private double _gpuMs;

    // Presents frames of the given length for about the given time.
    private bool Play(double seconds, double frameMs, double workerMs, double gpuMs)
    {
        for (var played = 0.0; played < seconds * 1000; played += frameMs)
        {
            _now += (long)(frameMs * 1000);
            _idle += (long)((frameMs - workerMs) * 1000);
            _gpuMs += gpuMs;
            _headroom.NoteFrame(_now, _idle, _gpuMs);
        }

        return _headroom.IsShort(_now);
    }

    [Theory]
    // Measured per frame, 2026-12-23: Demon's Souls at 1080p, a GPU-bound title below its rate, two titles at 60 fps.
    [InlineData(84, 57, 50, true)]
    [InlineData(22, 12, 14, true)]
    [InlineData(16.7, 3.1, 9.3, false)]
    [InlineData(16.7, 4.1, 7.6, false)]
    // A light title locked to 30 fps has room, slow as its frames are.
    [InlineData(33.3, 8, 12, false)]
    public void AFrameTheWorkerAndTheGpuFillLeavesNoRoom(double frameMs, double workerMs, double gpuMs, bool isShort) =>
        Assert.Equal(isShort, Play(3, frameMs, workerMs, gpuMs));

    // A loading screen is where more threads compile; the lightest title in play is none.
    [Theory]
    [InlineData(16.7, 1, 2, true)]
    [InlineData(16.7, 2, 3, false)]
    // One to three frames a second with next to nothing in them, an open-world title's loading screen.
    [InlineData(400, 5, 20, true)]
    public void AGameThatRendersNextToNothingIsIdle(double frameMs, double workerMs, double gpuMs, bool idle)
    {
        Play(3, frameMs, workerMs, gpuMs);
        Assert.Equal(idle, _headroom.IsIdle(_now));
        // No frames at all, and the first ones after that until they were measured.
        Assert.True(_headroom.IsIdle(_now + 3 * Second));
        _now += 3 * Second;
        Play(0.05, frameMs, workerMs, gpuMs);
        Assert.False(_headroom.IsIdle(_now));
    }

    // A game in play that something holds up, compiles perhaps, is not idle, and neither is one that freezes for some
    // seconds. A loading screen that presents nothing at all is, a little later.
    [Theory]
    [InlineData(84, 57, 50)]
    [InlineData(660, 45, 90)]
    [InlineData(1900, 60, 120)]
    public void AGameInPlayThatIsHeldUpIsNotIdle(double frameMs, double workerMs, double gpuMs)
    {
        Play(6, frameMs, workerMs, gpuMs);
        Assert.False(_headroom.IsIdle(_now));
        Assert.False(_headroom.IsIdle(_now + 7 * Second));
        Assert.True(_headroom.IsIdle(_now + 11 * Second));
        // The first frames after a freeze: nothing is known of them yet.
        _now += 7 * Second;
        Play(0.05, frameMs, workerMs, gpuMs);
        Assert.False(_headroom.IsIdle(_now + 3 * Second));
        // Frames of a loading screen after it.
        Play(4, 100, 2, 3);
        Assert.True(_headroom.IsIdle(_now));
    }

    [Fact]
    public void OneSlowFrameDecidesNothing()
    {
        Play(3, 16.7, 3, 8);
        Assert.False(Play(0.01, 120, 110, 100));
        Assert.False(Play(3, 16.7, 3, 8));
    }

    [Fact]
    public void ALoadBetweenTheLimitsKeepsWhatWas()
    {
        Assert.False(Play(3, 20, 8, 10));
        Assert.True(Play(3, 20, 10, 11));
        Assert.True(Play(3, 20, 8, 10));
        Assert.False(Play(3, 20, 6, 10));
    }

    [Fact]
    public void ThereIsRoomWhenNothingIsPresented()
    {
        Assert.True(Play(3, 84, 57, 50));
        Assert.True(_headroom.IsShort(_now + Second));
        Assert.False(_headroom.IsShort(_now + 3 * Second));

        // The first frame after the gap measures nothing: the gap is not the frames' load.
        _now += 10 * Second;
        _gpuMs += 9000;
        Assert.False(Play(0.05, 84, 57, 50));
        Assert.True(Play(3, 84, 57, 50));
    }

    [Fact]
    public void ANewRenderHostStartsAgain()
    {
        Assert.True(Play(3, 84, 57, 50));
        _idle = 0;
        _gpuMs = 0;
        Assert.False(Play(0.05, 84, 57, 50));
        Assert.True(Play(3, 84, 57, 50));
    }

    [Theory]
    [InlineData(100.0, 100.5, 0.5)]
    // A finished command buffer without a start time: its end alone is the host's uptime.
    [InlineData(0, 135_583, 0)]
    [InlineData(0, 0, 0)]
    [InlineData(100.5, 100.0, 0)]
    public void ACommandBufferWithoutAStartTookNoGpuTime(double start, double end, double seconds) =>
        Assert.Equal(seconds, MetalRenderHost.ExecutionSeconds(start, end), 9);

    [Theory]
    [InlineData(100.0, 100.0125, "12.50")]
    [InlineData(100.0125, 100.0, "-12.50")]
    [InlineData(0, 135_583, "n/a")]
    [InlineData(135_583, 0, "n/a")]
    public void ALogLineNamesNoSpanFromATimeMetalDidNotGive(double from, double to, string text) =>
        Assert.Equal(text, MetalRenderHost.SpanMs(from, to));
}
