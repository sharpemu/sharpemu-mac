// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.FrameState;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.FrameState;

/// <summary>What the frame recorder works out by itself (docs/macos/frame-replay.md). Whole recordings: FrameReplayToolTests of the Metal tests.</summary>
public sealed class FrameRecorderTests
{
    private static FrameView View(ulong address, ulong size, ulong offset) => new(address, size, offset, 3);

    private static void AssertDifference(FrameView[] of, FrameView[] without, params FrameView[] expected) =>
        Assert.Equal(expected, FrameRecorder.Difference(of, without));

    // The kernel cuts a view in three to unmap its middle. Unmapping and mapping the rest again would take the images there away.
    [Fact]
    public void ViewsThatWereOnlyCutOrJoinedDifferInNothing()
    {
        FrameView[] whole = [View(0x10000, 0x30000, 0x50000)];
        FrameView[] parts = [View(0x10000, 0x10000, 0x50000), View(0x20000, 0x10000, 0x60000), View(0x30000, 0x10000, 0x70000)];
        AssertDifference(whole, parts);
        AssertDifference(parts, whole);
        AssertDifference(whole, [parts[0], parts[2]], View(0x20000, 0x10000, 0x60000));
        AssertDifference([parts[0], parts[2]], whole);
    }

    [Fact]
    public void AViewThatShowsOtherMemoryNowIsGoneAndNew()
    {
        FrameView[] before = [View(0x10000, 0x20000, 0), View(0x40000, 0x10000, 0x40000)];
        FrameView[] after = [View(0x10000, 0x10000, 0), View(0x20000, 0x10000, 0x90000), View(0x40000, 0x10000, 0x40000)];
        AssertDifference(before, after, View(0x20000, 0x10000, 0x10000));
        AssertDifference(after, before, View(0x20000, 0x10000, 0x90000));
        AssertDifference(after, [], after);
        AssertDifference([], after);
    }

    [Theory]
    [InlineData(0UL, 0x10UL, false)]
    [InlineData(0UL, 0x11UL, true)]
    [InlineData(0x2FUL, 0x30UL, true)]
    [InlineData(0x30UL, 0x40UL, false)]
    [InlineData(0x3FUL, 0x100UL, true)]
    [InlineData(0x50UL, 0x60UL, false)]
    public void MergedRangesAnswerWhatTheyTouch(ulong start, ulong end, bool touches)
    {
        var merged = FrameRecorder.Merge([(0x40, 0x50), (0x20, 0x30), (0x10, 0x20)]);
        Assert.Equal([(0x10UL, 0x30UL), (0x40UL, 0x50UL)], merged);
        Assert.Equal(touches, FrameRecorder.Touches(merged, start, end));
    }

    [Fact]
    public void WithoutAFolderThereIsNoRecorder()
    {
        Assert.Null(Environment.GetEnvironmentVariable(FrameRecorder.FolderVariable));
        FrameRecorder.Arm(null!);
        Assert.Null(FrameRecorder.Current);
        Assert.Null(SharpEmu.HLE.GpuMemory.FrameRecordHooks.Guest);
        Assert.Null(SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuWrite);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(" 0 ")]
    public void AtLaunchTheRecorderIsOff(string? value) => Assert.Equal(0, LiveSwitches.ParseFrameRecordEnvironment(value));

    [Fact]
    public void ARecordingCannotBeAskedForAtLaunch() =>
        Assert.Contains("SHARPEMU_LIVE_CONTROL",
            Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParseFrameRecordEnvironment("4")).Message);
}
