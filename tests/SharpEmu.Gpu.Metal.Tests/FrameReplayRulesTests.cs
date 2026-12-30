// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.FrameReplay;
using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>What the frame replay decides without a device (docs/macos/frame-replay.md).</summary>
public sealed class FrameReplayRulesTests
{
    private static byte[][] Words(params uint[] values) => [.. values.Select(BitConverter.GetBytes)];

    // A replay may go by a label's value only where the recording shows a counter: anything else is a wrong answer of this build.
    [Fact]
    public void OnlyALabelThatEverGrewIsACounter()
    {
        Assert.True(FrameReplayer.CountsUp(Words(0x1F0A5, 0x1F0C6, 0x1F0C6, 0x1F289)));
        Assert.True(FrameReplayer.CountsUp([BitConverter.GetBytes(1UL << 40), BitConverter.GetBytes((1UL << 40) + 1)]));
        Assert.False(FrameReplayer.CountsUp(Words(1)));
        Assert.False(FrameReplayer.CountsUp(Words(7, 7, 7)));
        Assert.False(FrameReplayer.CountsUp(Words(1, 2, 0, 3)));
        Assert.False(FrameReplayer.CountsUp([[1, 0], [2, 0]]));
        // By the words, not the bytes: 0x0100 is more than 0x00FF.
        Assert.True(FrameReplayer.IsPast(BitConverter.GetBytes(0x100u), BitConverter.GetBytes(0xFFu)));
        Assert.False(FrameReplayer.IsPast(BitConverter.GetBytes(0xFFu), BitConverter.GetBytes(0xFFu)));
    }

    // The machine gets slower all the time; the second arm costs 3 more. A B B A takes the drift out.
    [Fact]
    public void ADriftIsNoDifferenceBetweenTwoValuesOfASwitch()
    {
        var passes = Enumerable.Range(4, 8).Select(static loop => (loop, 10.0 + (loop * 2) + ((loop & 3) is 1 or 2 ? 3 : 0))).ToArray();
        Assert.Equal([3.0, 3.0], FrameReplayer.Compare(passes).Differences);
        Assert.Equal(3.0, FrameReplayer.Compare(passes).Second - FrameReplayer.Compare(passes).First, 6);
        Assert.Equal((2.0, 4.0), (FrameReplayer.Quarter([5, 1, 2, 3, 4], 1), FrameReplayer.Quarter([5, 1, 2, 3, 4], 3)));
    }

    [Fact]
    public void ASwitchThatCannotTurnIsRefusedWithTheReason()
    {
        Assert.Null(FrameReplaySwitch.Parse("SHARPEMU_NO_SUCH_SWITCH=0,1", out var problem));
        Assert.Contains("cannot change while", problem);
        Assert.Null(FrameReplaySwitch.Parse($"{LiveSwitches.ProfilePasses.Name}=1,1", out problem));
        Assert.Contains("two different values", problem);
        Assert.Null(FrameReplaySwitch.Parse(LiveSwitches.ProfilePasses.Name, out problem));
        Assert.Contains("NAME=a,b", problem);
        var turns = FrameReplaySwitch.Parse($"{LiveSwitches.ProfilePasses.Name}=0,1", out problem);
        Assert.Equal((0, 1, ""), (turns!.First, turns.Second, problem));
    }
}
