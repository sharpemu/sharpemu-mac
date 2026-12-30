// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.Host;

public sealed class PauseSpinTests
{
    // Half a microsecond a round, however many cores are busy: the loop ends at a time, so a preempted spin ends at its next look.
    [Fact]
    public void TheSpinEndsAfterItsTime()
    {
        var spin = new PauseSpin(rounds: 100);
        var started = Stopwatch.GetTimestamp();
        while (spin.Next())
        {
        }

        Assert.True(Stopwatch.GetElapsedTime(started) >= TimeSpan.FromMicroseconds(49));
        Assert.False(spin.Next());
    }

    [Fact]
    public void ASpinOfNoRoundsLooksOnceAndParks()
    {
        var spin = new PauseSpin(rounds: 0);
        var rounds = 0;
        while (spin.Next() && rounds < 10)
        {
            rounds++;
        }

        Assert.InRange(rounds, 0, 1);
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(1, true)]
    public void TheSwitchOrAnIdleThreadCountsYieldingRounds(int value, bool idle)
    {
        var before = LiveSwitches.PauseSpin.Value;
        try
        {
            LiveSwitches.PauseSpin.SetNow(value);
            var spin = new PauseSpin(rounds: 7, idle);
            var rounds = 0;
            while (spin.Next())
            {
                rounds++;
            }

            Assert.Equal(7, rounds);
        }
        finally
        {
            LiveSwitches.PauseSpin.SetNow(before);
        }
    }
}
