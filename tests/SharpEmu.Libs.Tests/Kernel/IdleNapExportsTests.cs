// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

/// <summary>The nap of idle guest job workers (IdleNapExports) under its two live switches.</summary>
public sealed class IdleNapExportsTests
{
    private static long Ticks(double microseconds) => (long)(microseconds * Stopwatch.Frequency / 1_000_000);

    private static TimeSpan Nap(uint requestedMicroseconds)
    {
        var context = new CpuContext(new FakeCpuMemory(0x1000, 0x1000), Generation.Gen5) { [CpuRegister.Rdi] = requestedMicroseconds };
        var started = Stopwatch.GetTimestamp();
        Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_OK, IdleNapExports.IdleNap(context));
        return Stopwatch.GetElapsedTime(started);
    }

    // SHARPEMU_IDLE_NAP_LENGTH_US replaces the length the title patch asked for; 0 keeps it. The bounds are far apart, so
    // a loaded host cannot blur them.
    [Fact]
    public void TheLengthSwitchReplacesTheRequestedNap()
    {
        var previous = LiveSwitches.IdleNapLength.Value;
        try
        {
            LiveSwitches.IdleNapLength.SetNow(0);
            Assert.True(Nap(20_000) >= TimeSpan.FromMilliseconds(19), "the requested nap was cut short");
            LiveSwitches.IdleNapLength.SetNow(100);
            Assert.True(Nap(10_000_000) < TimeSpan.FromSeconds(5), "the requested length was slept, not the switch's");
        }
        finally
        {
            LiveSwitches.IdleNapLength.SetNow(previous);
        }
    }

    // SHARPEMU_IDLE_NAP_SPIN_US: the first microseconds of an idle spell return at once, the rest nap, and a worker that
    // worked in between starts a new spell.
    [Fact]
    public void AnIdleSpellSpinsBeforeItNaps()
    {
        long lastNapEnd = 0, spellStart = 0;
        var start = Ticks(10_000_000);
        Assert.True(IdleNapExports.StillSpins(start, 200, ref lastNapEnd, ref spellStart));
        Assert.True(IdleNapExports.StillSpins(start + Ticks(90), 200, ref lastNapEnd, ref spellStart));
        Assert.True(IdleNapExports.StillSpins(start + Ticks(180), 200, ref lastNapEnd, ref spellStart));
        Assert.False(IdleNapExports.StillSpins(start + Ticks(210), 200, ref lastNapEnd, ref spellStart));

        // The nap ends; the next look for work belongs to the same spell and naps at once.
        lastNapEnd = start + Ticks(1_210);
        Assert.False(IdleNapExports.StillSpins(start + Ticks(1_220), 200, ref lastNapEnd, ref spellStart));

        // A job ran for a millisecond after the nap: a new spell spins again.
        Assert.True(IdleNapExports.StillSpins(start + Ticks(2_300), 200, ref lastNapEnd, ref spellStart));
    }

    [Theory]
    [InlineData(null, 0)]
    [InlineData("", 0)]
    [InlineData("0", 0)]
    [InlineData(" 250 ", 250)]
    [InlineData("100000", 100_000)]
    public void TheStartValueIsWholeMicroseconds(string? value, int expected) =>
        Assert.Equal(expected, LiveSwitches.ParseMicrosecondsEnvironment("SHARPEMU_IDLE_NAP_LENGTH_US", value));

    [Theory]
    [InlineData("-1")]
    [InlineData("100001")]
    [InlineData("0.5")]
    [InlineData("1ms")]
    public void AStartValueTheSwitchDoesNotTakeIsRefused(string value) =>
        Assert.Contains("SHARPEMU_IDLE_NAP_SPIN_US",
            Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParseMicrosecondsEnvironment("SHARPEMU_IDLE_NAP_SPIN_US", value)).Message);
}
