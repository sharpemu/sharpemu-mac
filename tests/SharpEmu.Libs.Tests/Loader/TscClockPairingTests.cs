// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Loader;

/// <summary>
/// Two TSC clocks live side by side once the guest TSC can run at the console rate: the guest-visible counter
/// (sceKernelReadTsc, rewritten and trapped RDTSC/RDTSCP) at <see cref="KernelRuntimeCompatExports.TscFrequency"/>,
/// and the raw host counter (the spin-nap probes' own rdtsc, which nothing rewrites) at
/// <see cref="KernelRuntimeCompatExports.HostTscFrequency"/>. Each value must be converted with its own clock's rate.
/// The measured test checks that against the wall clock, so it holds with the multiplier on and off.
/// </summary>
public sealed class TscClockPairingTests(ITestOutputHelper output)
{
    private const double Tolerance = 0.01;

    [Fact]
    public void TheSpinNapProbesConvertWithTheHostCounterRate()
    {
        Assert.Equal(KernelRuntimeCompatExports.HostTscFrequency, SpinNapRuntime.ProbeCounterFrequency);
        Assert.Equal(
            KernelRuntimeCompatExports.SelectGuestVisibleTscFrequency(
                KernelRuntimeCompatExports.HostTscFrequency, KernelRuntimeCompatExports.GuestTscMultiplier),
            KernelRuntimeCompatExports.TscFrequency);
    }

    // Before the console-rate TSC the probes were built with TscFrequency, which was the host rate. With the
    // multiplier on, TscFrequency becomes the console rate while the probe still counts host ticks, so a threshold
    // built from it would be off by guest/host (1.59x at 1 GHz, 66x at a 24 MHz counter).
    [Theory]
    [InlineData(1_000_000_000UL)]
    [InlineData(24_000_000UL)]
    [InlineData(3_000_000_000UL)]
    public void ANapThresholdKeepsItsLengthInTimeWhenTheGuestRateChanges(ulong hostFrequency)
    {
        const uint idleMicroseconds = 500;
        var beforeMerge = SpinNapRuntime.TicksFor(
            idleMicroseconds, KernelRuntimeCompatExports.SelectGuestVisibleTscFrequency(hostFrequency, 0));
        var multiplier = KernelRuntimeCompatExports.SelectGuestTscMultiplier(
            null, hostHasBmi2: true, hostFrequency, KernelRuntimeCompatExports.GuestTscFrequency);
        Assert.NotEqual(0UL, multiplier);
        Assert.Equal(KernelRuntimeCompatExports.GuestTscFrequency,
            KernelRuntimeCompatExports.SelectGuestVisibleTscFrequency(hostFrequency, multiplier));

        // The probe's ticks are host ticks: the guest-visible counter gets there only through the multiplier.
        var probeTicks = SpinNapRuntime.TicksFor(idleMicroseconds, hostFrequency);
        Assert.Equal(beforeMerge, probeTicks);
        Assert.InRange((double)probeTicks / hostFrequency * 1e6, idleMicroseconds * 0.999, idleMicroseconds * 1.001);
        var guestTicksOfTheSameWait = KernelRuntimeCompatExports.ScaleTsc((ulong)probeTicks, multiplier);
        Assert.InRange((double)guestTicksOfTheSameWait / KernelRuntimeCompatExports.GuestTscFrequency * 1e6,
            idleMicroseconds * 0.999, idleMicroseconds * 1.001);
    }

    [Fact]
    public void TheGuestVisibleCounterTicksAtTheReportedRate()
    {
        var rate = Measure(KernelRuntimeCompatExports.ReadTscCounter);
        output.WriteLine($"guest-visible counter: measured {rate:F0} Hz, TscFrequency {KernelRuntimeCompatExports.TscFrequency} Hz, multiplier {KernelRuntimeCompatExports.GuestTscMultiplier}");
        AssertRate(KernelRuntimeCompatExports.TscFrequency, rate);
    }

    private static void AssertRate(ulong expected, double measured) =>
        Assert.InRange(measured, expected * (1 - Tolerance), expected * (1 + Tolerance));

    // Counter ticks per second over about 200 ms of Stopwatch time (mach_absolute_time on macOS).
    private static double Measure(Func<ulong> read)
    {
        var (startCounter, start) = Sample(read);
        Thread.Sleep(200);
        var (endCounter, end) = Sample(read);
        Assert.NotEqual(0UL, startCounter);
        Assert.True(endCounter > startCounter);
        return (endCounter - startCounter) * (double)Stopwatch.Frequency / (end - start);
    }

    // A counter value and the Stopwatch time it was read at: of a few reads, the one with the least Stopwatch time
    // around it, at the middle of that time. One read followed by one Stopwatch reading puts whatever delays the
    // thread between the two into the rate (2 ms of 200 is the whole tolerance).
    private static (ulong Counter, double At) Sample(Func<ulong> read)
    {
        ulong best = 0;
        long bestFrom = 0, bestTo = long.MaxValue;
        for (var attempt = 0; attempt < 16; attempt++)
        {
            var from = Stopwatch.GetTimestamp();
            var counter = read();
            var to = Stopwatch.GetTimestamp();
            if (to - from < bestTo - bestFrom)
            {
                (best, bestFrom, bestTo) = (counter, from, to);
            }
        }

        return (best, (bestFrom + bestTo) / 2.0);
    }
}
