// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>
/// macOS ends a coalesced 16 ms wait 2 ms late or more (half of it in a process that inherited a background app's latency
/// tier). A guest that paces its frames by sleeping sees every one of those.
/// </summary>
public sealed class HostPreciseClockTimerTests
{
    private const long SleepMicroseconds = 16_000;
    private const long LateLimitMicroseconds = 700;

    [Theory]
    [InlineData(null, true)]
    [InlineData("1", true)]
    [InlineData(" 0 ", false)]
    [InlineData("0", false)]
    public void OnlyZeroTurnsTheCriticalTimersOff(string? value, bool expected) =>
        Assert.Equal(expected, HostPreciseClock.CriticalTimersEnabled(value));

    [Fact]
    public void ASleepOfOneFrameIsNotCoalesced() => AssertPunctual(HostPreciseClock.SleepUntil);

    [Fact]
    public void ATimedWaitOfOneFrameIsNotCoalesced()
    {
        using var signal = new HostPreciseClock.PreciseSignal();
        AssertPunctual(deadline => Assert.False(signal.WaitUntil(deadline)));
    }

    [Fact]
    public void ASignalEndsATimedWaitAndItsTimerDoesNotEndTheNextOne()
    {
        using var signal = new HostPreciseClock.PreciseSignal();
        signal.Signal();
        var start = Stopwatch.GetTimestamp();
        Assert.True(signal.WaitUntil(start + Ticks(5_000_000)));

        // The second signal arrives while the thread waits with a timer armed.
        using var waiting = new ManualResetEventSlim();
        var signaller = new Thread(() =>
        {
            waiting.Wait();
            Thread.Sleep(5);
            signal.Signal();
        });
        signaller.Start();
        waiting.Set();
        Assert.True(signal.WaitUntil(Stopwatch.GetTimestamp() + Ticks(5_000_000)));
        signaller.Join();

        // The timer of an interrupted short wait fires inside the next, longer one, which must still last its time.
        var interrupter = new Thread(() => signal.Signal());
        interrupter.Start();
        _ = signal.WaitUntil(Stopwatch.GetTimestamp() + Ticks(30_000));
        interrupter.Join();
        while (signal.WaitUntil(Stopwatch.GetTimestamp()))
        {
        }

        var deadline = Stopwatch.GetTimestamp() + Ticks(60_000);
        Assert.False(signal.WaitUntil(deadline));
        Assert.True(Stopwatch.GetTimestamp() >= deadline);
    }

    [Fact]
    public void SleepsNeverEndEarly()
    {
        foreach (var microseconds in new long[] { 1, 30, 39, 41, 100, 900, 3_000 })
        {
            for (var i = 0; i < 20; i++)
            {
                var deadline = Stopwatch.GetTimestamp() + Ticks(microseconds);
                HostPreciseClock.SleepUntil(deadline);
                Assert.True(Stopwatch.GetTimestamp() >= deadline, $"a sleep of {microseconds} us ended early");
            }
        }
    }

    // A loaded runner delays single wake-ups, and whole rounds of them; coalescing delays every round. One punctual round
    // in twenty tells the two apart.
    private static void AssertPunctual(Action<long> sleepUntil)
    {
        if (!HostPreciseClock.IsPrecise || !HostPreciseClock.CriticalTimersEnabled(Environment.GetEnvironmentVariable("SHARPEMU_MACOS_PRECISE_SLEEP")))
        {
            return;
        }

        var best = double.MaxValue;
        for (var round = 0; round < 20; round++)
        {
            var late = new double[9];
            for (var i = 0; i < late.Length; i++)
            {
                var deadline = Stopwatch.GetTimestamp() + Ticks(SleepMicroseconds);
                sleepUntil(deadline);
                late[i] = (Stopwatch.GetTimestamp() - deadline) * 1e6 / Stopwatch.Frequency;
            }

            Array.Sort(late);
            best = Math.Min(best, late[late.Length / 2]);
            if (best < LateLimitMicroseconds)
            {
                return;
            }
        }

        Assert.Fail($"16 ms sleeps end {best:F0} us late at best (median of a round)");
    }

    private static long Ticks(long microseconds) => HostPreciseClock.MicrosecondsToTicks(microseconds);
}
