// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Frozen;
using System.Diagnostics;
using SharpEmu.HLE.Host;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Lets a guest thread sleep in a waiting loop that makes no call (<see cref="IdleLoop.WaitsAtClock"/>), at the clock read
/// between two looks at what it waits for: a main loop that watches the GPU's frame counter this way took a core for it.
/// Translated code comes out for every clock read, so nothing is patched; code the CPU runs itself does not, and there such
/// a loop keeps spinning. The policy is that of <see cref="IdleWaitHooks"/>.
/// </summary>
internal static class IdleClockWaits
{
    private const double RoundMarginMicroseconds = 5;
    private const double InstructionsPerMicrosecond = 1000;

    private readonly record struct Place(long RoundLimit, long SleepAfter, double WaitedPerSlept, long Shortest, long Longest);

    [ThreadStatic]
    private static (ulong Place, ulong Stack, long Start, long Last) t_wait;

    private static readonly object _gate = new();
    private static volatile FrozenDictionary<ulong, Place> _places = FrozenDictionary<ulong, Place>.Empty;
    private static long _sleeps;

    /// <summary>How often a thread has slept at a clock read.</summary>
    internal static long CountSleeps() => Interlocked.Read(ref _sleeps);

    internal static bool IsInstalled(IdleLoop loop) => loop.WaitsAtClock && loop.WaitCalls.Any(_places.ContainsKey);

    internal static void Install(IdleLoop loop, in IdleWaitHooks.Policy policy)
    {
        var round = RoundMarginMicroseconds + loop.Instructions / InstructionsPerMicrosecond +
            loop.PausedTicks * 1_000_000.0 / IdleWaitHooks.CounterFrequency;
        var place = new Place(
            Ticks(round), Ticks(policy.SleepAfterMicroseconds), policy.WaitedPerSlept, Ticks(policy.MinimumSleepMicroseconds),
            Ticks(policy.MaximumSleepMicroseconds));
        lock (_gate)
        {
            _places = new Dictionary<ulong, Place>(_places) { [loop.WaitCalls[0]] = place }.ToFrozenDictionary();
        }
    }

    /// <summary>The guest read the clock at <paramref name="address"/>. Sleeps when that has gone on for long enough.</summary>
    internal static void Look(ulong address, ulong stackPointer)
    {
        var places = _places;
        if (places.Count == 0 || !places.TryGetValue(address, out var place))
        {
            return;
        }

        ref var wait = ref t_wait;
        var now = Stopwatch.GetTimestamp();
        // Another wait, or something was done since the last look.
        if (wait.Place != address || wait.Stack != stackPointer || now - wait.Last > place.RoundLimit)
        {
            wait = (address, stackPointer, now, now);
            return;
        }

        var waited = now - wait.Start;
        if (waited >= place.SleepAfter)
        {
            var sleep = Math.Clamp((long)(waited / place.WaitedPerSlept), place.Shortest, place.Longest);
            HostPreciseClock.SleepMicroseconds(sleep * 1_000_000 / Stopwatch.Frequency);
            Interlocked.Increment(ref _sleeps);
            now = Stopwatch.GetTimestamp();
        }

        wait.Last = now;
    }

    private static long Ticks(double microseconds) => (long)(microseconds * Stopwatch.Frequency / 1_000_000);
}
