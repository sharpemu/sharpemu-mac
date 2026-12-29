// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Cpu.Translation;

namespace SharpEmu.Core.Loader;

/// <remarks>
/// Where guest code is translated, no probe is patched into it: the translation of a pause in a short loop measures how
/// long the thread has waited, and the thread leaves translated code to nap here. The thresholds are the probe's.
/// </remarks>
internal static unsafe partial class SpinNapRuntime
{
    private static long _translatedNaps;
    private static long _translatedAbEpoch;
    private static int _translatedReported;

    /// <summary>How often a thread in translated code has slept instead of waiting on.</summary>
    internal static long TranslatedNapCount => Interlocked.Read(ref _translatedNaps);

    /// <summary>Has a thread that waits in translated code come to <see cref="NapTranslated"/>.</summary>
    internal static void Limit(GuestRunner runner)
    {
        if (Interlocked.Exchange(ref _translatedReported, 1) == 0)
        {
            ReportTranslated();
        }

        if (IsEnabled)
        {
            runner.LimitSpinning(TimeSpan.FromMicroseconds(IdleMicroseconds), TimeSpan.FromMicroseconds(GapMicroseconds));
        }
    }

    /// <summary>
    /// One nap, which the next pause sees as the end of the wait: the thread then waits awake for the whole threshold
    /// again, as after a nap of the probe.
    /// </summary>
    internal static void NapTranslated(GuestRunner runner)
    {
        if (TranslatedNap.AbPeriod != 0)
        {
            var now = Stopwatch.GetTimestamp();
            var epoch = Interlocked.CompareExchange(ref _translatedAbEpoch, now, 0);
            if (epoch == 0)
            {
                Console.Error.WriteLine($"[LOADER][INFO] spin nap A/B: begins now, period_s={TranslatedNap.AbPeriod / Stopwatch.Frequency} (even phases nap)");
            }
            else if ((now - epoch) / TranslatedNap.AbPeriod % 2 != 0)
            {
                // Without this every further pause would end up here, which is no plain wait to compare with.
                runner.BeginNewWait();
                return;
            }
        }

        Interlocked.Increment(ref _translatedNaps);
        TranslatedNap.Sleep(TranslatedNap.Argument);
    }

    private static void ReportTranslated()
    {
        Console.Error.WriteLine(IsEnabled
            ? $"[LOADER][INFO] spin nap: {NapMicroseconds} us once a thread has waited for {IdleMicroseconds} us, in translated code"
            : $"[LOADER][INFO] spin nap: off ({EnvironmentVariable}=0)");
        if (LockedEnabled || PauseDelayNanoseconds != 0 || PauseStatsEnabled)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] {LockedEnvironmentVariable}, {PauseDelayEnvironmentVariable} and {PauseStatsEnvironmentVariable} do nothing for translated guest code.");
        }
    }

    /// <summary>What a nap needs, read once.</summary>
    private static class TranslatedNap
    {
        public static readonly delegate* unmanaged<uint, int> Sleep;
        public static readonly uint Argument;
        public static readonly long AbPeriod =
            int.TryParse(Environment.GetEnvironmentVariable(AbEnvironmentVariable), out var seconds) && seconds > 0
                ? seconds * Stopwatch.Frequency
                : 0;

        static TranslatedNap()
        {
            if (!TryResolveHostSleep(NapMicroseconds, out var address, out Argument))
            {
                throw new InvalidOperationException("The host has no function to sleep with.");
            }

            Sleep = (delegate* unmanaged<uint, int>)address;
        }
    }
}
