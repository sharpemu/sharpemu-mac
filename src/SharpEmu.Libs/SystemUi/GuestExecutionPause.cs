// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.SystemUi;

// Holds the guest at its next import while the system menu is open, and stands the guest clock still meanwhile, so the
// guest sees no time pass behind the menu (its timers, frame pacing and audio clocks resume where they stopped). Engage and
// Release are idempotent: one clock pause however often the menu engages, given back exactly once.
internal static class GuestExecutionPause
{
    private static readonly ManualResetEventSlim Running = new(initialState: true);
    private static readonly object Gate = new();
    private static int _engaged;

    internal static bool IsEngaged => Volatile.Read(ref _engaged) != 0;

    internal static void Engage()
    {
        lock (Gate)
        {
            if (_engaged != 0)
            {
                return;
            }

            Running.Reset();
            Volatile.Write(ref _engaged, 1);
            GuestClockHold.Pause();
        }
    }

    internal static void Release()
    {
        lock (Gate)
        {
            if (_engaged == 0)
            {
                return;
            }

            Volatile.Write(ref _engaged, 0);
            GuestClockHold.Resume();
            Running.Set();
        }
    }

    internal static void WaitWhileEngaged()
    {
        while (IsEngaged && !HostSessionControl.IsShutdownRequested)
        {
            Running.Wait(50);
        }
    }
}
