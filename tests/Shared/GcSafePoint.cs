// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;

namespace SharpEmu.Tests.Shared;

// A loop that runs until another managed thread tells it to stop (a stop flag, a phase change, a count) must reach a
// GC safe point by itself in every iteration: call Poll() there.
//
// Without one, a loop that neither blocks nor calls native code can be stopped for a collection only by the runtime's
// activation signal (SIGUSR1 on macOS). On macOS the signal's si_pid is kept per process, not per signal, so a child
// process that exits while the signal is being delivered leaves its own pid there; the runtime then takes the signal
// for another process's, ignores it, and never signals that thread again (its pending-activation flag stays set). The
// collection waits for the loop, the loop waits for a thread the collection has stopped, and the process hangs with
// one thread spinning and every other one parked in RareDisablePreemptiveGC.
internal static class GcSafePoint
{
    // Thread.SpinWait with a small count is a SuppressGCTransition call, after which a pending collection is polled
    // for: the thread parks at once whether or not an activation signal ever reaches it. It costs a few nanoseconds.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Poll() => Thread.SpinWait(1);
}
