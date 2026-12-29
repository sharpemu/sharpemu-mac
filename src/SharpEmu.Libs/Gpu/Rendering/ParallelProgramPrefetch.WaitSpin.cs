// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.Gpu.Rendering;

// A take whose job is being resolved right now waits for a few microseconds of work on another core, and a sleep and its
// wake cost more than that: it keeps its core busy for a bounded time first (SHARPEMU_PREFETCH_WAIT_SPIN_US). A job nobody
// has started waits for the queue or its gate, so it takes the usual path at once.
public sealed partial class ParallelProgramPrefetch
{
    // The clock is read once per this many looks at the job: a read costs about as much as a pause.
    private const int WaitSpinLooks = 16;
    private const int WaitSpinPause = 2;

    // The GPU worker writes these, whoever writes the report takes them.
    private long _waitSpinEnded, _waitSpinFellThrough, _waitSpinTicks;
    // Whether a take is spinning on a started job (tests).
    private volatile bool _waitSpinning;

    internal bool IsWaitSpinning => _waitSpinning;

    // Whether the job settled within the budget. Neither yields nor sleeps, and holds no lock.
    private bool SpinForStarted(Job job)
    {
        var microseconds = LiveSwitches.PrefetchWaitSpin.Value;
        if (microseconds == 0 || !job.Started)
        {
            return false;
        }

        var began = Stopwatch.GetTimestamp();
        var budget = microseconds * Stopwatch.Frequency / 1_000_000;
        long spun;
        _waitSpinning = true;
        do
        {
            for (var look = 0; look < WaitSpinLooks && job.State == 0; look++)
            {
                Thread.SpinWait(WaitSpinPause);
            }

            spun = Stopwatch.GetTimestamp() - began;
        }
        while (job.State == 0 && spun < budget && !Volatile.Read(ref _stopping));

        _waitSpinning = false;
        var ended = job.State != 0;
        Interlocked.Increment(ref ended ? ref _waitSpinEnded : ref _waitSpinFellThrough);
        Interlocked.Add(ref _waitSpinTicks, spun);
        return ended;
    }

    private string TakeWaitSpinReport() =>
        $"wait_spin=(ended={Interlocked.Exchange(ref _waitSpinEnded, 0)},fell_through={Interlocked.Exchange(ref _waitSpinFellThrough, 0)}," +
        $"us={Interlocked.Exchange(ref _waitSpinTicks, 0) * 1_000_000 / Stopwatch.Frequency})";
}
