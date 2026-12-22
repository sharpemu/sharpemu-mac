// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.HLE.GpuMemory;

/// <summary>
/// A bound on how long a CPU write announced on this thread may wait for the GPU, for a thread that answers the write
/// for another process (the GPU process's call threads). There are few of them and others need them too - the end of a
/// GPU worker bracket among them, without which nothing commits what the write waits for - so the wait returns when the
/// bound passes and notes that it was cut short; the guest's thread, which must not let the write land yet, asks again.
/// Without a scope a wait has no bound.
/// </summary>
public static class GuestWriteWait
{
    [ThreadStatic]
    private static long t_deadline;

    [ThreadStatic]
    private static bool t_cutShort;

    /// <summary>A wait under this scope ended before what it waited for: the write must be announced again.</summary>
    public static bool CutShort => t_cutShort;

    public static Scope Enter(int milliseconds)
    {
        var scope = new Scope(t_deadline, t_cutShort);
        // Never zero, which means no bound.
        t_deadline = Math.Max(1, Stopwatch.GetTimestamp() + (Stopwatch.Frequency * milliseconds / 1000));
        t_cutShort = false;
        return scope;
    }

    /// <summary>The next wait's length: the caller's, or what is left of the bound when that is less (at least 1 ms).</summary>
    public static int Limit(int milliseconds)
    {
        if (t_deadline == 0)
        {
            return milliseconds;
        }

        var remaining = (t_deadline - Stopwatch.GetTimestamp()) * 1000 / Stopwatch.Frequency;
        return (int)Math.Clamp(remaining, 1, Math.Max(1, milliseconds));
    }

    /// <summary>Whether the bound has passed; a wait that ends on it is noted (<see cref="CutShort"/>).</summary>
    public static bool EndsNow()
    {
        if (t_deadline == 0 || Stopwatch.GetTimestamp() < t_deadline)
        {
            return false;
        }

        t_cutShort = true;
        return true;
    }

    public readonly struct Scope : IDisposable
    {
        private readonly long _previousDeadline;
        private readonly bool _previousCutShort;

        internal Scope(long previousDeadline, bool previousCutShort)
        {
            _previousDeadline = previousDeadline;
            _previousCutShort = previousCutShort;
        }

        public void Dispose()
        {
            t_deadline = _previousDeadline;
            t_cutShort = _previousCutShort;
        }
    }
}
