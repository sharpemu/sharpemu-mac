// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.PerfAudit;

/// <summary>
/// What each thread of this process has used so far: CPU time, retired instructions and core cycles, by thread name
/// (PROC_PIDTHREADCOUNTS, which the kernel answers for a process' own threads). Instructions hold on a busy machine.
/// </summary>
internal static unsafe class ProcessThreads
{
    private const int ListThreadIds = 28;
    private const int ThreadInfo = 15;
    private const int ThreadCounts = 34;

    [DllImport("libSystem.dylib")]
    private static extern int proc_pidinfo(int pid, int flavor, ulong argument, void* buffer, int size);

    [DllImport("libSystem.dylib")]
    private static extern int mach_timebase_info(uint* info);

    public readonly record struct Use(double Milliseconds, double Instructions, double Cycles)
    {
        public static Use operator -(Use left, Use right) =>
            new(left.Milliseconds - right.Milliseconds, left.Instructions - right.Instructions, left.Cycles - right.Cycles);

        public static Use operator +(Use left, Use right) =>
            new(left.Milliseconds + right.Milliseconds, left.Instructions + right.Instructions, left.Cycles + right.Cycles);
    }

    /// <summary>By thread id, so that a thread which ends between two samples is seen to.</summary>
    public static Dictionary<ulong, (string Name, Use Use)> Sample()
    {
        var timebase = stackalloc uint[2];
        if (mach_timebase_info(timebase) != 0) throw new InvalidOperationException("mach_timebase_info failed.");
        var toMilliseconds = timebase[0] / (double)timebase[1] / 1e6;
        var pid = Environment.ProcessId;
        var ids = new ulong[1024];
        int bytes;
        fixed (ulong* at = ids) bytes = proc_pidinfo(pid, ListThreadIds, 0, at, ids.Length * sizeof(ulong));
        if (bytes <= 0) throw new InvalidOperationException("The kernel lists no threads for this process.");
        var result = new Dictionary<ulong, (string, Use)>();
        // proc_threadinfo: two times, eight ints, a name of 64 bytes. proc_threadcounts: a length, then per kind of core
        // instructions, cycles, user time, system time (mach units) and energy.
        var info = stackalloc byte[112];
        var counts = stackalloc ulong[1 + (5 * 4)];
        for (var index = 0; index < bytes / sizeof(ulong); index++)
        {
            var read = proc_pidinfo(pid, ThreadCounts, ids[index], counts, (1 + (5 * 4)) * sizeof(ulong));
            if (read <= 0) continue; // The thread ended since the list was made.
            var name = proc_pidinfo(pid, ThreadInfo, ids[index], info, 112) == 112
                ? Encoding.UTF8.GetString(MemoryMarshal.CreateReadOnlySpanFromNullTerminated(info + 48))
                : "";
            var use = default(Use);
            for (var kind = 0; kind < (ushort)counts[0]; kind++)
            {
                var at = counts + 1 + (kind * 5);
                use += new Use((at[2] + at[3]) * toMilliseconds, at[0], at[1]);
            }

            result[ids[index]] = (name, use);
        }

        return result;
    }
}
