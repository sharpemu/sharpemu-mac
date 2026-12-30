// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.PerfAudit;

/// <summary>Retired instructions and core cycles of the calling thread: they hold on a busy machine, where wall time does not.</summary>
internal static unsafe class ThreadCounts
{
    [DllImport("libSystem.dylib")]
    private static extern int thread_selfcounts(int type, ulong* counts, nint bytes);

    public static (ulong Instructions, ulong Cycles) Now()
    {
        var counts = stackalloc ulong[2];
        return thread_selfcounts(1, counts, 16) == 0 ? (counts[0], counts[1]) : default;
    }
}
