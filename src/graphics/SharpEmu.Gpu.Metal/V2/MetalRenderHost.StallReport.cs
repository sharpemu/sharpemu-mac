// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.HLE;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What the render host tells the log about a wait that lasts: its whole state when the guest stall watchdog ends a run
/// (<see cref="ReportStall"/>), and each compile of the game's that took seconds (<see cref="NoteSlowCompile"/>), which
/// the periodic counters only add up, and only once the worker is back from it.
/// </summary>
internal sealed partial class MetalRenderHost
{
    /// <summary>A compile of the game's at least this long is named in the log.</summary>
    internal static readonly TimeSpan SlowCompile = TimeSpan.FromSeconds(2);

    /// <summary>
    /// Any thread but the worker and the command thread, either of which may hang. The lines that take no lock are written
    /// first: the last one needs the queue's lock, and a caller that gives up on it still has the others.
    /// </summary>
    internal void ReportStall()
    {
        foreach (var line in DescribeStall())
        {
            Console.Error.WriteLine($"[METAL-V2][STALL-REPORT] {line}");
        }
    }

    internal IEnumerable<string> DescribeStall()
    {
        var stream = _commandThread is { } thread ? thread.DescribeState() : "stream=[on the worker]";
        yield return $"worker: {stream} committed={CommittedSerial} " +
            $"signaled={MetalV2Native.SendValue64(_sharedEvent, SelSignaledValue)} failed={Interlocked.Read(ref _failedSubmissions)}";
        yield return $"compiles: {GuestGpuProgress.Shared.SampleLocal().Describe(Stopwatch.GetTimestamp())}; " +
            $"runtime={MetalCompileScheduler.Shared.RuntimePending} prewarm={MetalCompileScheduler.Shared.PrewarmInFlight} " +
            $"pipelines=[{_compiler?.DescribeInFlight() ?? "none"}]";
        yield return $"queues:{CommandStream.DescribeHeads()}";
    }

    private static void NoteSlowCompile(string what, ulong hash, long startedTicks)
    {
        var elapsed = Stopwatch.GetElapsedTime(startedTicks);
        if (elapsed >= SlowCompile)
        {
            Console.Error.WriteLine(FormatSlowCompile(what, hash, elapsed));
        }
    }

    internal static string FormatSlowCompile(string what, ulong hash, TimeSpan elapsed) =>
        $"[METAL-V2][COMPILE-SLOW] a {what} the game asked for took " +
        $"{elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture)} s: hash=0x{hash:X16}";
}
