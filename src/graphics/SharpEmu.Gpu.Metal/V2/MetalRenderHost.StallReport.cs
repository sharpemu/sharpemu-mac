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
    /// Any thread but the worker and the command thread, either of which may hang. The lines come first that need no lock
    /// held across anything that can block: the last one needs the queue's lock, and a caller that gives up on it still
    /// has the others.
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
        // Failures as the completion handler counts them, since startup: the worker's own count follows only when it runs,
        // and starts again with every PERF line.
        yield return $"worker: {stream} committed={CommittedSerial} " +
            $"signaled={MetalV2Native.SendValue64(_sharedEvent, SelSignaledValue)} failed={_completions.FailedSubmissions}";
        foreach (var line in DescribeInFlight())
        {
            yield return line;
        }

        yield return $"compiles: {GuestGpuProgress.Shared.SampleLocal().Describe(Stopwatch.GetTimestamp())}; " +
            $"runtime={MetalCompileScheduler.Shared.RuntimePending} prewarm={MetalCompileScheduler.Shared.PrewarmInFlight} " +
            $"pipelines=[{_compiler?.DescribeInFlight() ?? "none"}]";
        yield return $"queues:{_commandStream?.DescribeHeads() ?? " none, the command stream has not been created"}";
    }

    // compute: a compute program's, for which the line always says what the static precompile did with it.
    private static void NoteSlowCompile(string what, ulong hash, long startedTicks, bool compute = false)
    {
        var elapsed = Stopwatch.GetElapsedTime(startedTicks);
        if (elapsed >= SlowCompile)
        {
            var state = MetalStaticPrecompile.StateOf(hash) ?? (compute ? "not_created" : null);
            Console.Error.WriteLine(FormatSlowCompile(what, hash, elapsed) + (state is null ? "" : $" precompile={state}"));
        }
    }

    internal static string FormatSlowCompile(string what, ulong hash, TimeSpan elapsed) =>
        $"[METAL-V2][COMPILE-SLOW] a {what} the game asked for took " +
        $"{elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture)} s: hash=0x{hash:X16}";
}
