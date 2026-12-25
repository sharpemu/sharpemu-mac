// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.HLE.Host;

namespace SharpEmu.Core.Diagnostics;

/// <summary>
/// Which guest threads use up a core: the share of one core each took between two readings, and for those at or above
/// <see cref="BusyShare"/> where they are. A busy thread that makes no import calls runs guest code only, which is what
/// a waiting loop without a kernel call looks like (and what plain work looks like: the share alone proves no wait).
/// </summary>
/// <remarks>
/// The CPU times come from the caller, who reads them without touching a thread's registers. Only a busy thread is
/// asked for its registers, through <see cref="IHostThreading.TryCaptureThreadRegisters"/>: a host that cannot read
/// them safely refuses (macOS: <c>thread_get_state</c> can freeze a process under Rosetta), and the report then says
/// so and names the thread's last recorded import call and its return address instead.
/// </remarks>
internal sealed class GuestThreadCpuCensus(GuestThreadCpuCensus.RegisterCapture capture)
{
    public const string EnvironmentVariable = "SHARPEMU_GUEST_CPU_CENSUS";
    public const double BusyShare = 0.4;

    private const int MaximumPeriodSeconds = 600;
    private const int ListedThreads = 8;

    public delegate bool RegisterCapture(uint hostThreadId, out HostCapturedRegisters registers);

    /// <param name="Imports">Import calls the dispatcher has counted for the thread, or -1 where it counts none.</param>
    public readonly record struct GuestThread(uint HostThreadId, string Name, long Imports, string? LastImport, ulong LastReturnAddress);

    public readonly record struct Row(GuestThread Thread, double Share, double ImportsPerSecond, ulong? Address);

    private readonly record struct Reading(long CpuNanoseconds, long Imports);

    private Dictionary<uint, Reading> _previous = [];
    private long _previousNanoseconds;

    /// <summary>The reporting period in seconds, or 0 when the census is off.</summary>
    public static int ParsePeriod(string? value) =>
        int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var seconds)
            ? Math.Min(seconds, MaximumPeriodSeconds)
            : 0;

    /// <summary>
    /// The threads seen in this reading and the one before, busiest first. A thread that is new, or whose host thread id
    /// was given to another thread in between, has no share yet.
    /// </summary>
    public IReadOnlyList<Row> Measure(long nowNanoseconds, IEnumerable<GuestThread> threads, IReadOnlyDictionary<uint, long> cpuNanoseconds)
    {
        var elapsed = nowNanoseconds - _previousNanoseconds;
        var current = new Dictionary<uint, Reading>();
        var rows = new List<Row>();
        foreach (var thread in threads)
        {
            if (!cpuNanoseconds.TryGetValue(thread.HostThreadId, out var cpu) ||
                !current.TryAdd(thread.HostThreadId, new Reading(cpu, thread.Imports)) ||
                elapsed <= 0 || !_previous.TryGetValue(thread.HostThreadId, out var before) || cpu < before.CpuNanoseconds)
            {
                continue;
            }

            var share = (double)(cpu - before.CpuNanoseconds) / elapsed;
            var imports = thread.Imports >= 0 && before.Imports >= 0 && thread.Imports >= before.Imports
                ? (thread.Imports - before.Imports) * 1e9 / elapsed
                : -1;
            ulong? address = share >= BusyShare && capture(thread.HostThreadId, out var registers) ? registers.Rip : null;
            rows.Add(new Row(thread, share, imports, address));
        }

        _previous = current;
        _previousNanoseconds = nowNanoseconds;
        rows.Sort(static (left, right) => right.Share.CompareTo(left.Share));
        return rows;
    }

    /// <summary>One summary line, then one line per busy thread.</summary>
    public static IEnumerable<string> Format(IReadOnlyList<Row> rows, double seconds, Func<ulong, string> describe)
    {
        var busy = rows.Count(static row => row.Share >= BusyShare);
        yield return string.Create(CultureInfo.InvariantCulture,
            $"[PERF][GUEST_CPU] seconds={seconds:F1} threads={rows.Count} cores={rows.Sum(static row => row.Share):F2} busy={busy} top=") +
            string.Join(',', rows.Take(ListedThreads).Select(static row =>
                string.Create(CultureInfo.InvariantCulture, $"'{row.Thread.Name}':{row.Share * 100:F0}%")));
        foreach (var row in rows.Take(busy))
        {
            yield return string.Create(CultureInfo.InvariantCulture,
                $"[PERF][GUEST_CPU] busy thread='{row.Thread.Name}' tid={row.Thread.HostThreadId} share={row.Share * 100:F0}% ") +
                (row.ImportsPerSecond < 0
                    ? "imports_per_s=uncounted "
                    : string.Create(CultureInfo.InvariantCulture, $"imports_per_s={row.ImportsPerSecond:F0} ")) +
                $"address={(row.Address is { } address ? describe(address) : "unavailable")} " +
                $"last_import={row.Thread.LastImport ?? "none"} " +
                $"last_return={(row.Thread.LastReturnAddress != 0 ? describe(row.Thread.LastReturnAddress) : "none")}";
        }
    }
}
