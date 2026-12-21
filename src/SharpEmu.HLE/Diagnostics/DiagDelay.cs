// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SharpEmu.HLE.Diagnostics;

/// <summary>The delay probe's sites (<see cref="DiagDelay"/>).</summary>
public enum DelaySite
{
    /// <summary>GPU worker, per draw (RenderExecutor's draw cores; was SHARPEMU_DEBUG_DRAW_DELAY_US).</summary>
    WorkerDraw,
    /// <summary>GPU worker, per compute dispatch (RenderExecutor.Dispatch).</summary>
    WorkerDispatch,
    /// <summary>GPU worker, per command-thread item that is not a draw (DeferredCommandThread.Execute).</summary>
    WorkerItem,
    /// <summary>GPU worker, once per frame (a flip published).</summary>
    WorkerFrame,
    /// <summary>Command thread (PM4 walker), per command-stream slice it interprets (DeferredCommandThread.Run).</summary>
    Pm4,
    /// <summary>Program prefetch resolver threads, per job (ParallelProgramPrefetch.Resolve).</summary>
    ResolverJob,
    /// <summary>Guest thread, per graphics submission (sceAgcDriverSubmitDcb / SubmitMultiDcbs), before its locks.</summary>
    GuestSubmit,
    /// <summary>Presenter thread, per newly presented guest frame (MetalV2Presenter.PresentFrame).</summary>
    Present,
    /// <summary>
    /// Negative control: a thread of its own that does no frame work spins this long once per worker frame, so the
    /// cost of spinning a core on a power-limited chip can be subtracted from a site's slope.
    /// </summary>
    Idle,
    Count,
}

/// <summary>
/// The causal delay probe: SHARPEMU_DIAG_DELAY=&lt;site&gt;:&lt;microseconds&gt;[,...] busy-waits (a spin, not a sleep:
/// a sleep yields the core and measures the scheduler) that long per item at each named site. How much the frame
/// time grows per millisecond of delay per frame says whether the site is on the frame's critical path. Each site's
/// value is a live switch (delay.&lt;site&gt;, <see cref="LiveSwitches.Delays"/>), so a schedule can step it.
/// A site is armed when SHARPEMU_DIAG_DELAY names it, when SHARPEMU_LIVE_AB names delay.&lt;site&gt;, or when a live
/// command file is configured; an unarmed site costs one static readonly bool test (folded by the JIT).
/// </summary>
public static class DiagDelay
{
    public const string Variable = "SHARPEMU_DIAG_DELAY";

    /// <summary>The draw delay of before, kept as an alias of worker_draw.</summary>
    public const string DrawDelayAlias = "SHARPEMU_DEBUG_DRAW_DELAY_US";

    /// <summary>Most a delay may be: 100 ms.</summary>
    public const int MaxNanoseconds = 100_000_000;

    private static readonly string[] Names =
        ["worker_draw", "worker_dispatch", "worker_item", "worker_frame", "pm4", "resolver_job", "guest_submit", "present", "idle"];

    private static readonly int[] Configured = new int[(int)DelaySite.Count];
    private static readonly bool[] ArmedSites = new bool[(int)DelaySite.Count];
    private static readonly long[] Hits = new long[(int)DelaySite.Count * 8];
    private static readonly object ReportGate = new();
    private static readonly AutoResetEvent IdleSignal = new(false);
    private static Thread? _idleThread;

    /// <summary>Why SHARPEMU_DIAG_DELAY (or the alias) was refused, reported as a fatal by <see cref="LiveAb.Start"/>.</summary>
    public static readonly string? ConfigurationError = Configure(
        Environment.GetEnvironmentVariable(Variable), Environment.GetEnvironmentVariable(DrawDelayAlias),
        Environment.GetEnvironmentVariable(LiveAb.ScheduleVariable), Environment.GetEnvironmentVariable(LiveAb.ControlVariable),
        AppContext.TryGetSwitch(LiveAb.TestingSwitch, out var testing) && testing, Configured, ArmedSites);

    public static readonly bool WorkerDraw = ArmedSites[(int)DelaySite.WorkerDraw];
    public static readonly bool WorkerDispatch = ArmedSites[(int)DelaySite.WorkerDispatch];
    public static readonly bool WorkerItem = ArmedSites[(int)DelaySite.WorkerItem];
    public static readonly bool WorkerFrame = ArmedSites[(int)DelaySite.WorkerFrame];
    public static readonly bool Pm4 = ArmedSites[(int)DelaySite.Pm4];
    public static readonly bool ResolverJob = ArmedSites[(int)DelaySite.ResolverJob];
    public static readonly bool GuestSubmit = ArmedSites[(int)DelaySite.GuestSubmit];
    public static readonly bool Present = ArmedSites[(int)DelaySite.Present];
    public static readonly bool Idle = ArmedSites[(int)DelaySite.Idle];

    /// <summary>Whether any site is armed (the periodic lines print the counts only then).</summary>
    public static readonly bool Any = ArmedSites.Any(armed => armed);

    public static string SiteName(DelaySite site) => Names[(int)site];

    public static bool TryParseSite(string text, out DelaySite site)
    {
        var index = Array.IndexOf(Names, text.Trim());
        site = (DelaySite)Math.Max(index, 0);
        return index >= 0;
    }

    /// <summary>The value at start: SHARPEMU_DIAG_DELAY's, or the alias's for worker_draw.</summary>
    public static int InitialNanoseconds(DelaySite site) => Configured[(int)site];

    public static bool IsArmed(DelaySite site) => ArmedSites[(int)site];

    /// <summary>Microseconds as text (fractions allowed, 0 to 100000) to nanoseconds.</summary>
    public static bool TryParseMicroseconds(string text, out int nanoseconds)
    {
        nanoseconds = 0;
        if (!double.TryParse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var microseconds) ||
            double.IsNaN(microseconds) || microseconds < 0 || microseconds * 1000 > MaxNanoseconds)
        {
            return false;
        }

        nanoseconds = (int)Math.Round(microseconds * 1000);
        return true;
    }

    public static string FormatMicroseconds(int nanoseconds) =>
        (nanoseconds / 1000.0).ToString("0.###", CultureInfo.InvariantCulture);

    /// <summary>
    /// The site's delay: a spin of the live value, counted. Callers test the site's armed flag first, so an unarmed
    /// site costs nothing more.
    /// </summary>
    public static void Hit(DelaySite site)
    {
        var nanoseconds = LiveSwitches.Delays[(int)site].Value;
        if (nanoseconds <= 0)
        {
            return;
        }

        Spin(nanoseconds);
        // One cache line per site: resolver threads count the same site at once.
        Interlocked.Increment(ref Hits[(int)site * 8]);
    }

    /// <summary>Delays applied at <paramref name="site"/> since the start.</summary>
    public static long Count(DelaySite site) => Interlocked.Read(ref Hits[(int)site * 8]);

    /// <summary>Every site's count since the start.</summary>
    public static long[] Counts()
    {
        var counts = new long[(int)DelaySite.Count];
        for (var site = 0; site < counts.Length; site++)
        {
            counts[site] = Count((DelaySite)site);
        }

        return counts;
    }

    /// <summary>A report position for <see cref="FormatCounters"/>, one per periodic line.</summary>
    public static long[] NewReport() => new long[(int)DelaySite.Count];

    /// <summary>
    /// For a periodic counter line: <c>diag_delay=[site:count@us,...] </c> with the delays applied since that line's last
    /// report (<paramref name="reported"/>, from <see cref="NewReport"/>), for the armed sites; empty when none is armed.
    /// </summary>
    public static string FormatCounters(long[] reported)
    {
        if (!Any)
        {
            return string.Empty;
        }

        var text = new StringBuilder("diag_delay=[");
        lock (ReportGate)
        {
            var first = true;
            for (var site = 0; site < (int)DelaySite.Count; site++)
            {
                if (!ArmedSites[site])
                {
                    continue;
                }

                var count = Count((DelaySite)site);
                text.Append(first ? "" : ",").Append(Names[site]).Append(':').Append(count - reported[site]).Append('@')
                    .Append(FormatMicroseconds(LiveSwitches.Delays[site].Value));
                reported[site] = count;
                first = false;
            }
        }

        return text.Append("] ").ToString();
    }

    /// <summary>The configuration line written once at start.</summary>
    public static string DescribeConfiguration()
    {
        var parts = new List<string>();
        for (var site = 0; site < (int)DelaySite.Count; site++)
        {
            if (ArmedSites[site])
            {
                parts.Add($"{Names[site]}={FormatMicroseconds(LiveSwitches.Delays[site].Value)}us");
            }
        }

        return parts.Count == 0 ? "none" : string.Join(' ', parts);
    }

    /// <summary>A worker frame: wakes the negative-control thread when the idle site has a delay.</summary>
    internal static void NoteWorkerFrame()
    {
        if (!Idle || LiveSwitches.Delays[(int)DelaySite.Idle].Value <= 0)
        {
            return;
        }

        if (_idleThread is null)
        {
            lock (ReportGate)
            {
                if (_idleThread is null)
                {
                    var thread = new Thread(RunIdle) { IsBackground = true, Name = "SharpEmu diag delay idle" };
                    thread.Start();
                    _idleThread = thread;
                }
            }
        }

        IdleSignal.Set();
    }

    private static void RunIdle()
    {
        while (true)
        {
            IdleSignal.WaitOne();
            Hit(DelaySite.Idle);
        }
    }

    private static void Spin(int nanoseconds)
    {
        var until = Stopwatch.GetTimestamp() + nanoseconds * Stopwatch.Frequency / 1_000_000_000L;
        while (Stopwatch.GetTimestamp() < until)
        {
            Thread.SpinWait(4);
        }
    }

    // Arms and seeds the sites; returns the error for a value it refuses (reported at start, not thrown from here).
    internal static string? Configure(string? variable, string? alias, string? schedule, string? control, bool testing,
        int[] configured, bool[] armed)
    {
        string? error = null;
        if (!string.IsNullOrWhiteSpace(variable))
        {
            foreach (var item in variable.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                var colon = item.IndexOf(':');
                if (colon <= 0 || !TryParseSite(item[..colon], out var site))
                {
                    error ??= $"{Variable}: '{item}' does not name a site; sites: {string.Join(", ", Names)} (as <site>:<microseconds>).";
                    continue;
                }

                if (!TryParseMicroseconds(item[(colon + 1)..], out var nanoseconds))
                {
                    error ??= $"{Variable}: '{item}' is not a delay of 0 to 100000 microseconds.";
                    continue;
                }

                configured[(int)site] = nanoseconds;
                armed[(int)site] = true;
            }
        }

        if (!string.IsNullOrWhiteSpace(alias))
        {
            if (!TryParseMicroseconds(alias, out var nanoseconds))
            {
                error ??= $"{DrawDelayAlias}={alias} is not a delay of 0 to 100000 microseconds.";
            }
            else if (armed[(int)DelaySite.WorkerDraw] && configured[(int)DelaySite.WorkerDraw] != nanoseconds)
            {
                error ??= $"{DrawDelayAlias}={alias} disagrees with worker_draw in {Variable}; set one of them.";
            }
            else
            {
                configured[(int)DelaySite.WorkerDraw] = nanoseconds;
                armed[(int)DelaySite.WorkerDraw] = true;
            }
        }

        for (var site = 0; site < (int)DelaySite.Count; site++)
        {
            if (testing || !string.IsNullOrWhiteSpace(control) ||
                (schedule?.Contains("delay." + Names[site], StringComparison.Ordinal) ?? false))
            {
                armed[site] = true;
            }
        }

        return error;
    }
}
