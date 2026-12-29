// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;

namespace SharpEmu.Libs.VideoOut;

/// <summary>One reading of a process: CPU time used since it started, and its memory footprint.</summary>
internal readonly record struct ProcessUsage(double CpuSeconds, ulong FootprintBytes);

/// <summary>
/// CPU and memory of the emulator over one sample window.
/// </summary>
/// <remarks>
/// CPU convention: the percentage is the share of the machine's total capacity, that is
/// CPU-seconds used / wall seconds / logical cores. 100% means every core was busy for the whole
/// window, so one core spinning on a 10-core machine reads 10%. Memory is the process's physical
/// footprint (the figure Activity Monitor shows). Unavailable values are NaN (CPU) or null (memory).
/// </remarks>
internal readonly record struct ResourceSample(double CpuPercent, ulong? FootprintBytes);

/// <summary>
/// Samples this process and turns CPU-time deltas into machine-capacity percentages. The reading is
/// injected so the math is testable.
/// </summary>
internal sealed class OverlayResourceSampler
{
    /// <summary>What the process memory figure is on this OS, for its label.</summary>
    public static string FootprintKind =>
        OperatingSystem.IsMacOS() ? "footprint" : OperatingSystem.IsLinux() ? "RSS" : OperatingSystem.IsWindows() ? "commit" : "private";

    private readonly int _logicalCores;
    private readonly Func<ProcessUsage?> _read;
    private double _cpuBaseline;

    public OverlayResourceSampler(int logicalCores, Func<ProcessUsage?> read)
    {
        _logicalCores = Math.Max(1, logicalCores);
        _read = read;
        _cpuBaseline = _read()?.CpuSeconds ?? double.NaN;
    }

    /// <summary>Machine-capacity percent (0 to 100) for CPU-seconds used over wall seconds on a given core count.</summary>
    public static double CpuPercentOfMachine(double cpuSecondsDelta, double wallSeconds, int logicalCores) =>
        wallSeconds > 0 && cpuSecondsDelta >= 0
            ? Math.Min(100.0, cpuSecondsDelta / wallSeconds / Math.Max(1, logicalCores) * 100.0)
            : 0.0;

    /// <summary>The usage since the previous call (or construction).</summary>
    public ResourceSample Sample(double wallSeconds)
    {
        if (_read() is not { } reading)
        {
            return new ResourceSample(double.NaN, null);
        }

        var previous = _cpuBaseline;
        _cpuBaseline = reading.CpuSeconds;
        var percent = double.IsNaN(previous) ? double.NaN : CpuPercentOfMachine(reading.CpuSeconds - previous, wallSeconds, _logicalCores);
        return new ResourceSample(percent, reading.FootprintBytes);
    }

    /// <summary>Creates a sampler that reads this process.</summary>
    public static OverlayResourceSampler CreateForCurrentProcess() =>
        new(Environment.ProcessorCount, static () => ProcessUsageReader.TryRead(Environment.ProcessId));
}

/// <summary>Reads a process's CPU time and physical footprint from the operating system.</summary>
internal static class ProcessUsageReader
{
    public static ProcessUsage? TryRead(int processId) =>
        OperatingSystem.IsMacOS() ? ReadMac(processId) : ReadGeneric(processId);

    // proc_pid_rusage(RUSAGE_INFO_V4): CPU times in mach absolute-time ticks and ri_phys_footprint
    // (the footprint Activity Monitor shows).
    private static ProcessUsage? ReadMac(int processId)
    {
        // rusage_info_v4: ri_uuid[16], then ri_user_time at word 2, ri_system_time at 3, and
        // ri_phys_footprint at 9; 64 words is more than the whole structure.
        const int RusageInfoV4 = 4;
        const int UserTimeWord = 2;
        const int SystemTimeWord = 3;
        const int PhysFootprintWord = 9;
        var buffer = new ulong[64];
        try
        {
            if (proc_pid_rusage(processId, RusageInfoV4, ref buffer[0]) != 0)
            {
                return null;
            }
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }

        var ticks = buffer[UserTimeWord] + buffer[SystemTimeWord];
        return new ProcessUsage(MachClock.TicksToSeconds(ticks), buffer[PhysFootprintWord]);
    }

    private static ProcessUsage? ReadGeneric(int processId)
    {
        try
        {
            if (processId == Environment.ProcessId)
            {
                var cpu = Environment.CpuUsage;
                using var self = Process.GetCurrentProcess();
                return new ProcessUsage((cpu.UserTime + cpu.PrivilegedTime).TotalSeconds, Footprint(self));
            }

            using var process = Process.GetProcessById(processId);
            return new ProcessUsage(process.TotalProcessorTime.TotalSeconds, Footprint(process));
        }
        catch (Exception exception) when (exception is ArgumentException or InvalidOperationException
            or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            return null;
        }
    }

    // Linux: resident set (VmRSS) - PrivateMemorySize64 there is VmData, address space rather than
    // memory in use. Windows: private bytes (commit), Task Manager's "Commit size".
    private static ulong Footprint(Process process) =>
        (ulong)(OperatingSystem.IsLinux() ? process.WorkingSet64 : process.PrivateMemorySize64);

    [DllImport("libSystem.B.dylib")]
    private static extern int proc_pid_rusage(int pid, int flavor, ref ulong buffer);
}

/// <summary>The host's monotonic clock in seconds: mach_absolute_time, the clock CACurrentMediaTime and Metal's GPUStartTime/GPUEndTime run on.</summary>
internal static class MachClock
{
    private static double _secondsPerTick;

    public static double Seconds() =>
        OperatingSystem.IsMacOS() ? TicksToSeconds(mach_absolute_time()) : Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

    public static double TicksToSeconds(ulong ticks)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return ticks / (double)Stopwatch.Frequency;
        }

        var scale = _secondsPerTick;
        if (scale == 0)
        {
            _ = mach_timebase_info(out var timebase);
            scale = timebase.Denominator == 0 ? 1e-9 : timebase.Numerator / (double)timebase.Denominator * 1e-9;
            _secondsPerTick = scale;
        }

        return ticks * scale;
    }

    [DllImport("libSystem.B.dylib")]
    private static extern ulong mach_absolute_time();

    [DllImport("libSystem.B.dylib")]
    private static extern int mach_timebase_info(out TimebaseInfo info);

    [StructLayout(LayoutKind.Sequential)]
    private struct TimebaseInfo
    {
        public uint Numerator;
        public uint Denominator;
    }
}
