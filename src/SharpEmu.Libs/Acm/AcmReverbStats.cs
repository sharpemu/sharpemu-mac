// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;

namespace SharpEmu.Libs.Acm;

/// <summary>
/// SHARPEMU_ACM_STATS=1: one line every 10 s with what the convolution reverb cost in that window. Wall time is entry
/// to exit of the job (what the overlay's HLE rows count, minus host pacing); CPU time is the calling thread's own
/// (<see cref="ThreadCpuNanoseconds"/>), so wall above CPU is time the worker was runnable but not running. Also the
/// cache hits, the partitions mixed and skipped, and the floating-point control the job ran under.
/// </summary>
internal static class AcmReverbStats
{
    internal static readonly bool Enabled = string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_ACM_STATS"), "1", StringComparison.Ordinal);

    private const double WindowSeconds = 10;

    // macOS <mach/thread_info.h>: THREAD_BASIC_INFO and its size in natural_t (ints).
    private const int ThreadBasicInfo = 3;
    private const int ThreadBasicInfoCount = 10;

    private static long _windowStart = Stopwatch.GetTimestamp();
    private static long _fastCalls;
    private static long _referenceCalls;
    private static long _wallTicks;
    private static long _cpuNanoseconds;
    private static long _historyHits;
    private static long _historyMisses;
    private static long _filterHits;
    private static long _filterMisses;
    private static long _partitionsMixed;
    private static long _partitionsSkippedZero;
    private static long _silentInputs;
    private static long _contended;
    private static long _evicted;
    private static long _oversize;
    private static readonly ConcurrentThreadSet Threads = new();

    /// <summary>
    /// The calling thread's CPU time (user plus system) in nanoseconds, at microsecond resolution, or 0 off macOS.
    /// From thread_info(THREAD_BASIC_INFO), not CLOCK_THREAD_CPUTIME_ID: in an x86-64 process under Rosetta 2 that
    /// clock returns Mach absolute-time ticks (24 MHz on Apple silicon, 41.67 ns each) labelled as nanoseconds, so it
    /// read 1/41.67 of the real figure (macOS 27.2: 28.7 "ms" for a 1196 ms spin; native arm64 reads it right).
    /// </summary>
    internal static long ThreadCpuNanoseconds()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return 0;
        }

        Span<int> info = stackalloc int[ThreadBasicInfoCount];
        var count = (uint)ThreadBasicInfoCount;
        unsafe
        {
            fixed (int* pointer = info)
            {
                // pthread_mach_thread_np names the thread's port without taking a reference (nothing to deallocate).
                if (thread_info(pthread_mach_thread_np(pthread_self()), ThreadBasicInfo, pointer, ref count) != 0)
                {
                    return 0;
                }
            }
        }

        // time_value_t user_time, system_time: { int seconds; int microseconds; } each.
        var microseconds = ((long)info[0] + info[2]) * 1_000_000 + info[1] + info[3];
        return microseconds * 1000;
    }

    internal static void Call(bool fast, long startTicks, long startCpu)
    {
        var wall = Stopwatch.GetTimestamp() - startTicks;
        var cpu = ThreadCpuNanoseconds() - startCpu;
        Interlocked.Increment(ref fast ? ref _fastCalls : ref _referenceCalls);
        Interlocked.Add(ref _wallTicks, wall);
        Interlocked.Add(ref _cpuNanoseconds, cpu);
        Threads.Add(Environment.CurrentManagedThreadId);
        MaybeReport();
    }

    internal static void HistoryLookup(bool hit) => Count(ref hit ? ref _historyHits : ref _historyMisses);

    internal static void FilterLookup(bool hit) => Count(ref hit ? ref _filterHits : ref _filterMisses);

    internal static void Mixed() => Count(ref _partitionsMixed);

    internal static void SkippedZero(int partitions)
    {
        if (Enabled)
        {
            Interlocked.Add(ref _partitionsSkippedZero, partitions);
        }
    }

    internal static void SilentInput() => Count(ref _silentInputs);

    internal static void Contended() => Count(ref _contended);

    internal static void Evicted() => Count(ref _evicted);

    internal static void Oversize() => Count(ref _oversize);

    private static void Count(ref long counter)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref counter);
        }
    }

    private static void MaybeReport()
    {
        var start = Interlocked.Read(ref _windowStart);
        var now = Stopwatch.GetTimestamp();
        var seconds = (now - start) / (double)Stopwatch.Frequency;
        if (seconds < WindowSeconds || Interlocked.CompareExchange(ref _windowStart, now, start) != start)
        {
            return;
        }

        var fast = Interlocked.Exchange(ref _fastCalls, 0);
        var reference = Interlocked.Exchange(ref _referenceCalls, 0);
        var calls = Math.Max(1, fast + reference);
        var wallMs = Interlocked.Exchange(ref _wallTicks, 0) * 1000.0 / Stopwatch.Frequency;
        var cpuMs = Interlocked.Exchange(ref _cpuNanoseconds, 0) / 1e6;
        Console.Error.WriteLine(
            $"[LOADER][INFO] acm.reverb_stats window={seconds:F1}s calls={fast + reference} fast={fast} " +
            $"reference={reference} rate={(fast + reference) / seconds:F0}/s wall_ms_per_call={wallMs / calls:F3} " +
            $"cpu_ms_per_call={cpuMs / calls:F3} wall_cores={wallMs / 1000 / seconds:F3} " +
            $"cpu_cores={cpuMs / 1000 / seconds:F3} threads={Threads.TakeCount()} " +
            $"history_hit={Interlocked.Exchange(ref _historyHits, 0)} history_miss={Interlocked.Exchange(ref _historyMisses, 0)} " +
            $"filter_hit={Interlocked.Exchange(ref _filterHits, 0)} filter_miss={Interlocked.Exchange(ref _filterMisses, 0)} " +
            $"partitions_mixed={Interlocked.Exchange(ref _partitionsMixed, 0)} " +
            $"partitions_zero_skipped={Interlocked.Exchange(ref _partitionsSkippedZero, 0)} " +
            $"silent_inputs={Interlocked.Exchange(ref _silentInputs, 0)} contended={Interlocked.Exchange(ref _contended, 0)} " +
            $"evicted={Interlocked.Exchange(ref _evicted, 0)} oversize={Interlocked.Exchange(ref _oversize, 0)} " +
            $"cache_entries={AcmSpectrumCache.Shared.Count} cache_mb={AcmSpectrumCache.Shared.Bytes / 1048576.0:F1} " +
            $"cache_peak_mb={AcmSpectrumCache.Shared.PeakBytes / 1048576.0:F1} mxcsr={Mxcsr()}");
    }

    // The control register this guest worker runs the job under (x86-64 fenv_t: x87 control and status words, then
    // MXCSR at byte 4).
    private static string Mxcsr()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64 || !OperatingSystem.IsMacOS())
        {
            return "n/a";
        }

        Span<byte> environment = stackalloc byte[32];
        unsafe
        {
            fixed (byte* pointer = environment)
            {
                return fegetenv(pointer) == 0
                    ? $"0x{BitConverter.ToUInt32(environment[4..8]):X4}"
                    : "?";
            }
        }
    }

    [DllImport("libc")]
    private static extern IntPtr pthread_self();

    [DllImport("libc")]
    private static extern uint pthread_mach_thread_np(IntPtr thread);

    [DllImport("libc")]
    private static extern unsafe int thread_info(uint thread, int flavor, int* info, ref uint count);

    [DllImport("libc")]
    private static extern unsafe int fegetenv(byte* environment);

    private sealed class ConcurrentThreadSet
    {
        private readonly object _gate = new();
        private HashSet<int> _ids = [];

        internal void Add(int id)
        {
            lock (_gate)
            {
                _ids.Add(id);
            }
        }

        internal int TakeCount()
        {
            lock (_gate)
            {
                var count = _ids.Count;
                _ids = [];
                return count;
            }
        }
    }
}
