// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

/// <summary>
/// SHARPEMU_PARK_BENCH=1: how long an item posted to a parked consumer waits before it runs, by the gap since the
/// consumer ran out of work, with no spin before the park and with a bounded one (DeferredCommandThread.ParkConsumer),
/// and the consumer's CPU time per item. Prints a table; asserts nothing about speed.
/// </summary>
public sealed class ConsumerParkBenchTests(ITestOutputHelper output)
{
    [Fact]
    public void WakeLatencyBySpin()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_PARK_BENCH") != "1")
        {
            output.WriteLine("SHARPEMU_PARK_BENCH=1 runs the park bench.");
            return;
        }

        var culture = CultureInfo.InvariantCulture;
        output.WriteLine("gap_us spin_us items p50_us p90_us p99_us consumer_cpu_us_per_item spin_hits");
        foreach (var gapMicroseconds in new[] { 5, 20, 50, 200, 2000 })
        {
            foreach (var spinMicroseconds in new[] { 0, 10, 20, 50 })
            {
                var (p50, p90, p99, cpu, hits, items) = Run(gapMicroseconds, spinMicroseconds, gapMicroseconds >= 2000 ? 400 : 3000);
                output.WriteLine(string.Create(culture,
                    $"{gapMicroseconds} {spinMicroseconds} {items} {p50:F1} {p90:F1} {p99:F1} {cpu:F1} {hits}"));
            }
        }
    }

    private static (double P50, double P90, double P99, double CpuPerItem, long SpinHits, int Items) Run(int gapMicroseconds, int spinMicroseconds, int items)
    {
        var host = new RecordingCommandStreamHost();
        var queue = new CommandStreamQueue(host);
        using var wake = new AutoResetEvent(false);
        var producer = new DeferredCommandThread(queue, host.Memory, _ => { }, null, () => wake.Set(), false);
        var spinTicks = spinMicroseconds * Stopwatch.Frequency / 1_000_000L;
        var latencies = new long[items];
        long postedAt = 0;
        var ran = 0;
        var stop = 0;
        var consumerCpu = TimeSpan.Zero;
        var consumer = new Thread(() =>
        {
            var started = GetThreadCpu();
            while (Volatile.Read(ref stop) == 0)
            {
                GcSafePoint.Poll();
                if (producer.RunBatch(long.MaxValue, 64, () => { }) == 0)
                {
                    _ = producer.ParkConsumer(wake, 100, spinTicks);
                }
            }

            consumerCpu = GetThreadCpu() - started;
        }) { IsBackground = true };
        consumer.Start();
        for (var index = 0; index < items; index++)
        {
            // The consumer has run the last item and gone looking for work: wait out the gap, then post.
            var gapEnd = Stopwatch.GetTimestamp() + gapMicroseconds * Stopwatch.Frequency / 1_000_000L;
            while (Stopwatch.GetTimestamp() < gapEnd)
            {
                Thread.SpinWait(8);
            }

            var slot = index;
            Volatile.Write(ref postedAt, Stopwatch.GetTimestamp());
            producer.Post(() =>
            {
                latencies[slot] = Stopwatch.GetTimestamp() - Volatile.Read(ref postedAt);
                Volatile.Write(ref ran, slot + 1);
            });
            var spinner = new SpinWait();
            while (Volatile.Read(ref ran) <= index)
            {
                spinner.SpinOnce(sleep1Threshold: -1);
            }
        }

        Volatile.Write(ref stop, 1);
        wake.Set();
        consumer.Join();
        var (_, hits, _) = producer.TakeParkCounters();
        Array.Sort(latencies);
        double Us(long ticks) => ticks * 1_000_000.0 / Stopwatch.Frequency;
        return (Us(latencies[items / 2]), Us(latencies[items * 9 / 10]), Us(latencies[items * 99 / 100]),
            consumerCpu.TotalMicroseconds / items, hits, items);
    }

    // The calling thread's CPU time (getrusage RUSAGE_THREAD is Linux-only; on macOS the process's user+system time
    // is close enough here, the producer spinning in between being the same in every arm).
    private static TimeSpan GetThreadCpu() => Process.GetCurrentProcess().TotalProcessorTime;
}
