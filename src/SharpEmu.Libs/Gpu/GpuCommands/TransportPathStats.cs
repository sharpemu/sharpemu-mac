// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SharpEmu.Libs.Gpu.GpuCommands;

/// <summary>
/// The halves of the guest-submit-to-worker path that are not the transport: how long a command stream waits in the
/// command-stream queue before its first slice runs, how many slices each submission takes, and what the guest's
/// batched mapping calls (<c>sceKernelBatchMap</c>) carry and cost.
/// </summary>
/// <remarks>
/// Off unless <c>SHARPEMU_TRANSPORT_STATS=1</c>; <see cref="TakeSummary"/> is appended to the split's
/// <c>[TRANSPORT]</c> line (or printed by whoever calls it).
/// </remarks>
public static class TransportPathStats
{
    public static readonly bool Enabled =
        Environment.GetEnvironmentVariable("SHARPEMU_TRANSPORT_STATS") == "1";

    private const int Samples = 8192;
    private static readonly long[] QueueLatencyTicks = new long[Samples];
    private static long _queueLatencyCount;
    private static long _queueLatencyReported;

    /// <summary>Batch map entries by operation: 1 map direct, 2 unmap, 3 protect, 4 map flexible, 5 type protect; 0 other.</summary>
    private static readonly long[] BatchEntries = new long[6];
    private static readonly long[] BatchEntriesReported = new long[6];
    private static long _batchCalls;
    private static long _batchDirect;
    private static long _batchTicks;
    private static long _batchCallsReported;
    private static long _batchDirectReported;
    private static long _batchTicksReported;
    private static long _mappingChanges;
    private static long _mappingChangeTicks;
    private static long _mappingChangesReported;
    private static long _mappingChangeTicksReported;

    /// <summary>The first slice of a submission started <paramref name="ticks"/> after it was queued.</summary>
    public static void NoteFirstSlice(long ticks)
    {
        if (!Enabled)
        {
            return;
        }

        var index = Interlocked.Increment(ref _queueLatencyCount) - 1;
        QueueLatencyTicks[index & (Samples - 1)] = ticks;
    }

    private static long _streamIdles;
    private static long _streamIdleRunnable;
    private static long _streamIdleTicks;
    private static long _streamIdlesReported;
    private static long _streamIdleRunnableReported;
    private static long _streamIdleTicksReported;

    /// <summary>The command-stream thread slept for work (a context switch out and back); whether it woke to work.</summary>
    public static void NoteStreamIdle(long ticks, bool runnable)
    {
        _streamIdles++;
        _streamIdleTicks += ticks;
        if (runnable)
        {
            _streamIdleRunnable++;
        }
    }

    /// <summary>Timed pieces of a mapping change, for the breakdown of a slow one.</summary>
    public enum MappingPhase
    {
        /// <summary>The change itself, inside the GPU worker's park (the bracket's begin and end calls excluded).</summary>
        ChangeBody,

        /// <summary>An unmap telling the GPU side (GuestGpuMemoryHook.NoteUnmapped).</summary>
        UnmapGpuNotify,

        /// <summary>An unmap's host view removal (IGuestBackedSpace.TryUnmapBacked).</summary>
        UnmapBacking,

        /// <summary>One batch entry that maps direct memory.</summary>
        MapDirectEntry,

        /// <summary>One batch entry that unmaps.</summary>
        UnmapEntry,
    }

    private static readonly long[] PhaseCounts = new long[5];
    private static readonly long[] PhaseTicks = new long[5];
    private static readonly long[] PhaseCountsReported = new long[5];
    private static readonly long[] PhaseTicksReported = new long[5];

    public static void NotePhase(MappingPhase phase, long ticks)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref PhaseCounts[(int)phase]);
            Interlocked.Add(ref PhaseTicks[(int)phase], ticks);
        }
    }

    /// <summary>One batch-map call with its entries' operations, whether it ran on the guest thread, and its time.</summary>
    public static void NoteBatchMap(ReadOnlySpan<int> operations, bool direct, long ticks)
    {
        if (!Enabled)
        {
            return;
        }

        Interlocked.Increment(ref _batchCalls);
        if (direct)
        {
            Interlocked.Increment(ref _batchDirect);
        }

        Interlocked.Add(ref _batchTicks, ticks);
        foreach (var operation in operations)
        {
            // The guest's operation codes start at 0 (map direct); slot 0 counts anything else.
            Interlocked.Increment(ref BatchEntries[(uint)operation < (uint)(BatchEntries.Length - 1) ? operation + 1 : 0]);
        }
    }

    /// <summary>A mapping change that went through the GPU worker (a bracket in the split) and its time.</summary>
    public static void NoteMappingChange(long ticks)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref _mappingChanges);
            Interlocked.Add(ref _mappingChangeTicks, ticks);
        }
    }

    private static long Take(ref long total, ref long reported)
    {
        var now = Interlocked.Read(ref total);
        var delta = now - reported;
        reported = now;
        return delta;
    }

    /// <summary>The counters since the last call, as text; empty when nothing happened.</summary>
    public static string TakeSummary()
    {
        var c = CultureInfo.InvariantCulture;
        var text = new StringBuilder();
        var count = Interlocked.Read(ref _queueLatencyCount);
        var fresh = (int)Math.Min(count - _queueLatencyReported, Samples);
        _queueLatencyReported = count;
        if (fresh > 0)
        {
            var samples = new long[fresh];
            for (var i = 0; i < fresh; i++)
            {
                samples[i] = QueueLatencyTicks[(count - 1 - i) & (Samples - 1)];
            }

            Array.Sort(samples);
            double Us(long ticks) => ticks * 1e6 / Stopwatch.Frequency;
            text.Append(c,
                $"queue_to_first_slice_us=[n={fresh} p50={Us(samples[fresh / 2]):F1} p90={Us(samples[fresh * 9 / 10]):F1} p99={Us(samples[fresh * 99 / 100]):F1} max={Us(samples[^1]):F0}]");
        }

        var idles = Take(ref _streamIdles, ref _streamIdlesReported);
        if (idles != 0)
        {
            var runnable = Take(ref _streamIdleRunnable, ref _streamIdleRunnableReported);
            var ticks = Take(ref _streamIdleTicks, ref _streamIdleTicksReported);
            text.Append(c, $" stream_sleeps=[n={idles} to_work={runnable} ms={ticks * 1e3 / Stopwatch.Frequency:F0}]");
        }

        var calls = Take(ref _batchCalls, ref _batchCallsReported);
        if (calls != 0)
        {
            var direct = Take(ref _batchDirect, ref _batchDirectReported);
            var ticks = Take(ref _batchTicks, ref _batchTicksReported);
            text.Append(c, $" batch_map=[calls={calls} direct={direct} ms={ticks * 1e3 / Stopwatch.Frequency:F1} ops=");
            string[] names = ["other", "map_direct", "unmap", "protect", "map_flexible", "type_protect"];
            for (var op = 0; op < BatchEntries.Length; op++)
            {
                var entries = Take(ref BatchEntries[op], ref BatchEntriesReported[op]);
                if (entries != 0)
                {
                    text.Append(c, $"{names[op]}:{entries},");
                }
            }

            text.Append(']');
        }

        var changes = Take(ref _mappingChanges, ref _mappingChangesReported);
        if (changes != 0)
        {
            var ticks = Take(ref _mappingChangeTicks, ref _mappingChangeTicksReported);
            text.Append(c, $" worker_mapping_changes=[n={changes} ms={ticks * 1e3 / Stopwatch.Frequency:F1}]");
        }

        var phases = new StringBuilder();
        for (var phase = 0; phase < PhaseCounts.Length; phase++)
        {
            var phaseCount = Take(ref PhaseCounts[phase], ref PhaseCountsReported[phase]);
            var phaseTicks = Take(ref PhaseTicks[phase], ref PhaseTicksReported[phase]);
            if (phaseCount != 0)
            {
                phases.Append(c, $"{(MappingPhase)phase}:{phaseCount}/{phaseTicks * 1e3 / Stopwatch.Frequency:F1}ms,");
            }
        }

        if (phases.Length != 0)
        {
            text.Append(" mapping_phases=[").Append(phases).Append(']');
        }

        return text.ToString().Trim();
    }
}
