// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Gives garbage and holes of the managed heap back to a Mac that is short of memory. The collector sees no shortage: its
/// full collections come once a minute or so, run in the background and move nothing. In a large game the GPU process held
/// 5 to 7 GB of heap for 2.4 GB in use, on a 24 GB Mac that compressed and swapped 1.6 GB a second for it. A compacting
/// collection stops every managed thread for as long as it takes (0.1 to 0.5 s), so one runs only while macOS reports
/// pressure and the heap has grown enough since the last one, and it waits for a moment when the frame stands still for a
/// compile anyway; after <see cref="Patience"/> without one it runs all the same.
/// SHARPEMU_HEAP_RELIEF=0 turns it off.
/// </summary>
internal sealed class ManagedHeapRelief
{
    /// <summary>How much the heap has to have grown, at least, and as a share of what the last compaction left.</summary>
    internal const long MinimumGrowth = 1L << 30;

    internal static readonly TimeSpan Between = TimeSpan.FromSeconds(30);
    internal static readonly TimeSpan Patience = TimeSpan.FromSeconds(60);

    /// <summary>A compile wait shorter than this is likely over before the collection is.</summary>
    internal static readonly TimeSpan StallBefore = TimeSpan.FromMilliseconds(100);

    public static ManagedHeapRelief Shared { get; } = new();

    private static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_HEAP_RELIEF") != "0";

    private readonly object _gate = new();
    private bool _started;
    private long _floor;
    private TimeSpan _last = TimeSpan.MinValue;
    private TimeSpan? _wantedSince;

    internal enum Step
    {
        /// <summary>Nothing to gain now.</summary>
        Rest,

        /// <summary>It pays, but the game is drawing: look again soon.</summary>
        Wait,

        Compact,
    }

    /// <summary>What to do at <paramref name="now"/> with this much committed heap and the frame waiting this long.</summary>
    internal Step Decide(TimeSpan now, long committedBytes, MetalMemoryPressure pressure, TimeSpan compileWait)
    {
        if (pressure < MetalMemoryPressure.Warn || committedBytes < _floor + Math.Max(MinimumGrowth, _floor / 2) ||
            (_last != TimeSpan.MinValue && now - _last < Between))
        {
            _wantedSince = null;
            return Step.Rest;
        }

        _wantedSince ??= now;
        return compileWait >= StallBefore || now - _wantedSince >= Patience ? Step.Compact : Step.Wait;
    }

    /// <summary>A compaction at <paramref name="now"/> left this much committed heap.</summary>
    internal void Compacted(TimeSpan now, long committedBytes)
    {
        _floor = committedBytes;
        _last = now;
        _wantedSince = null;
    }

    /// <summary>Starts looking after the heap; further calls do nothing.</summary>
    public void Start()
    {
        lock (_gate)
        {
            if (_started || !Enabled)
            {
                return;
            }

            _started = true;
        }

        new Thread(Run) { IsBackground = true, Name = "SharpEmu heap relief" }.Start();
    }

    /// <summary>Compacts a heap worth it at the end of a loading screen, whatever the pressure is.</summary>
    public void CompactBeforeTheGame()
    {
        // A smaller heap gives nothing worth the pause.
        if (Enabled && GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes >= MinimumGrowth / 2)
        {
            Compact("before the game goes on");
        }
    }

    private void Run()
    {
        SharpEmu.HLE.Host.HostThreadQualityOfService.TryApplyToCurrentThread(SharpEmu.HLE.Host.HostThreadQos.Utility);
        var pause = TimeSpan.FromSeconds(1);
        while (true)
        {
            Thread.Sleep(pause);
            Step step;
            var wait = SharpEmu.HLE.HostCompileStall.Shared.WaitingFor;
            lock (_gate)
            {
                step = Decide(Now, GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes, MetalHostMemory.ReadPressureLevel(), wait);
            }

            if (step == Step.Compact)
            {
                Compact(wait >= StallBefore ? "during a compile" : "during play");
            }

            pause = step == Step.Wait ? TimeSpan.FromMilliseconds(25) : TimeSpan.FromSeconds(1);
        }
    }

    private static TimeSpan Now => Stopwatch.GetElapsedTime(0);

    private void Compact(string when)
    {
        var started = Stopwatch.GetTimestamp();
        var before = GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes;
        GCSettings.LargeObjectHeapCompactionMode = GCLargeObjectHeapCompactionMode.CompactOnce;
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        var after = GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes;
        lock (_gate)
        {
            Compacted(Now, after);
        }

        Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"[GPU][INFO] Heap compacted {when}: committed_mb={before >> 20} -> {after >> 20} " +
            $"in_use_mb={GC.GetTotalMemory(false) >> 20} ms={Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0}"));
    }
}
