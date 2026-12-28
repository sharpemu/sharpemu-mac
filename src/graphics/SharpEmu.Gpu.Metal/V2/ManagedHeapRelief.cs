// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Gives garbage and holes of the managed heap back to a Mac that is short of memory. The collector sees no shortage: its
/// full collections come once a minute or so, run in the background and move nothing. In a large game the process that rendered held
/// 5 to 7 GB of heap for 2.4 GB in use, on a 24 GB Mac that compressed and swapped 1.6 GB a second for it. A compacting
/// collection stops every managed thread for as long as it takes (0.1 to 0.5 s), so one runs only while macOS reports
/// pressure and the heap has grown enough since the last one, and it waits for a moment when the frame stands still for a
/// compile anyway; after <see cref="Patience"/> without one it runs all the same.
/// SHARPEMU_HEAP_RELIEF=0 turns it off.
/// <para>
/// So that it is seldom needed, a full collection in the background comes earlier than the runtime's own under pressure
/// (<see cref="WantsSweep"/>): that one waits until the heap is 1.8 times what the last one left, 10 GB for 5.5 GB. It stops
/// the threads for some milliseconds only and moves nothing, but what it frees is filled again before the heap grows on.
/// SHARPEMU_HEAP_SWEEP=0 leaves it to the runtime.
/// </para>
/// </summary>
internal sealed class ManagedHeapRelief
{
    /// <summary>How much the heap has to have grown, at least, and as a share of what the last compaction left.</summary>
    internal const long MinimumGrowth = 1L << 30;

    internal static readonly TimeSpan Between = TimeSpan.FromSeconds(30);
    internal static readonly TimeSpan Patience = TimeSpan.FromSeconds(60);

    /// <summary>A compile wait shorter than this is likely over before the collection is.</summary>
    internal static readonly TimeSpan StallBefore = TimeSpan.FromMilliseconds(100);

    /// <summary>How much the heap in use has to have grown since the last full collection before a background one starts, at least.</summary>
    internal const long MinimumSweepGrowth = 512L << 20;

    /// <summary>One takes about a second of processor time for half a GB in use, so a heap that grows all the time gets one this seldom.</summary>
    internal static readonly TimeSpan BetweenSweeps = TimeSpan.FromSeconds(30);

    public static ManagedHeapRelief Shared { get; } = new();

    private static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_HEAP_RELIEF") != "0";

    private readonly object _gate = new();
    private bool _started;
    private long _floor;
    private TimeSpan _last = TimeSpan.MinValue;
    private TimeSpan? _wantedSince;
    private TimeSpan _lastSweep = TimeSpan.MinValue;
    private static long _sweeps;

    /// <summary>Background collections started so far.</summary>
    internal static long Sweeps => Interlocked.Read(ref _sweeps);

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

    /// <summary>
    /// Whether to start a full collection in the background: under pressure, once the heap in use has grown by a quarter over
    /// what the last full collection left. Says yes at most once in <see cref="BetweenSweeps"/>.
    /// </summary>
    internal bool WantsSweep(TimeSpan now, long inUseBytes, long inUseAfterFullBytes, MetalMemoryPressure pressure)
    {
        if (pressure < MetalMemoryPressure.Warn || inUseBytes < inUseAfterFullBytes + Math.Max(MinimumSweepGrowth, inUseAfterFullBytes / 4) ||
            (_lastSweep != TimeSpan.MinValue && now - _lastSweep < BetweenSweeps))
        {
            return false;
        }

        _lastSweep = now;
        return true;
    }

    // The heap without its holes, as the last collection left it.
    private static long InUseNow => InUse(GC.GetGCMemoryInfo(GCKind.Any));

    /// <summary>The heap without its holes, as the last full collection left it; 0 before the first.</summary>
    internal static long InUseAfterFull
    {
        get
        {
            var background = GC.GetGCMemoryInfo(GCKind.Background);
            var blocking = GC.GetGCMemoryInfo(GCKind.FullBlocking);
            return InUse(background.Index > blocking.Index ? background : blocking);
        }
    }

    private static long InUse(GCMemoryInfo info) => info.HeapSizeBytes - info.FragmentedBytes;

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
            var sweep = false;
            var wait = SharpEmu.HLE.HostCompileStall.Shared.WaitingFor;
            var pressure = MetalHostMemory.ReadPressureLevel();
            lock (_gate)
            {
                step = Decide(Now, GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes, pressure, wait);
                if (step != Step.Compact && LiveSwitches.HeapSweep.Value != 0 && RunsInBackground)
                {
                    sweep = WantsSweep(Now, InUseNow, InUseAfterFull, pressure);
                }
            }

            if (step == Step.Compact)
            {
                Compact(wait >= StallBefore ? "during a compile" : "during play");
            }
            else if (sweep)
            {
                Interlocked.Increment(ref _sweeps);
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: false, compacting: false);
            }

            pause = step == Step.Wait ? TimeSpan.FromMilliseconds(25) : TimeSpan.FromSeconds(1);
        }
    }

    // Without concurrent collections (the emulator's own process on macOS) a "background" one would stop every thread.
    private static bool RunsInBackground => GCSettings.LatencyMode != GCLatencyMode.Batch;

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
