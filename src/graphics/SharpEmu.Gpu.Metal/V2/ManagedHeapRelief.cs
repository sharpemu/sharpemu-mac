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
/// A frame that has stood still for <see cref="LongStall"/> mostly stands for another second, so a compaction in it needs
/// less of a reason: a heap <see cref="Slack"/> above what is live. What the background collections free stays committed as
/// holes, 0.6 to 1.2 GB in an open-world title, and growth alone asked for a compaction once or twice in ten minutes.
/// SHARPEMU_HEAP_RELIEF_STALLS=0 turns this part off.
/// </para>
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

    /// <summary>
    /// A frame that has waited this long is likely to wait for longer than the collection takes: 20 such frames in five
    /// recorded runs of an open-world title took 1.7 s in the median (0.8 to 5.4 s), a compaction 0.4 s, seldom over 1.2 s.
    /// </summary>
    internal static readonly TimeSpan LongStall = TimeSpan.FromMilliseconds(700);

    /// <summary>
    /// How far above the live heap the committed one has to be for a compaction in a long stall. Not all of it comes back: each
    /// heap keeps its gen0 and gen1 budgets committed. In 69 recorded compactions 0.6 GB stayed above the live heap in the median.
    /// </summary>
    internal const long Slack = 1L << 30;

    /// <summary>And how far above what the last compaction left, so that slack a compaction cannot take does not ask again.</summary>
    internal const long SlackGrowth = 256L << 20;

    /// <summary>How much the heap in use has to have grown since the last full collection before a background one starts, at least.</summary>
    internal const long MinimumSweepGrowth = 512L << 20;

    /// <summary>One takes about a second of processor time for half a GB in use, so a heap that grows all the time gets one this seldom.</summary>
    internal static readonly TimeSpan BetweenSweeps = TimeSpan.FromSeconds(30);

    public static ManagedHeapRelief Shared { get; } = new();

    private static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_HEAP_RELIEF") != "0";

    private readonly object _gate = new();
    private bool _started;
    private long _floor;
    // The least committed since the last compaction, within Between of it: the collector hands the end of each heap back in
    // steps, 160 MB a second at most, after the collection has reported its figure (2,025 MB right after one, 1,599 MB some
    // seconds later). _floor stays at the first figure on purpose: a lower one would stop a game that draws more often.
    private long _settled;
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

    /// <summary>
    /// What to do at <paramref name="now"/> with this much committed heap, this much of it live after the last full collection
    /// (0: not known) and the frame waiting this long. A wait alone is no long stall: waits a few milliseconds apart count as
    /// one, so a game whose frames wait for the worker all the time has one that spans many frames. The last frame must be as
    /// long ago (<paramref name="sinceFrame"/>; null: none yet).
    /// </summary>
    internal Step Decide(TimeSpan now, long committedBytes, long liveBytes, MetalMemoryPressure pressure, TimeSpan compileWait,
        TimeSpan? sinceFrame = null, bool longStalls = true)
    {
        var recent = _last != TimeSpan.MinValue && now - _last < Between;
        if (recent)
        {
            _settled = Math.Min(_settled, committedBytes);
        }

        if (recent || pressure < MetalMemoryPressure.Warn)
        {
            _wantedSince = null;
            return Step.Rest;
        }

        if (committedBytes >= _floor + Math.Max(MinimumGrowth, _floor / 2))
        {
            _wantedSince ??= now;
            return compileWait >= StallBefore || now - _wantedSince >= Patience ? Step.Compact : Step.Wait;
        }

        _wantedSince = null;
        if (!longStalls || liveBytes <= 0 || committedBytes < liveBytes + Slack || committedBytes < _settled + SlackGrowth)
        {
            return Step.Rest;
        }

        return compileWait >= LongStall && (sinceFrame is not { } since || since >= LongStall) ? Step.Compact : Step.Wait;
    }

    private static long _lastFrame;

    /// <summary>The worker captured a frame the guest shows.</summary>
    internal static void FrameCaptured() => Volatile.Write(ref _lastFrame, Stopwatch.GetTimestamp());

    /// <summary>How long ago the last frame was captured; null before the first.</summary>
    internal static TimeSpan? SinceFrame => Volatile.Read(ref _lastFrame) is not 0 and var at ? Stopwatch.GetElapsedTime(at) : null;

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
        _settled = committedBytes;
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
                step = Decide(Now, GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes, InUseAfterFull, pressure, wait,
                    SinceFrame, LiveSwitches.HeapReliefStalls.Value != 0);
                if (step != Step.Compact && LiveSwitches.HeapSweep.Value != 0 && RunsInBackground)
                {
                    sweep = WantsSweep(Now, InUseNow, InUseAfterFull, pressure);
                }
            }

            if (step == Step.Compact)
            {
                Compact(wait >= LongStall && !(SinceFrame < LongStall) ? "during a long stall" : wait >= StallBefore ? "during a compile" : "during play");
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
