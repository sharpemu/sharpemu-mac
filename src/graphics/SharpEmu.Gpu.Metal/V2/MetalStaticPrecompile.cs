// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using System.Text;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.ShaderCache;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Logging;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The static shader precompile: programs the game has not drawn or dispatched yet - those
/// it creates this session (sceAgcCreateShader, ShaderInventory) and those the scanner finds
/// in its files - translated under the draw states of recorded programs of the same pixel
/// signature (StaticShaderPlanner) and compiled into the title's binary archive as library
/// files (MetalBinaryArchive.StoreLibrary), which the runtime opens instead of running the
/// MSL front end. Nothing compiled is kept: each library is released once its file is
/// written, so the footprint is a few libraries in flight.
///
/// By default it runs behind the game: it starts once the guest is no longer held for its
/// first frame's programs, on <see cref="DefaultJobs"/> below-normal threads that give way
/// to the game's own compiles (MetalCompileScheduler), reads only the files that name
/// shaders and the executables, and stops after <see cref="DefaultBudget"/> new libraries a
/// start (of graphics programs <see cref="GuessBudget"/>) or when what the archive must keep fills
/// <see cref="ArchiveShare"/> of it, so what the game compiled itself is not evicted for guesses.
/// While the game's frames leave no room everything but the compute programs it created waits
/// (PrecompileHeadroom.IsShort). While the game renders next to
/// nothing (a loading screen, PrecompileHeadroom.IsIdle) the prewarm's thread count works on
/// the programs it creates, the largest first: a game creates an area's programs while it
/// loads it, and a large compute program compiled at its first dispatch stops a frame for
/// tens of seconds. The precompile modes (--precompile-only, hold complete) scan every file
/// and compile everything left, holding the guest, with the prewarm's thread count. A
/// finished graphics unit is listed in static-precompile-&lt;stamp&gt;.done and not translated
/// again under the same translators.
///
/// SHARPEMU_SHADER_CACHE=off turns it off (and the capture of created programs);
/// SHARPEMU_SHADER_PRECOMPILE_JOBS, SHARPEMU_SHADER_PRECOMPILE_BUDGET and
/// SHARPEMU_SHADER_SCAN=shaders|all|off tune it, and SHARPEMU_SHADER_PRECOMPILE_COMPUTE says
/// which compute programs it takes (<see cref="ComputePrograms"/>); SHARPEMU_SHADER_LEARN=on writes the
/// title's seed (user/shader_seeds/&lt;TITLE&gt;.seed) when the session ends.
/// </summary>
internal static class MetalStaticPrecompile
{
    internal const string CacheVariable = "SHARPEMU_SHADER_CACHE";
    internal const string LearnVariable = "SHARPEMU_SHADER_LEARN";
    internal const string JobsVariable = "SHARPEMU_SHADER_PRECOMPILE_JOBS";
    internal const string BudgetVariable = "SHARPEMU_SHADER_PRECOMPILE_BUDGET";
    internal const string ScanVariable = "SHARPEMU_SHADER_SCAN";
    internal const string ComputeVariable = "SHARPEMU_SHADER_PRECOMPILE_COMPUTE";

    /// <summary>Which compute programs the precompile takes.</summary>
    internal enum ComputePrograms
    {
        None,

        /// <summary>The large ones the game creates this session (<see cref="LargeCompute"/>).</summary>
        Created,

        /// <summary>Those of the title's files, too: more than a session dispatches, by far.</summary>
        All,
    }

    /// <summary>
    /// SHARPEMU_SHADER_PRECOMPILE_COMPUTE: the created ones unless 0 (none) or 1 (all). A compute a session dispatched is
    /// left to the compute prewarm list, which has its real specialization; the others get the one their first dispatch is
    /// expected to ask for (ShaderProgramCache.TryPredictSpecialization).
    /// </summary>
    internal static readonly ComputePrograms Computes = ComputesOf(Environment.GetEnvironmentVariable(ComputeVariable));

    internal static ComputePrograms ComputesOf(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "0" or "off" or "false" or "no" => ComputePrograms.None,
        "1" or "all" or "on" or "true" or "yes" => ComputePrograms.All,
        _ => ComputePrograms.Created,
    };

    /// <summary>
    /// The code size from which a created compute is taken. Of one title's recorded computes 82 % of those as large were
    /// predicted with the MSL their dispatch asked for and 52 % of the smaller ones (2026-12-26), which compile fast enough at
    /// their dispatch; 120 of the 129 that took seconds there were as large.
    /// </summary>
    internal const uint LargeCompute = 64 * 1024;

    /// <summary>Whether a compute the game creates is compiled ahead of its first dispatch.</summary>
    internal static bool TakesCreated(ComputePrograms computes, uint codeSize) =>
        computes == ComputePrograms.All || (computes == ComputePrograms.Created && codeSize >= LargeCompute);

    internal const int DefaultJobs = 2;

    /// <summary>
    /// New libraries a background start stores at most. A Demon's Souls library file with
    /// its binary slice averaged 151 KB (vertex) and 78 KB (pixel) over 399 derived programs
    /// (ShaderCompileBench mode=static), so this is some 300 MB of the archive's 1 GiB, and
    /// about 20 minutes of two below-normal threads (0.77 s a library on an M4).
    /// </summary>
    internal const int DefaultBudget = 3000;

    /// <summary>
    /// How many guesses at graphics programs a background start keeps ready, of <see cref="DefaultBudget"/>: as large a share as
    /// the title draws of what it creates (StaticShaderPlanner.DrawnShare). One that creates 3,500 pixel programs and has
    /// drawn 17 % of them kept two compiler processes busy for its first twenty minutes otherwise, every session anew. The
    /// share is that of now, so a first session starts with none and gets room for guesses as it draws. What counts is the
    /// likeliest guesses, not what had to be compiled for them: a session that finds them there already stores none.
    /// Counted by new libraries, every session of a known route compiled as many again for programs it never drew, half a
    /// gigabyte in a day.
    /// </summary>
    internal static int GuessBudget(double drawnShare) => (int)Math.Round(DefaultBudget * Math.Clamp(drawnShare, 0, 1));

    /// <summary>
    /// The share of the archive's budget that what it must keep (MetalBinaryArchive.KeptDiskBytes) and this session's guesses
    /// may fill. A trim leaves nine tenths and takes what this build has no use for and unused guesses first; the tenth
    /// between is for what the game compiles itself meanwhile.
    /// </summary>
    internal const double ArchiveShare = 0.8;

    // How old the measurement of KeptDiskBytes may be: it lists every file, and the game adds and uses some all the time.
    private const double KeptSeconds = 60;

    private const int MaxLoggedFailures = 8;
    internal const int MaxOtherDoneFiles = 3;
    private const int MaxStubVertices = 64;
    private const nuint PixelFormatDepth32Float = 252;
    private const nuint PixelFormatDepth32FloatStencil8 = 260;
    private const string StubEntryPoint = "sharpemu_static_vs";

    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelAlloc = MetalNative.Selector("alloc");
    private static readonly nint SelInit = MetalNative.Selector("init");
    private static readonly nint SelNewFunctionWithName = MetalNative.Selector("newFunctionWithName:");

    private static readonly object _gate = new();
    private static readonly StaticUnitQueue _units = new();
    private static readonly ConcurrentDictionary<ulong, byte> _done = new();
    // What became of the compute programs of this session, by code hash (StateOf).
    private static readonly ConcurrentDictionary<ulong, string> _computeStates = new();
    private static readonly ConcurrentDictionary<UInt128, byte> _inFlight = new();
    private static readonly ConcurrentDictionary<string, nint> _stubs = new(StringComparer.Ordinal);
    private static readonly ManualResetEventSlim _finished = new(false);
    private static StaticShaderPlanner? _planner;
    private static FileStream? _doneFile;
    private static MetalCompileThread[] _threads = [];
    private static bool _started;
    private static volatile bool _stopping;
    private static volatile bool _phase;
    private static readonly CancellationTokenSource _scanCancel = new();
    private static string _titleId = string.Empty;
    private static string _seedPath = string.Empty;
    private static long _keptBytes;
    private static long _keptTicks;
    private static int _budget;
    // SHARPEMU_SHADER_PRECOMPILE_BUDGET's number, or all when the guest is held; null follows what the title draws (GuessBudget).
    private static int? _askedBudget;
    // The guesses this session looked at, finished ones of earlier sessions among them: a pixel program under one draw state,
    // whichever of its geometry programs a unit has with it.
    private static readonly ConcurrentDictionary<(ulong Program, int State), byte> _guessed = new();
    private static int _guessedCount;
    // What the session drew for the first time (GraphicsPrewarmList.Added), until a worker has learned from it.
    private static readonly ConcurrentQueue<GraphicsPrewarmList.Item> _firstDrawn = new();
    private static GraphicsPrewarmList? _listened;
    private static int _learned;
    private static int _stored;
    private static long _storedBytes;

    // The libraries _storedBytes counts, which _keptBytes therefore leaves out.
    private static readonly ConcurrentDictionary<UInt128, byte> _storedKeys = new();
    private static int _present;
    private static int _computesStored;
    private static int _translated;
    private static int _underivable;
    private static int _failed;
    private static int _jobsDone;
    private const int YieldPollMs = 100;
    // Worker time the plan spent waiting for room, over all workers.
    private static long _yieldedMs;
    private static int _yieldReported;
    // Time the workers that only run in loading screens spent on units, over all of them.
    private static long _extraMs;
    // The workers run beside the game: the render host notes its frames in PrecompileHeadroom.
    private static volatile bool _measuresHeadroom;
    private static long _startedTicks;

    /// <summary>Whether the precompile (and the capture of created programs) runs: SHARPEMU_SHADER_CACHE, on unless off.</summary>
    public static bool Enabled { get; } = ShaderCacheSwitch(Environment.GetEnvironmentVariable(CacheVariable)) &&
        Environment.GetEnvironmentVariable("SHARPEMU_SHADER_PREWARM") != "0";

    /// <summary>Whether the session's end writes the title's seed: SHARPEMU_SHADER_LEARN, off unless on.</summary>
    public static bool Learn { get; } = ShaderCacheSwitch(Environment.GetEnvironmentVariable(LearnVariable), fallback: false);

    private static MetalShaderPrecompile Precompile => MetalShaderPrecompile.Current;

    /// <summary>The counters of this session's precompile, for the log and tests.</summary>
    public static (int Jobs, int Done, int Stored, long StoredBytes, int Present, int Underivable, int Failed) Counters =>
        (_units.Count, Volatile.Read(ref _jobsDone), Volatile.Read(ref _stored),
            Interlocked.Read(ref _storedBytes), Volatile.Read(ref _present), Volatile.Read(ref _underivable), Volatile.Read(ref _failed));

    internal static bool ShaderCacheSwitch(string? value, bool fallback = true) =>
        value?.Trim().ToLowerInvariant() switch
        {
            "1" or "on" or "true" or "yes" or "enabled" => true,
            "0" or "off" or "false" or "no" or "disabled" => false,
            _ => fallback,
        };

    /// <summary>
    /// Starts the precompile once per session, off the caller's thread; the shader prewarm
    /// calls it when it opens the title's lists. Nothing happens without a binary archive.
    /// </summary>
    public static void Start(nint device, string metalDirectory, string stamp, IGuestGpuBackend compiler)
    {
        if (!Enabled)
        {
            StaticShaderPlanner.DisableCapture();
            return;
        }

        lock (_gate)
        {
            if (_started)
            {
                return;
            }

            _started = true;
        }

        // Taken here: the list lets go of them once the prewarm has started (MetalShaderPrewarm.Start).
        _recordedItems = MetalShaderPrewarm.Graphics?.Loaded();
        if (!Precompile.HoldsForStatic)
        {
            Listen(MetalShaderPrewarm.Graphics);
        }

        // Utility unless the guest is held until it completes (MetalCompileThread).
        MetalCompileThread.Start(
            "SharpEmu static shader precompile",
            Precompile.HoldsForStatic ? HostThreadQos.UserInitiated : HostThreadQos.Utility,
            () =>
            {
                try
                {
                    Run(device, metalDirectory, stamp, compiler);
                }
                catch (Exception exception)
                {
                    Console.Error.WriteLine($"[LOADER][WARN] Shader precompile (static) stopped: {exception.Message}");
                    _finished.Set();
                }
                finally
                {
                    // A run that ended before it planned must not keep them, nor what no worker will learn from.
                    _recordedItems = null;
                    if (Volatile.Read(ref _threads).Length == 0)
                    {
                        Listen(null);
                    }
                }
            });
    }

    /// <summary>
    /// The precompile modes' last phase: waits for every unit, with the progress on the
    /// splash and in the log. Returns at once when the precompile is not running.
    /// </summary>
    public static void WaitForCompletion()
    {
        lock (_gate)
        {
            if (!_started)
            {
                return;
            }
        }

        // The plan is ready once the scan is done.
        while (!_finished.IsSet && !_units.Planned && !_stopping)
        {
            _finished.Wait(100);
        }

        var remaining = _units.PlanLeft;
        if (!_finished.IsSet)
        {
            MetalShaderPrewarm.Gate.SetTotal(remaining, MetalWarmupPhase.Static);
            MetalShaderPrewarm.Gate.SetRunning(true);
            Precompile.BeginPhase("static", remaining);
            _phase = true;
            _finished.Wait();
            _phase = false;
        }
    }

    /// <summary>A summary for the precompile's report.</summary>
    public static string Describe()
    {
        var (jobs, done, stored, bytes, present, underivable, failed) = Counters;
        var planner = Volatile.Read(ref _planner);
        return string.Create(CultureInfo.InvariantCulture,
            $"static_jobs={jobs} static_done={done} static_stored={stored} static_mb={bytes / 1048576.0:F1} " +
            $"static_present={present} static_underivable={underivable} static_failed={failed} " +
            $"static_yielded_s={Interlocked.Read(ref _yieldedMs) / 1000} static_created={_units.CreatedCount} " +
            $"static_created_left={_units.CreatedLeft} static_computes={Volatile.Read(ref _computesStored)} " +
            $"static_used={MetalBinaryArchive.Current?.StoredUsed ?? 0} " +
            $"static_used_earlier={MetalBinaryArchive.Current?.EarlierStoredUsed ?? 0} static_extra_s={Interlocked.Read(ref _extraMs) / 1000} " +
            $"static_learned={Volatile.Read(ref _learned)} static_states={planner?.States ?? 0} static_guessed={Volatile.Read(ref _guessedCount)} static_budget={GuessBudget(planner)} " +
            $"load={PrecompileHeadroom.Shared.Load:F2}");
    }

    /// <summary>
    /// What the precompile did with a compute program the game now compiles itself, for the slow compile's log line: whether
    /// it was too late or compiled another MSL than the dispatch asks for (stored). Null for a program it never heard of as
    /// a compute.
    /// </summary>
    public static string? StateOf(ulong codeHash) => !_started ? "off" : _computeStates.GetValueOrDefault(codeHash);

    /// <summary>Whether <see cref="PrecompileHeadroom"/> wants the render host's frames.</summary>
    public static bool MeasuresHeadroom => _measuresHeadroom;

    /// <summary>Stops the workers, writes the seed in learn mode and closes the inventory.</summary>
    public static void Stop()
    {
        _stopping = true;
        _measuresHeadroom = false;
        Listen(null);
        _scanCancel.Cancel();
        foreach (var thread in Volatile.Read(ref _threads))
        {
            if (!thread.IsCurrentThread)
            {
                thread.Join(TimeSpan.FromSeconds(10));
            }
        }

        Volatile.Write(ref _threads, []);
        if (Interlocked.Exchange(ref _planner, null) is { } planner)
        {
            if (Learn && _seedPath.Length != 0)
            {
                var saved = planner.TrySaveSeed(_seedPath, _titleId, string.Empty);
                Console.Error.WriteLine($"[LOADER][INFO] Shader seed {(saved ? "written" : "not written")}: {_seedPath}");
            }

            planner.Dispose();
        }

        lock (_gate)
        {
            _doneFile?.Dispose();
            _doneFile = null;
        }

        foreach (var stub in _stubs.Values)
        {
            MetalNative.SendVoid(stub, SelRelease);
        }

        _stubs.Clear();
        _finished.Set();
    }

    private static void Run(nint device, string metalDirectory, string stamp, IGuestGpuBackend compiler)
    {
        var hold = Precompile.HoldsForStatic;
        if (MetalBinaryArchive.For(device) is not { } archive)
        {
            Console.Error.WriteLine("[LOADER][INFO] Shader precompile (static): off, the binary archive is off.");
            StaticShaderPlanner.DisableCapture();
            _finished.Set();
            return;
        }

        _startedTicks = Stopwatch.GetTimestamp();
        _titleId = MetalShaderPrewarm.SanitizeTitleId(VideoOutBackendServices.GetApplicationTitleId());
        var titleDirectory = Path.GetDirectoryName(metalDirectory)!;
        _seedPath = StaticShaderPlanner.SeedPath(SharpEmuPaths.UserPath(), _titleId);
        var records = Recorded();
        // Predicted under this host's stable image budget, whatever budget the recorded sessions answered, so a predicted
        // specialization is the one Translate's plan (and the session) takes.
        var imageLimits = MetalStableImageLimits.Of(device);
        var planner = StaticShaderPlanner.Open(titleDirectory, records, _seedPath, imageLimits, MetalShaderPrewarm.ComputeHost(imageLimits),
            MetalRenderHost.SampleLocationsPerDrawDefault);
        if (planner is null)
        {
            StaticShaderPlanner.DisableCapture();
            _finished.Set();
            return;
        }

        Volatile.Write(ref _planner, planner);
        OpenDone(metalDirectory, stamp);
        planner.AttachCapture(AddCreated);

        MeasureKept(archive);
        _budget = hold ? int.MaxValue : ReadInt(BudgetVariable, DefaultBudget, 0, int.MaxValue);
        // A number that was asked for is the number, here too.
        _askedBudget = hold || Environment.GetEnvironmentVariable(BudgetVariable) is { Length: > 0 } ? _budget : null;
        var always = hold ? MetalShaderPrewarm.WorkerCount : ReadInt(JobsVariable, DefaultJobs, 1, 16);
        // A number of threads that was asked for is the number.
        var jobs = hold || Environment.GetEnvironmentVariable(JobsVariable) is { Length: > 0 }
            ? always : Math.Max(always, MetalShaderPrewarm.WorkerCount);
        // The workers take the created programs while the scan runs; the plan follows it.
        var remaining = jobs;
        var threads = new MetalCompileThread[jobs];
        for (var index = 0; index < jobs; index++)
        {
            var onlyIdle = index >= always;
            threads[index] = MetalCompileThread.Create(
                $"SharpEmu static shader precompile {index}",
                hold ? HostThreadQos.UserInitiated : HostThreadQos.Utility,
                () =>
                {
                    try
                    {
                        Work(planner, archive, device, compiler, hold, onlyIdle);
                    }
                    finally
                    {
                        if (Interlocked.Decrement(ref remaining) == 0)
                        {
                            Finish(archive);
                        }
                    }
                });
        }

        Volatile.Write(ref _threads, threads);
        // A held one needs it too once the game was let go early (MetalShaderPrewarmGate.InBackground).
        _measuresHeadroom = true;
        foreach (var thread in threads)
        {
            thread.Start();
        }

        // Behind the game's own start: its first frame's programs and the files it reads then
        // come first.
        while (!hold && !_stopping && MetalShaderPrewarm.Gate.IsHolding)
        {
            Thread.Sleep(100);
        }

        var scan = (Environment.GetEnvironmentVariable(ScanVariable) ?? (hold ? "all" : "shaders")).Trim().ToLowerInvariant();
        var root = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
        if (!_stopping && scan != "off" && !string.IsNullOrWhiteSpace(root) && Directory.Exists(root))
        {
            Scan(planner, root, scan, hold);
        }

        // Behind the game a finished guess still takes its place among the likeliest ones (GuessesSpent).
        var plan = planner.Plan(id => hold && _done.ContainsKey(id));
        plan.RemoveAll(static job => job.Kind == StaticShaderKind.Compute && (Computes != ComputePrograms.All || IsRecorded(job)));

        _units.SetPlan(plan);
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[LOADER][INFO] Shader precompile (static): programs={planner.Programs} pairs={planner.Pairs} " +
            $"signatures={planner.Signatures} states={planner.States} jobs={plan.Count} done_before={_done.Count} " +
            $"created_jobs={_units.CreatedCount} budget={(hold ? "all" : GuessBudget(planner).ToString(CultureInfo.InvariantCulture))} " +
            $"drawn_share={planner.DrawnShare.ToString("F2", CultureInfo.InvariantCulture)} " +
            $"threads={always}+{jobs - always} computes={Computes.ToString().ToLowerInvariant()} " +
            $"archive_mb={archive.DiskBytes() / 1048576.0:F0} archive_kept_mb={Interlocked.Read(ref _keptBytes) / 1048576.0:F0} " +
            $"archive_budget_mb={archive.Budget / 1048576.0:F0} " +
            $"interpolant_variant={(planner.SecondInterpolantVariant ? 2 : 1)} votes={planner.FirstVariantVotes}/{planner.SecondVariantVotes}"));
    }

    private static void AddCreated(StaticShaderJob job)
    {
        if (job.Kind == StaticShaderKind.Compute)
        {
            if (_done.ContainsKey(job.Id))
            {
                return;
            }

            if (!TakesCreated(Computes, job.CodeSize))
            {
                _computeStates.TryAdd(job.CodeHash, "left_out");
                return;
            }

            if (IsRecorded(job))
            {
                _computeStates[job.CodeHash] = "recorded";
                return;
            }

            _computeStates.TryAdd(job.CodeHash, "queued");
        }

        _units.AddCreated(job);
    }

    private static void Listen(GraphicsPrewarmList? list)
    {
        if (Interlocked.Exchange(ref _listened, list) is { } earlier)
        {
            earlier.Added = null;
        }

        if (list is not null)
        {
            list.Added = _firstDrawn.Enqueue;
        }
        else
        {
            _firstDrawn.Clear();
        }
    }

    // The draw states of what the session drew for the first time, for the programs it created and has not drawn.
    private static void LearnDrawn(StaticShaderPlanner planner)
    {
        while (!_stopping && _firstDrawn.TryDequeue(out var item))
        {
            if (Decode(item) is not { } record)
            {
                continue;
            }

            Interlocked.Increment(ref _learned);
            foreach (var job in planner.LearnDrawn(record))
            {
                AddCreated(job);
            }
        }
    }

    /// <summary>
    /// Whether a created graphics unit is worth less than when it was queued: the game drew its program itself meanwhile, or
    /// other draw states have become more likely. <paramref name="current"/> is the unit as it is now.
    /// </summary>
    internal static bool IsOutdated(StaticShaderPlanner planner, in StaticShaderJob job, out StaticShaderJob current)
    {
        current = job;
        if (job.Kind != StaticShaderKind.Graphics || !job.Created)
        {
            return false;
        }

        current = job with { Drawn = job.Drawn || planner.IsDrawn(job.CodeHash, job.CodeSize), Rank = planner.RankOf(job) };
        return current.Drawn != job.Drawn || current.Rank > job.Rank;
    }

    private static void Scan(StaticShaderPlanner planner, string root, string scan, bool hold)
    {
        var started = Stopwatch.GetTimestamp();
        var lastReport = started;
        try
        {
            var result = planner.Scan(root, scan == "all", hold ? 2 : 1, (done, total) =>
            {
                if (Stopwatch.GetElapsedTime(Interlocked.Read(ref lastReport)) >= TimeSpan.FromSeconds(5))
                {
                    Interlocked.Exchange(ref lastReport, Stopwatch.GetTimestamp());
                    Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"[LOADER][INFO] Shader scan: {done / 1048576.0:F0}/{total / 1048576.0:F0} MB"));
                }
            }, _scanCancel.Token);
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[LOADER][INFO] Shader scan done: mode={scan} files={result.FilesScanned} unchanged={result.FilesSkipped} " +
                $"new_programs={result.Programs} mb={result.BytesScanned / 1048576.0:F0} s={Stopwatch.GetElapsedTime(started).TotalSeconds:F1}"));
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or OperationCanceledException)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Shader scan stopped: {exception.Message}");
        }
    }

    private static IReadOnlyList<GraphicsPrewarmList.Item>? _recordedItems;

    private static IReadOnlyList<ShaderCorpusRecord> Recorded()
    {
        if (Interlocked.Exchange(ref _recordedItems, null) is not { } items)
        {
            return [];
        }

        var records = new List<ShaderCorpusRecord>(items.Count);
        foreach (var item in items)
        {
            if (Decode(item) is { } record)
            {
                records.Add(record);
            }
        }

        return records;
    }

    private static ShaderCorpusRecord? Decode(in GraphicsPrewarmList.Item item)
    {
        try
        {
            var record = GraphicsPrewarmList.Decode(item);
            if (MetalRenderHost.SampleLocationsPerDrawDefault)
            {
                ShaderPrewarmCompiler.TakeSampleLocationsPerDraw(record);
            }

            return record;
        }
        catch (Exception exception) when (exception is InvalidDataException or System.Text.Json.JsonException or NotSupportedException)
        {
            // A record this build cannot read only takes a state away.
            return null;
        }
    }

    private static int GuessBudget(StaticShaderPlanner? planner) => _askedBudget ?? GuessBudget(planner?.DrawnShare ?? 1);

    // The session has looked at as many guesses at graphics programs as it may; compute programs are still taken.
    private static bool GuessesSpent() => Volatile.Read(ref _guessedCount) >= GuessBudget(Volatile.Read(ref _planner));

    // The units wait while the game's frames leave no room (SHARPEMU_SHADER_PRECOMPILE_YIELD, on unless 0). Said once.
    private static bool MustYield()
    {
        if (LiveSwitches.PrecompileYield.Value == 0 || !PrecompileHeadroom.Shared.IsShort(Stopwatch.GetTimestamp()))
        {
            return false;
        }

        if (Interlocked.Exchange(ref _yieldReported, 1) == 0)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[LOADER][INFO] Shader precompile (static): waits while the game needs the machine (load {PrecompileHeadroom.Shared.Load:F2}); " +
                $"it goes on when frames leave room. SHARPEMU_SHADER_PRECOMPILE_YIELD=0 turns this off."));
        }

        return true;
    }

    // A compute some session dispatched: the prewarm compiles it with what that dispatch asked for.
    private static bool IsRecorded(in StaticShaderJob job) => MetalShaderPrewarm.List?.HasCompute(job.CodeHash, job.CodeSize) == true;

    private static void MeasureKept(MetalBinaryArchive archive)
    {
        Volatile.Write(ref _keptTicks, Stopwatch.GetTimestamp());
        Interlocked.Exchange(ref _keptBytes, archive.KeptDiskBytes(_storedKeys.Keys));
    }

    // Whether another guess has room, in the session's number of them and in the archive.
    private static bool HasRoom(MetalBinaryArchive archive)
    {
        var measured = Volatile.Read(ref _keptTicks);
        if (Stopwatch.GetElapsedTime(measured) >= TimeSpan.FromSeconds(KeptSeconds) &&
            Interlocked.CompareExchange(ref _keptTicks, Stopwatch.GetTimestamp(), measured) == measured)
        {
            MeasureKept(archive);
        }

        return Volatile.Read(ref _stored) < _budget &&
            Interlocked.Read(ref _keptBytes) + Interlocked.Read(ref _storedBytes) < archive.Budget * ArchiveShare;
    }

    // onlyIdle: works while the game renders next to nothing, and only on what the game created. The others wait with all but
    // the compute programs it created while the game's frames leave no room.
    private static void Work(StaticShaderPlanner planner, MetalBinaryArchive archive, nint device, IGuestGpuBackend compiler, bool hold, bool onlyIdle)
    {
        using var background = MetalCompilerService.Background();

        // The first frame's programs go first: the guest waits for those.
        while (!hold && !_stopping && MetalShaderPrewarm.Gate.IsHolding)
        {
            Thread.Sleep(100);
        }

        var lastReport = Stopwatch.GetTimestamp();
        Func<bool> yields = hold ? static () => MetalShaderPrewarm.Gate.InBackground && MustYield() : static () => GuessesSpent() || MustYield();
        var createdWaits = onlyIdle ? GuessesSpent : yields;
        var planWaits = onlyIdle ? static () => true : yields;
        var lowered = !hold;
        while (!_stopping)
        {
            // The game was let go early: what the hold was for goes on behind it, for as long as the prewarm does.
            if (hold && MetalShaderPrewarm.Gate.InBackground)
            {
                if (MetalShaderPrewarm.BackgroundSpent())
                {
                    break;
                }

                if (!lowered)
                {
                    lowered = true;
                    MetalCompileThread.ApplyToCurrent(HostThreadQos.Utility);
                }
            }

            if (!hold && !HasRoom(archive))
            {
                break;
            }

            if (!onlyIdle)
            {
                LearnDrawn(planner);
            }

            if (onlyIdle && !PrecompileHeadroom.Shared.IsIdle(Stopwatch.GetTimestamp()))
            {
                Thread.Sleep(250);
                continue;
            }

            var taken = _units.Take(createdWaits, planWaits, out var job);
            if (taken == StaticUnitQueue.Taken.PlanDone && hold)
            {
                break;
            }

            if (taken == StaticUnitQueue.Taken.Waits && !onlyIdle && !GuessesSpent())
            {
                Thread.Sleep(YieldPollMs);
                Interlocked.Add(ref _yieldedMs, YieldPollMs);
                continue;
            }

            if (taken != StaticUnitQueue.Taken.Unit)
            {
                // Created programs keep arriving while the game runs; the plan does not.
                Thread.Sleep(250);
                continue;
            }

            var compute = job.Kind == StaticShaderKind.Compute;
            if (!hold && IsOutdated(planner, job, out var current))
            {
                _units.PutBack(current);
                continue;
            }

            if (!compute && _guessed.TryAdd((job.Program, job.State), 0))
            {
                Interlocked.Increment(ref _guessedCount);
            }

            if (_done.ContainsKey(job.Id))
            {
                continue;
            }

            if (compute && IsRecorded(job))
            {
                // Dispatched since it was queued.
                _computeStates[job.CodeHash] = "dispatched_before";
                continue;
            }

            if (compute)
            {
                _computeStates[job.CodeHash] = "compiling";
            }

            var started = Stopwatch.GetTimestamp();
            var crashes = false;
            var unanswered = false;
            try
            {
                if (!Process(planner, archive, device, compiler, job, out crashes, out unanswered))
                {
                    break;
                }
            }
            catch (Exception exception) when (!_stopping)
            {
                // A unit that throws is a guess that stores nothing; the session goes on.
                NoteFailure($"{job.Kind} 0x{job.Program:X16}: {exception.GetType().Name}: {exception.Message}");
                if (compute)
                {
                    _computeStates[job.CodeHash] = "failed";
                }
            }
            catch (Exception)
            {
                // Stopping: the inventory may be closed under the unit.
                break;
            }

            if (onlyIdle)
            {
                Interlocked.Add(ref _extraMs, (long)Stopwatch.GetElapsedTime(started).TotalMilliseconds);
            }

            MarkDone(job.Id, Remembers(hold, compute, crashes, unanswered));
            Interlocked.Increment(ref _jobsDone);
            if (_phase)
            {
                MetalShaderPrewarm.Gate.Advance();
                Precompile.Advance();
            }
            else if (Stopwatch.GetElapsedTime(lastReport) >= TimeSpan.FromSeconds(10))
            {
                lastReport = Stopwatch.GetTimestamp();
                Console.Error.WriteLine($"[LOADER][INFO] Shader precompile (static): {Describe()}");
            }
        }
    }

    /// <summary>
    /// Whether no later session takes a finished unit again. A compute's file may be gone by the next session, which creates
    /// the program again: it then looks again. One the compiler goes away on is never tried again: it stops every other
    /// compile while it is. One of which nothing is known, because the compiler service went away for a reason that need not
    /// be the unit (<see cref="MetalCompilerLoss.Unexplained"/>), is always taken again.
    /// </summary>
    internal static bool Remembers(bool hold, bool compute, bool crashes, bool unanswered) =>
        !unanswered && (hold || !compute || crashes);

    // False when the session's end interrupted the unit: it is not done, and the next session takes it again. crashes: the
    // Metal compiler service goes away on a shader of it; unanswered: it went away on one, for whatever reason.
    private static bool Process(StaticShaderPlanner planner, MetalBinaryArchive archive, nint device, IGuestGpuBackend compiler,
        in StaticShaderJob job, out bool crashes, out bool unanswered)
    {
        crashes = unanswered = false;
        var compute = job.Kind == StaticShaderKind.Compute;
        if (!planner.TryBuild(job, out var build, out _))
        {
            Interlocked.Increment(ref _underivable);
            NoteCompute(compute, job, "underivable");
            return true;
        }

        var shaders = Translate(build, compiler, MetalStableImageLimits.Of(device));
        if (shaders.Count == 0)
        {
            NoteCompute(compute, job, "untranslatable");
        }

        foreach (var shader in shaders)
        {
            Interlocked.Increment(ref _translated);
            var key = MetalBinaryArchive.LibraryKey(shader.Source, shader.UsesPerVertexInputs);
            if (archive.CrashesCompiler(key))
            {
                var known = archive.IsKnownToCrashCompiler(key);
                unanswered |= !known;
                NoteCompute(compute, job, known ? "crashes_compiler" : "compiler_went_away");
                continue;
            }

            var present = archive.HasLibrary(key);
            if (present || !_inFlight.TryAdd(key, 0))
            {
                if (present)
                {
                    archive.RenewGuess(key);
                    NoteCompute(compute, job, "present");
                }

                Interlocked.Increment(ref _present);
                continue;
            }

            try
            {
                // Waits while the game compiles, and holds a prewarm slot meanwhile.
                using var slot = MetalCompileScheduler.Shared.EnterGuess(shader.Source.Length, static () => _stopping);
                if (!slot.Entered)
                {
                    return false;
                }

                var bytes = Store(archive, device, shader, key, out var error);
                if (bytes > 0)
                {
                    Interlocked.Increment(ref _stored);
                    if (_storedKeys.TryAdd(key, 0))
                    {
                        Interlocked.Add(ref _storedBytes, bytes);
                    }

                    if (compute)
                    {
                        Interlocked.Increment(ref _computesStored);
                    }

                    NoteCompute(compute, job, "stored");
                }
                else
                {
                    var lost = MetalCompilerService.IsFailure(error);
                    var known = lost && archive.IsKnownToCrashCompiler(key);
                    crashes |= known;
                    unanswered |= lost && !known;
                    NoteCompute(compute, job, known ? "crashes_compiler" : lost ? "compiler_went_away" : "refused");
                    if (error is not null)
                    {
                        NoteFailure($"{job.Kind} 0x{job.CodeHash:X16}: {error}");
                    }
                }
            }
            finally
            {
                _inFlight.TryRemove(key, out _);
            }
        }

        return true;
    }

    private static void NoteCompute(bool compute, in StaticShaderJob job, string state)
    {
        if (compute)
        {
            _computeStates[job.CodeHash] = state;
        }
    }

    /// <summary>The MSL a build translates to, through the request builders of recorded programs.</summary>
    internal static List<Gen5MslShader> Translate(StaticShaderBuild build, IGuestGpuBackend compiler,
        StableImageDescriptorLimits stableImageLimits)
    {
        var shaders = new List<Gen5MslShader>(2);
        try
        {
            if (build.Compute is { } compute)
            {
                // No plan is kept: most programs found in the title's files are never dispatched by a session.
                if (MetalShaderPrewarm.TryCompileCompute(compute, build.ComputeCode!, compiler, stableImageLimits, prepared: null,
                        out var compiled, out _) &&
                    compiled is MetalCompiledGuestShader metal)
                {
                    shaders.Add(metal.Shader);
                }

                return shaders;
            }

            foreach (var record in (ReadOnlySpan<ShaderCorpusRecord?>)[build.Pixel, build.Vertex])
            {
                if (record is not null && ShaderCorpus.TryBuildRequest(record, out var request, out _) && request is not null &&
                    compiler.TryCompileProgram(request, out var compiled, out _) && compiled is MetalCompiledGuestShader metal)
                {
                    shaders.Add(metal.Shader);
                }
            }
        }
        catch (Exception exception) when (exception is InvalidOperationException or NotSupportedException or ArgumentException or
                                              IndexOutOfRangeException or KeyNotFoundException)
        {
            // An untranslatable guess is only a unit that stores nothing.
        }

        return shaders;
    }

    /// <summary>
    /// Compiles <paramref name="shader"/> and stores its library file under <paramref name="key"/>
    /// from a pipeline descriptor that is never made into a state: a compute pipeline, a
    /// vertex-only render pipeline, a fragment behind a stub vertex function with the
    /// fragment's inputs as its outputs, or a mesh pipeline. Everything is released before
    /// it returns. The file's bytes, or -1 (with the reason, or none when skipped).
    /// </summary>
    internal static long Store(MetalBinaryArchive archive, nint device, Gen5MslShader shader, UInt128 key, out string? error) =>
        Store(
            archive, device, shader.Source, shader.EntryPoint, shader.UsesPerVertexInputs, shader.UsesMipStatisticsConstant,
            shader.BufferWordConstants, key, out error);

    /// <summary>As <see cref="Store(MetalBinaryArchive, nint, Gen5MslShader, UInt128, out string?)"/>, from the shader's parts.</summary>
    internal static long Store(
        MetalBinaryArchive archive,
        nint device,
        string source,
        string entry,
        bool usesPerVertexInputs,
        bool usesMipStatisticsConstant,
        IReadOnlyList<Gen5MslShader.BufferWordConstant> bufferWordConstants,
        UInt128 key,
        out string? error)
    {
        error = null;
        var kind = entry switch
        {
            "gen5_cs" => MetalBinaryArchive.PipelineKind.Compute,
            "gen5_ms" => MetalBinaryArchive.PipelineKind.Mesh,
            _ => MetalBinaryArchive.PipelineKind.Render,
        };
        if (entry == "gen5_vs" && source.Contains("[[stage_in]]", StringComparison.Ordinal))
        {
            // Fetches through a vertex descriptor this precompile does not know.
            return -1;
        }

        string? stubSource = null;
        if (entry == "gen5_ps" && (stubSource = StubVertexSource(source)) is null)
        {
            error = "the fragment's inputs could not be read";
            return -1;
        }

        nint stub = 0;
        var ownsStub = false;
        if (stubSource is not null && (stub = StubVertex(device, stubSource, usesPerVertexInputs, out ownsStub, out error)) == 0)
        {
            return -1;
        }

        var pool = MetalNative.objc_autoreleasePoolPush();
        nint library = 0;
        nint function = 0;
        nint descriptor = 0;
        try
        {
            library = MetalRenderHost.TryCompileLibrary(device, source, usesPerVertexInputs, out var compileError, out _, askArchive: false);
            if (library == 0)
            {
                archive.NoteLoss(MetalCompilerService.LastLoss, key, $"{kind} source");
                error = compileError;
                return -1;
            }

            // The generic function: no buffer-word values (MetalRenderHost.NewTranslatedFunction).
            function = MetalRenderHost.NewTranslatedFunction(
                library, entry, usesMipStatisticsConstant ? false : null, [.. bufferWordConstants], [], out var functionError);
            if (function == 0)
            {
                error = $"the library has no entry point {entry}" +
                    (functionError != 0 ? $": {MetalNative.DescribeError(functionError)}" : string.Empty);
                return -1;
            }

            descriptor = Descriptor(kind, entry, function, stub, source);
            return descriptor == 0 ? -1 : archive.StoreLibrary(key, kind, descriptor, out error);
        }
        finally
        {
            foreach (var handle in (ReadOnlySpan<nint>)[descriptor, function, library, ownsStub ? stub : 0])
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, SelRelease);
                }
            }

            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    private static nint Descriptor(MetalBinaryArchive.PipelineKind kind, string entry, nint function, nint stub, string source)
    {
        var className = kind switch
        {
            MetalBinaryArchive.PipelineKind.Compute => "MTLComputePipelineDescriptor",
            MetalBinaryArchive.PipelineKind.Mesh => "MTLMeshRenderPipelineDescriptor",
            _ => "MTLRenderPipelineDescriptor",
        };
        var descriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class(className), SelAlloc), SelInit);
        if (descriptor == 0)
        {
            return 0;
        }

        switch (kind)
        {
            case MetalBinaryArchive.PipelineKind.Compute:
                MetalNative.SendVoid(descriptor, MetalNative.Selector("setComputeFunction:"), function);
                break;
            case MetalBinaryArchive.PipelineKind.Mesh:
                MetalNative.SendVoid(descriptor, MetalNative.Selector("setMeshFunction:"), function);
                break;
            default:
                if (entry == "gen5_ps")
                {
                    MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), stub);
                    MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), function);
                    // The color attachments stay invalid (the writes are dropped); a depth or
                    // stencil export needs its attachment.
                    var stencil = source.Contains("[[stencil]]", StringComparison.Ordinal);
                    if (stencil || source.Contains("[[depth(", StringComparison.Ordinal))
                    {
                        var format = stencil ? PixelFormatDepth32FloatStencil8 : PixelFormatDepth32Float;
                        MetalNative.SendVoidNUInt(descriptor, MetalNative.Selector("setDepthAttachmentPixelFormat:"), format);
                        if (stencil)
                        {
                            MetalNative.SendVoidNUInt(descriptor, MetalNative.Selector("setStencilAttachmentPixelFormat:"), format);
                        }
                    }
                }
                else
                {
                    MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), function);
                    if (WritesLayerOrViewport(source))
                    {
                        // Metal requires the primitive class for a vertex function that writes
                        // the layer or viewport index, and the archiver refuses the descriptor
                        // without it. The class the draw will use is unknown here; the stored
                        // file is opened as a library (its AIR), so any valid class serves.
                        MetalV2Native.SendVoidValue(
                            descriptor,
                            MetalNative.Selector("setInputPrimitiveTopology:"),
                            MetalV2Formats.TopologyClass(GpuPrimitiveTopology.TriangleList));
                    }
                }

                break;
        }

        return descriptor;
    }

    /// <summary>Whether a vertex source's outputs carry the layer or viewport index.</summary>
    internal static bool WritesLayerOrViewport(string vertexSource) =>
        vertexSource.Contains("[[render_target_array_index]]", StringComparison.Ordinal) ||
        vertexSource.Contains("[[viewport_array_index]]", StringComparison.Ordinal);

    /// <summary>
    /// A vertex function whose outputs are the fragment's interpolated inputs
    /// (struct Gen5PsIn's user(...) members, in the type the fragment reads them as, which the
    /// archiver compares: float4, a param's bits as uint4, an interpolant's halves as half4) and
    /// the position; the fragment-only inputs (barycentrics, front facing, sample mask) are left
    /// out. Null when the source has no such struct.
    /// </summary>
    internal static string? StubVertexSource(string fragmentSource)
    {
        var start = fragmentSource.IndexOf("struct Gen5PsIn", StringComparison.Ordinal);
        var open = start < 0 ? -1 : fragmentSource.IndexOf('{', start);
        var close = open < 0 ? -1 : fragmentSource.IndexOf("};", open, StringComparison.Ordinal);
        if (close < 0)
        {
            return null;
        }

        var members = new StringBuilder();
        var position = false;
        foreach (var line in fragmentSource.AsSpan(open + 1, close - open - 1).ToString().Split('\n'))
        {
            var attributes = line.IndexOf("[[", StringComparison.Ordinal);
            var end = line.IndexOf("]]", StringComparison.Ordinal);
            if (attributes < 0 || end < attributes)
            {
                continue;
            }

            var declaration = line[..attributes].Trim();
            var first = line[(attributes + 2)..end].Split(',')[0].Trim();
            var nameAt = declaration.LastIndexOf(' ') + 1;
            if (nameAt == 0)
            {
                continue;
            }

            var name = declaration[nameAt..];
            if (first.StartsWith("user(", StringComparison.Ordinal))
            {
                members.Append("    ").Append(VertexOutputType(declaration[..nameAt])).Append(' ').Append(name)
                    .Append(" [[").Append(first).Append("]];\n");
            }
            else if (first == "position")
            {
                members.Append("    float4 ").Append(name).Append(" [[position]];\n");
                position = true;
            }
        }

        if (!position)
        {
            members.Append("    float4 sharpemu_position [[position]];\n");
        }

        return "#include <metal_stdlib>\nusing namespace metal;\nstruct SharpEmuStaticVsOut\n{\n" + members +
            "};\nvertex SharpEmuStaticVsOut " + StubEntryPoint + "()\n{\n    return SharpEmuStaticVsOut{};\n}\n";
    }

    // What a vertex function writes for a fragment input of this type: vertex_value<T> and interpolant<T, ...> read a T.
    private static string VertexOutputType(string inputType)
    {
        var open = inputType.IndexOf('<', StringComparison.Ordinal);
        return (open < 0 ? inputType : inputType[(open + 1)..inputType.IndexOfAny([',', '>'], open)]).Trim();
    }

    // The stub vertex function of a fragment input layout, compiled once and kept (a few
    // dozen layouts per title).
    private static nint StubVertex(nint device, string source, bool usesPerVertexInputs, out bool owned, out string? error)
    {
        error = null;
        owned = false;
        var cacheKey = (usesPerVertexInputs ? "1" : "0") + source;
        if (_stubs.TryGetValue(cacheKey, out var cached))
        {
            return cached;
        }

        var library = MetalRenderHost.TryCompileLibrary(device, source, usesPerVertexInputs, out var compileError, out _, askArchive: false);
        if (library == 0)
        {
            error = $"the stub vertex function did not compile: {compileError}";
            return 0;
        }

        var function = MetalNative.Send(library, SelNewFunctionWithName, MetalNative.NsString(StubEntryPoint));
        MetalNative.SendVoid(library, SelRelease);
        if (function == 0)
        {
            error = "the stub vertex library has no function";
            return 0;
        }

        // Past the cap (or raced by another thread) the caller releases it after its one use.
        owned = _stubs.Count >= MaxStubVertices || !_stubs.TryAdd(cacheKey, function);
        return function;
    }

    private static void Finish(MetalBinaryArchive archive)
    {
        _measuresHeadroom = false;
        Listen(null);
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[LOADER][INFO] Shader precompile (static) done: {Describe()} translated={Volatile.Read(ref _translated)} " +
            $"s={Stopwatch.GetElapsedTime(_startedTicks).TotalSeconds:F1} archive_mb={archive.DiskBytes() / 1048576.0:F0}"));
        _finished.Set();
    }

    private static void NoteFailure(string error)
    {
        if (Interlocked.Increment(ref _failed) <= MaxLoggedFailures)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Shader precompile (static) failed: {error}");
        }
    }

    private static void OpenDone(string metalDirectory, string stamp)
    {
        var name = "static-precompile-" +
            XxHash3.HashToUInt64(MemoryMarshal.AsBytes(stamp.AsSpan())).ToString("x16", CultureInfo.InvariantCulture) + ".done";
        try
        {
            Directory.CreateDirectory(metalDirectory);
            // The lists of other translator builds are kept, the most recently written first, up
            // to MaxOtherDoneFiles, as the library and prewarm lists are: a start of a build
            // that is used again (one checkout's, then another's) would otherwise translate
            // every unit again behind the game (The Oregon Trail: 1399 programs over 126 s).
            foreach (var other in new DirectoryInfo(metalDirectory).GetFiles("static-precompile-*.done")
                         .Where(file => !string.Equals(file.Name, name, StringComparison.Ordinal))
                         .OrderByDescending(static file => file.LastWriteTimeUtc)
                         .Skip(MaxOtherDoneFiles))
            {
                other.Delete();
            }

            var file = new FileStream(Path.Combine(metalDirectory, name), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.Read);
            var bytes = new byte[file.Length - file.Length % sizeof(ulong)];
            file.ReadExactly(bytes);
            foreach (var id in MemoryMarshal.Cast<byte, ulong>(bytes))
            {
                _done.TryAdd(id, 0);
            }

            file.SetLength(bytes.Length);
            file.Position = bytes.Length;
            lock (_gate)
            {
                _doneFile = file;
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Shader precompile progress unavailable: {exception.Message}");
        }
    }

    private static void MarkDone(ulong id, bool remember)
    {
        if (!_done.TryAdd(id, 0) || !remember)
        {
            return;
        }

        lock (_gate)
        {
            if (_doneFile is not { } file)
            {
                return;
            }

            try
            {
                Span<byte> bytes = stackalloc byte[sizeof(ulong)];
                MemoryMarshal.Write(bytes, id);
                file.Write(bytes);
                file.Flush();
            }
            catch (IOException)
            {
                // Only the next start's skipping depends on it.
            }
        }
    }

    private static int ReadInt(string variable, int fallback, int minimum, int maximum) =>
        int.TryParse(Environment.GetEnvironmentVariable(variable), NumberStyles.None, CultureInfo.InvariantCulture, out var value)
            ? Math.Clamp(value, minimum, maximum)
            : fallback;
}
