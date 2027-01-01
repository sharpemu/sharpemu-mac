// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Logging;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Holds the guest at its first splash hide, GPU submission or flip until the shader
/// prewarm has been decided and has compiled what it holds for: everything past sessions
/// recorded by default, or with SHARPEMU_SHADER_PREWARM_HOLD=first the programs of the
/// first frame once a session has recorded them (MetalShaderPrecompile,
/// MetalShaderPrewarm.HoldFirst), so the game does not wait on cold compiles. The window
/// keeps presenting the splash and the progress meanwhile. The player ends the hold early by holding Enter or
/// Cross for a second, and SHARPEMU_SHADER_PREWARM_WAIT ends it after its number of seconds (0: no hold at all);
/// what is left then compiles behind the game for <see cref="MetalShaderPrewarmGate.BackgroundBudget"/>.
/// The v2 twin of the Vulkan presenter's WaitForShaderPrewarm.
/// </summary>
internal enum MetalWarmupPhase
{
    Programs,
    Libraries,
    Static,
}

// While it holds the game, what it compiles is what the game waits for: gpuProgress is told, so that the guest stall
// watchdog does not end a run whose cold prewarm takes minutes.
internal sealed class MetalShaderPrewarmGate(bool disabled, SharpEmu.HLE.GuestGpuProgress? gpuProgress = null,
    TimeSpan? waitLimit = null, Func<bool>? startKeyDown = null)
{
    /// <summary>
    /// How long the prewarm compiles beside a game that was let go before it finished. It covers the game's own load,
    /// where frames matter least; what it leaves compiles at its first use, and the next start takes it up again.
    /// </summary>
    internal static readonly TimeSpan BackgroundBudget = TimeSpan.FromSeconds(90);

    /// <summary>
    /// SHARPEMU_SHADER_PREWARM_WAIT: 0 = no hold, 1 or nothing = the whole prewarm (the launcher's setting passes 0 or 1),
    /// more = at most that many seconds.
    /// </summary>
    internal static TimeSpan? WaitLimit(string? seconds) =>
        uint.TryParse(seconds, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var limit) && limit != 1
            ? TimeSpan.FromSeconds(limit)
            : null;

    /// <summary>
    /// The start key counts once it was pressed during the hold and held for a second: neither a key that was down before
    /// nor a tap skips the prewarm.
    /// </summary>
    internal struct StartKey
    {
        internal static readonly TimeSpan HoldTime = TimeSpan.FromSeconds(1);
        private bool _seenUp;
        private TimeSpan? _downSince;

        internal bool Update(bool down, TimeSpan now)
        {
            if (!down)
            {
                _seenUp = true;
                _downSince = null;
                return false;
            }

            if (!_seenUp)
            {
                return false;
            }

            _downSince ??= now;
            return now - _downSince >= HoldTime;
        }
    }

    private const int StartKeyPollMilliseconds = 50;

    private readonly object _sync = new();
    // The game was let go before the prewarm finished: nothing holds it again, whatever phase comes next.
    private volatile bool _early;
    private long _earlySince;
    private long _holdStarted;
    // One holder at a time reads the start key; a later phase's holder reads it again.
    private int _readsStartKey;
    private bool _started;
    private bool _decided;
    private bool _running;
    private bool _cancelled;
    private volatile bool _released;
    private int _holdReported;
    private int _holders;
    private int _progress;
    private int _total;
    private int _banked;
    private int _computeDone;
    private int _computeTotal;
    private int _graphicsDone;
    private int _graphicsTotal;
    private int _phase;
    private long _warmupStarted;

    public int Progress => Volatile.Read(ref _progress);

    public int Total => Volatile.Read(ref _total);

    /// <summary>What the held total counts now: the recorded programs, the library list, the static plan.</summary>
    public MetalWarmupPhase Phase => (MetalWarmupPhase)Volatile.Read(ref _phase);

    /// <summary>Units finished in the phases before the current one, for the progress panel's "Warmed" figure.</summary>
    public int Banked => Volatile.Read(ref _banked);

    public int ComputeDone => Volatile.Read(ref _computeDone);

    public int ComputeTotal => Volatile.Read(ref _computeTotal);

    public int GraphicsDone => Volatile.Read(ref _graphicsDone);

    public int GraphicsTotal => Volatile.Read(ref _graphicsTotal);

    /// <summary>Stopwatch timestamp of the first time the prewarm held the guest; zero before.</summary>
    public long WarmupStarted => Volatile.Read(ref _warmupStarted);

    /// <summary>Whether the prewarm is compiling and holding the guest right now.</summary>
    public bool IsRunning
    {
        get
        {
            lock (_sync)
            {
                return _running && !_released;
            }
        }
    }

    /// <summary>Whether the game was let go before the prewarm finished, which goes on behind it.</summary>
    public bool InBackground => _early;

    /// <summary>Whether the prewarm has run behind the game for <paramref name="budget"/>.</summary>
    public bool BackgroundSpent(TimeSpan budget) =>
        _early && Stopwatch.GetElapsedTime(Volatile.Read(ref _earlySince)) >= budget;

    /// <summary>Whether the start key ends the hold right now, for the progress panel.</summary>
    public bool TakesStartKey => Volatile.Read(ref _readsStartKey) != 0;

    /// <summary>The presenter started: a holder now waits for the prewarm to be decided.</summary>
    public void Begin()
    {
        lock (_sync)
        {
            _started = true;
        }
    }

    /// <summary>The prewarm is decided; running holds the guest until it is set false.</summary>
    public void SetRunning(bool running)
    {
        lock (_sync)
        {
            _decided = true;
            _running = running;
            _released = !running || _early;
            if (running && _warmupStarted == 0)
            {
                Volatile.Write(ref _warmupStarted, Stopwatch.GetTimestamp());
            }

            Monitor.PulseAll(_sync);
        }
    }

    /// <summary>The session is closing: nothing is held any longer.</summary>
    public void Cancel()
    {
        lock (_sync)
        {
            _cancelled = true;
            _released = true;
            Monitor.PulseAll(_sync);
        }
    }

    public void SetTotal(int total, MetalWarmupPhase phase = MetalWarmupPhase.Programs)
    {
        Interlocked.Add(ref _banked, Volatile.Read(ref _progress));
        Volatile.Write(ref _phase, (int)phase);
        Volatile.Write(ref _total, total);
        Volatile.Write(ref _progress, 0);
    }

    /// <summary>The compute and graphics programs the guest is held for, split for the progress panel.</summary>
    public void SetPrograms(int computes, int graphics)
    {
        Volatile.Write(ref _computeTotal, computes);
        Volatile.Write(ref _graphicsTotal, graphics);
    }

    public int AdvanceCompute()
    {
        return Interlocked.Increment(ref _computeDone);
    }

    public int AdvanceGraphics()
    {
        return Interlocked.Increment(ref _graphicsDone);
    }

    public int Advance()
    {
        if (Volatile.Read(ref _holders) > 0) gpuProgress?.Advance();
        return Interlocked.Increment(ref _progress);
    }

    /// <summary>Whether a holder would wait right now.</summary>
    public bool IsHolding
    {
        get
        {
            lock (_sync)
            {
                return HoldingLocked(static () => false);
            }
        }
    }

    public void Wait(string holder) => Wait(holder, static () => HostSessionControl.IsShutdownRequested);

    public void Wait(string holder, Func<bool> shutdownRequested)
    {
        if (disabled || _released)
        {
            return;
        }

        var started = Stopwatch.GetTimestamp();
        var reported = started;
        var reporter = false;
        var held = false;
        var takesKey = false;
        var startKey = default(StartKey);
        var byPlayer = false;
        var endedEarly = false;
        lock (_sync)
        {
            try
            {
                while (HoldingLocked(shutdownRequested))
                {
                    if (!held)
                    {
                        held = true;
                        if (_holdStarted == 0)
                        {
                            _holdStarted = started;
                        }

                        Interlocked.Increment(ref _holders);
                        gpuProgress?.CompileStarted();
                    }

                    if (!reporter && _running && Interlocked.Exchange(ref _holdReported, 1) == 0)
                    {
                        reporter = true;
                        Console.Error.WriteLine(
                            $"[LOADER][INFO] Shader prewarm: holding the game at its {holder} until it finishes.");
                    }

                    takesKey = takesKey || (_running && startKeyDown is not null && Interlocked.Exchange(ref _readsStartKey, 1) == 0);
                    var left = waitLimit is { } limit ? limit - Stopwatch.GetElapsedTime(_holdStarted) : TimeSpan.MaxValue;
                    byPlayer = takesKey && startKey.Update(startKeyDown!(), Stopwatch.GetElapsedTime(started));
                    if (byPlayer || left <= TimeSpan.Zero)
                    {
                        Volatile.Write(ref _earlySince, Stopwatch.GetTimestamp());
                        _early = endedEarly = true;
                        _released = true;
                        Monitor.PulseAll(_sync);
                        break;
                    }

                    var wait = takesKey ? StartKeyPollMilliseconds : 1000;
                    Monitor.Wait(_sync, left.TotalMilliseconds < wait ? Math.Max(1, (int)left.TotalMilliseconds) : wait);
                    if (reporter && Stopwatch.GetElapsedTime(reported) >= TimeSpan.FromSeconds(5))
                    {
                        reported = Stopwatch.GetTimestamp();
                        var total = Volatile.Read(ref _total);
                        var done = Volatile.Read(ref _progress);
                        Console.Error.WriteLine(
                            $"[LOADER][INFO] Shader prewarm: {done}/{total} ({(total == 0 ? 0 : done * 100 / total)}%)");
                    }
                }
            }
            finally
            {
                if (takesKey)
                {
                    Volatile.Write(ref _readsStartKey, 0);
                }

                if (held)
                {
                    Interlocked.Decrement(ref _holders);
                    gpuProgress?.CompileEnded();
                }
            }
        }

        if (reporter || endedEarly)
        {
            Console.Error.WriteLine(string.Create(
                System.Globalization.CultureInfo.InvariantCulture,
                $"[LOADER][INFO] Shader prewarm: game released after {Stopwatch.GetElapsedTime(started).TotalSeconds:F1}s" +
                $"{(byPlayer ? " by the player" : string.Empty)}." +
                $"{(endedEarly ? $" The prewarm goes on behind it: {Progress}/{Total}." : string.Empty)}"));
        }
    }

    private bool HoldingLocked(Func<bool> shutdownRequested) =>
        _started && (!_decided || _running) && !_cancelled && !_early && !shutdownRequested();
}

/// <summary>
/// Compiles the compute pipelines a previous run recorded (shader-prewarm-*.bin) on
/// background threads at startup: the MSL library, its function and the compute
/// pipeline state, which fills the driver's shader cache, so the first dispatch of
/// each shader no longer waits for the driver. Uses the shared list and record
/// infrastructure and the shared resource plan; the stamp names the translators, the
/// compiler type and the device and OS, and an interrupted prewarm resumes with the
/// pipelines it had not finished. SHARPEMU_SHADER_PREWARM=0 turns it off. The v2 twin
/// of the Vulkan presenter's ShaderPrewarm partial.
/// </summary>
internal static class MetalShaderPrewarm
{
    private const int MaxLoggedPrewarmFailures = 8;
    private const int PrewarmProgressBatch = 256;

    private static readonly nint SelNewComputePipelineState =
        MetalNative.Selector("newComputePipelineStateWithFunction:error:");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelName = MetalNative.Selector("name");

    public static readonly MetalShaderPrewarmGate Gate = CreateGate(
        MetalShaderPrecompile.Current.Mode, Environment.GetEnvironmentVariable("SHARPEMU_SHADER_PREWARM_WAIT"));

    // Precompile-only never lets the game go, so neither a key nor a limit ends its hold.
    internal static MetalShaderPrewarmGate CreateGate(MetalPrecompileMode mode, string? wait)
    {
        var limit = MetalShaderPrewarmGate.WaitLimit(wait);
        var endsEarly = mode != MetalPrecompileMode.Exit;
        return new MetalShaderPrewarmGate(limit == TimeSpan.Zero, SharpEmu.HLE.GuestGpuProgress.Shared,
            endsEarly ? limit : null, endsEarly ? StartKeyDown : null);
    }

    // Enter or Cross in the window itself. The keys a test
    // plan presses (SHARPEMU_INPUT_FILE) are not in there: a measured run keeps its whole prewarm.
    private static bool StartKeyDown()
    {
        const int enter = 0x0D;
        Span<int> keys = stackalloc int[64];
        var count = SharpEmu.Libs.Pad.HostWindowInput.CopyState(keys, out _, out var gamepad, out _);
        return keys[..count].Contains(enter) || (gamepad.Buttons & SharpEmu.HLE.Host.HostGamepadButtons.Cross) != 0;
    }

    private static int _backgroundEnded;
    // A record a stop turned away: this prewarm is not complete, whatever its workers did besides.
    private static volatile bool _turnedAway;

    /// <summary>
    /// Whether a prewarm still compiling behind a game that was let go early stops now
    /// (<see cref="MetalShaderPrewarmGate.BackgroundBudget"/>). Asked before each compile that is left.
    /// </summary>
    internal static bool BackgroundSpent()
    {
        if (!Gate.BackgroundSpent(MetalShaderPrewarmGate.BackgroundBudget))
        {
            return false;
        }

        if (Interlocked.Exchange(ref _backgroundEnded, 1) == 0)
        {
            Console.Error.WriteLine(string.Create(
                System.Globalization.CultureInfo.InvariantCulture,
                $"[LOADER][INFO] Shader prewarm: stops after {MetalShaderPrewarmGate.BackgroundBudget.TotalSeconds:F0}s behind the game; " +
                $"the rest compiles at first use and at the next start."));
        }

        return true;
    }

    /// <summary>Whether no prewarm compile may start any more: the session ends, or the time behind the game is used up.</summary>
    internal static bool Stops() => _stopping || BackgroundSpent();

    private static readonly object _startGate = new();
    private static bool _startRequested;
    private static ShaderPrewarmList? _list;
    private static GraphicsPrewarmList? _graphics;
    private static ConcurrentDictionary<ulong, byte>? _graphicsKeys;
    private static int _graphicsCompiled;
    private static int _graphicsFailed;
    private static bool _graphicsRan;
    private static ConcurrentDictionary<string, byte>? _prewarmedShaderIdentities;
    private static ConcurrentDictionary<string, byte>? _runtimeComputeIdentities;
    private static MetalCompileThread[] _threads = [];
    private static volatile bool _stopping;
    private static volatile bool _finished;
    private static int _compiled;
    private static int _failed;
    private static int _runtimeHits;
    private static int _deduplicated;
    private static int _archived;
    private static ComputePrewarmIndex? _index;
    private static int _ready;

    // SHARPEMU_SHADER_PREWARM_SKIP_ARCHIVED=0 compiles the computes the binary archive holds too.
    private static readonly bool SkipsArchived =
        Environment.GetEnvironmentVariable("SHARPEMU_SHADER_PREWARM_SKIP_ARCHIVED") != "0";
    private static readonly ConcurrentQueue<ulong> _completed = new();
    private static readonly ConcurrentDictionary<string, MetalAwaitedCompile> _inFlight = new(StringComparer.Ordinal);

    // Set on a prewarm thread once it compiles at Utility (the computes the guest is not held
    // for): a runtime compile does not wait for one of its compiles, which a busy machine may
    // leave behind every thread above it (WaitWhileCompiling).
    [ThreadStatic]
    private static bool _onUtilityThread;

    private static readonly ConcurrentDictionary<MetalAwaitedCompile, byte> _utilityCompiles = new();

    /// <summary>
    /// Compiles in flight at once. The MSL front end runs in the driver's compiler service
    /// and is CPU bound there. On a ten-core machine (four performance, six efficiency
    /// cores), 200 cold Demon's Souls computes took 14.5-15.4 s with six requests in flight,
    /// 16.8 s with five, 18.6-26.5 s with four and 44 s with two, and eight or more were
    /// slower again (ShaderCompileBench, machine otherwise idle).
    /// </summary>
    /// <summary>Programs that failed to compile this start, for the warm-up panel.</summary>
    internal static int FailedPrograms => Volatile.Read(ref _failed) + Volatile.Read(ref _graphicsFailed);

    // SHARPEMU_METAL_V2_COMPILE_WORKERS=<n> overrides it (also the library compile pool, MetalLibraryCompilePool): a title
    // with thousands of large programs to compile cold (one title, ~150 KB of MSL each) keeps more cores busy.
    internal static int WorkerCount { get; } =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_COMPILE_WORKERS"), out var workers) && workers > 0
            ? Math.Min(workers, Environment.ProcessorCount)
            : DefaultWorkerCount(Environment.ProcessorCount, MetalHostMemory.Physical);

    /// <summary>
    /// Three fifths of the cores, as measured above. Six at most was the measured machine's: one with more cores and the
    /// memory for it runs more, a compile for each four gigabytes (a library of a few megabytes of MSL takes the compiler
    /// service about one).
    /// </summary>
    internal static int DefaultWorkerCount(int processors, ulong memoryBytes) =>
        Math.Clamp(processors * 3 / 5, 1, Math.Max(6, (int)Math.Min(memoryBytes >> 32, 64)));

    /// <summary>The list the shader cache records into; null while prewarm is off.</summary>
    public static ShaderPrewarmList? List => Volatile.Read(ref _list);

    /// <summary>The list the shader cache records its vertex and pixel programs into; null while prewarm is off.</summary>
    public static GraphicsPrewarmList? Graphics => Volatile.Read(ref _graphics);

    /// <summary>
    /// Decides the prewarm once per session, off the caller's thread: loading the list
    /// reads a file that can run to megabytes. The gate holds the guest until then.
    /// </summary>
    public static void Start(nint device)
    {
        lock (_startGate)
        {
            if (_startRequested)
            {
                return;
            }

            _startRequested = true;
        }

        TranslateAsTheGameDoes();
        Gate.Begin();
        MetalCompileThread.Start("SharpEmu Metal v2 shader prewarm", SharpEmu.HLE.Host.HostThreadQos.UserInitiated, () =>
        {
            try
            {
                bool started;
                try
                {
                    started = StartCore(device);
                }
                finally
                {
                    // The work queue and the static precompile hold what they still need of them.
                    List?.ReleaseLoaded();
                    Graphics?.ReleaseLoaded();
                }

                if (!started && !CompletePrecompile())
                {
                    Gate.SetRunning(false);
                }
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine($"[LOADER][WARN] Shader prewarm could not start: {exception.Message}");
                if (!CompletePrecompile())
                {
                    Gate.SetRunning(false);
                }
            }
        });
    }

    /// <summary>
    /// Sets the process-wide translation switches the command stream sets, before the
    /// prewarm translates anything: what the prewarm makes must be what the game's draws
    /// ask for (the pixel programs' mip-statistics recording, portable buffers).
    /// </summary>
    internal static void TranslateAsTheGameDoes() => MetalRenderHost.ApplyTranslationSwitches();

    private static bool StartCore(nint device)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_SHADER_PREWARM") == "0")
        {
            return false;
        }

        var directory = SharpEmuPaths.UserPath(
            "pipeline_cache", SanitizeTitleId(VideoOutBackendServices.GetApplicationTitleId()), "metal-v2");
        var compiler = GuestGpu.Current;
        var stamp = Stamp(compiler, device);
        _stableImageLimits = MetalStableImageLimits.Of(device);
        // Seeded before the compute prewarm or the game plans a shader.
        MetalDeviceDataLoadsStore.Open(directory, stamp);
        // Loaded before the gate lets the game go, so every module the game creates
        // finds the graphics libraries queued; they compile once the computes the guest is
        // held for are done.
        MetalLibraryPrewarm.Open(directory, device, stamp);
        var graphics = OpenGraphics(directory, stamp);
        // Programs the game has not drawn yet, behind everything above (MetalStaticPrecompile).
        MetalStaticPrecompile.Start(device, directory, stamp, compiler);
        if (ShaderPrewarmList.Open(directory) is not { } list)
        {
            BeginLibraries();
            return false;
        }

        _prewarmedShaderIdentities = new ConcurrentDictionary<string, byte>(StringComparer.Ordinal);
        _runtimeComputeIdentities = new ConcurrentDictionary<string, byte>(StringComparer.Ordinal);
        Volatile.Write(ref _list, list);
        if (list.LoadedComputeCount == 0 && graphics.Count == 0)
        {
            list.WriteStamp(stamp);
            _finished = true;
            BeginLibraries();
            return false;
        }

        // Progress is kept under the translation cache's stamp, not the prewarm stamp alone: a program finished under
        // other translators was translated into their translations folder (MetalTranslationCache), and resuming past it
        // would leave it untranslated in this build's until the next full prewarm. This backend's code is part of it
        // too: it names the libraries (MetalBinaryArchive.LibraryKey) and chooses the flags a record is planned with.
        var progressStamp = MetalTranslationCache.Stamp(compiler, device) + "|" + StampPart(typeof(MetalShaderPrewarm));
        var pending = PendingComputes(list, progressStamp, out var resumed);
        var started = Stopwatch.GetTimestamp();
        var ready = TakeReady(pending, directory, progressStamp, device);
        if (ready.Count != 0)
        {
            Console.Error.WriteLine(
                $"[LOADER][INFO] Shader prewarm: {ready.Count} of {ready.Count + pending.Count} recorded computes have their translation and " +
                $"library on disk (checked in {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} ms).");
            PrepareReady(ready, compiler, device);
        }

        if (pending.Count == 0 && graphics.Count == 0)
        {
            Finish(list, stamp, started);
            return false;
        }

        var linkedDirectory = Path.Combine(directory, "linked");
        // The hold-until-done and precompile modes hold the guest for every record, linked ones too (upstream's
        // SHARPEMU_PREWARM_LINKED=all); the default holds for every other record and compiles the linked ones behind
        // the game (OrderComputes).
        var ordered = OrderComputes(pending, Precompile, list.ReadFirstFrameComputes, LinkedPrewarmOrder.IsLinked,
            linked => LinkedPrewarmOrder.Order(linked, static item => item.Record, list, linkedDirectory), out var heldComputes);
        var orderedGraphics = HoldFirstGraphics(
            graphics, HoldsForEveryCompute ? null : _graphics?.ReadFirstFrame(), out var heldGraphics);
        var held = heldComputes + heldGraphics;
        var total = pending.Count + graphics.Count;
        // The default mode with linked records pending: the guest goes once the rest is compiled and the library list
        // after it (ReleaseHeld), not once the linked records are done too; Finish then only logs (see ReleasesBeforeFinish).
        var releasesBeforeFinish = ReleasesBeforeFinish(Precompile, held, total);
        Volatile.Write(ref _linkedBehind, releasesBeforeFinish ? total - held : 0);
        Volatile.Write(ref _releasesBeforeFinish, releasesBeforeFinish);
        // What the guest is held for first, then what the game needs soonest: the graphics
        // libraries of its scenes, then the computes it was not held for.
        var work = new ConcurrentQueue<PrewarmWork>(
            orderedGraphics.Where(item => item.Held).Select(item => new PrewarmWork(item.Item, null, null, true))
                .Concat(ordered.Where(item => item.Held).Select(item => new PrewarmWork(null, item.Record, item.Code, true)))
                .Concat(orderedGraphics.Where(item => !item.Held).Select(item => new PrewarmWork(item.Item, null, null, false)))
                .Concat(ordered.Where(item => !item.Held).Select(item => new PrewarmWork(null, item.Record, item.Code, false))));
        var workerCount = WorkerCount;
        var remaining = workerCount;
        var done = 0;
        Gate.SetTotal(held);
        Gate.SetPrograms(heldComputes, heldGraphics);
        if (Precompile.HoldsUntilComplete)
        {
            // Counts what the guest is held for, as Advance does: every record in the hold-until-done and precompile-only
            // modes, every one but the linked records in the default.
            Precompile.BeginPhase("programs", held);
        }

        Console.Error.WriteLine(
            $"[LOADER][INFO] Shader prewarm started: compute={pending.Count} graphics={graphics.Count} held={held} " +
            $"resumed={resumed} replanned={list.LoadedComputes().Count(item => IsReplanned(list, item.Record))} workers={workerCount}");
        if (held > 0)
        {
            Gate.SetRunning(true);
        }
        else if (!releasesBeforeFinish)
        {
            Gate.SetRunning(false);
            MetalLibraryPrewarm.Begin();
        }

        // else: the default mode with only linked records pending; the gate stays undecided (held) until ReleaseHeld
        // below, after the workers start, has compiled the library list.

        var threads = new MetalCompileThread[workerCount];
        for (var index = 0; index < workerCount; index++)
        {
            // UserInitiated while the guest is held for these compiles: the driver's compiler
            // service runs a request at the requester's class, and from below-normal threads
            // each compile took about a fifth longer even on an idle machine
            // (ShaderCompileBench, 200 cold Demon's Souls computes) and fell far behind under
            // load from other processes. The computes the guest is not held for compile at
            // Utility (see the loop below).
            threads[index] = MetalCompileThread.Create($"SharpEmu shader prewarm {index}", SharpEmu.HLE.Host.HostThreadQos.UserInitiated, () =>
            {
                var lowered = false;
                while (!work.IsEmpty && !Stops() && work.TryDequeue(out var item))
                {
                    if (item.Graphics is { } graphicsItem)
                    {
                        // A library the game takes waits for it, so these keep normal priority
                        // (see MetalLibraryPrewarm).
                        PrewarmGraphicsLibrary(graphicsItem, compiler);
                    }
                    else
                    {
                        if (!item.Held || Gate.InBackground)
                        {
                            // The guest runs again: what is left compiles behind its threads.
                            if (!lowered)
                            {
                                lowered = true;
                                if (Gate.InBackground)
                                {
                                    // Let go early: the libraries its scenes ask for go first now (YieldToTheGame).
                                    MetalLibraryPrewarm.Begin();
                                }

                                Thread.CurrentThread.Priority = ThreadPriority.BelowNormal;
                                _onUtilityThread = MetalCompileThread.ApplyToCurrent(SharpEmu.HLE.Host.HostThreadQos.Utility);
                            }

                            YieldToTheGame();
                        }

                        // A linked record the guest is not held for is background work: it waits for the
                        // admission of linked compiles (MetalLinkedCompileAdmission); a held one does not.
                        if (PrewarmComputePipeline(item.Compute!, item.Code!, compiler, device,
                                backgroundLinked: (!item.Held || Gate.InBackground) && LinkedPrewarmOrder.IsLinked(item.Compute!)))
                        {
                            _completed.Enqueue(ShaderPrewarmList.Identity(item.Compute!));
                        }
                        else
                        {
                            _turnedAway = true;
                        }
                    }

                    if (item.Held)
                    {
                        if (item.Graphics is not null)
                        {
                            Gate.AdvanceGraphics();
                        }
                        else
                        {
                            Gate.AdvanceCompute();
                        }
                    }

                    if (item.Held && Precompile.HoldsUntilComplete)
                    {
                        Precompile.Advance();
                    }

                    // Exactly once: only the worker whose Advance reaches held gets here.
                    if (item.Held && Gate.Advance() == held && held < total)
                    {
                        if (releasesBeforeFinish)
                        {
                            // The default mode: the linked records left compile behind the game on the other workers,
                            // at Utility and after the library list (YieldToTheGame); Finish, once they are done, only logs.
                            Console.Error.WriteLine(string.Create(
                                System.Globalization.CultureInfo.InvariantCulture,
                                $"[LOADER][INFO] Shader prewarm: the {held} recorded programs are ready after " +
                                $"{Stopwatch.GetElapsedTime(started).TotalSeconds:F1}s; the other {total - held} (linked) compile while the game runs."));
                            ReleaseHeld();
                        }
                        else
                        {
                            CompactHeap();
                            Gate.SetRunning(false);
                            // The graphics libraries of past sessions go ahead of the computes
                            // the guest was not held for (see YieldToTheGame).
                            MetalLibraryPrewarm.Begin();
                            Console.Error.WriteLine(string.Create(
                                System.Globalization.CultureInfo.InvariantCulture,
                                $"[LOADER][INFO] Shader prewarm: the {held} programs of the first frame are ready after " +
                                $"{Stopwatch.GetElapsedTime(started).TotalSeconds:F1}s; the other {total - held} compile while the game runs."));
                        }
                    }

                    if (Interlocked.Increment(ref done) % PrewarmProgressBatch == 0)
                    {
                        FlushProgress(list, progressStamp);
                    }
                }

                if (!work.IsEmpty)
                {
                    _turnedAway = true;
                }

                FlushProgress(list, progressStamp);
                if (Interlocked.Decrement(ref remaining) == 0)
                {
                    Finish(list, stamp, started);
                }
            });
        }

        Volatile.Write(ref _threads, threads);
        foreach (var thread in threads)
        {
            thread.Start();
        }

        if (held == 0 && releasesBeforeFinish)
        {
            // Nothing but linked records pending: the library list holds the guest, then it goes. Finish may already
            // have run (it only logs then).
            ReleaseHeld();
        }

        return true;
    }

    /// <summary>SHARPEMU_METAL_V2_GRAPHICS_PREWARM=0 neither records graphics programs nor translates them again.</summary>
    private static readonly bool GraphicsPrewarmDisabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GRAPHICS_PREWARM") == "0";

    private readonly record struct PrewarmWork(
        GraphicsPrewarmList.Item? Graphics, ComputePrewarmRecord? Compute, ShaderCodeCapture? Code, bool Held);

    /// <summary>
    /// The recorded graphics programs this start translates again and compiles the libraries
    /// of: all of them when the translator changed since a prewarm last finished, or when the
    /// library list no longer holds what that prewarm made of them (a list moved or pruned);
    /// none while the library list is whole, which compiles its own sources. The list is
    /// opened either way, so the session records into it.
    /// </summary>
    private static IReadOnlyList<GraphicsPrewarmList.Item> OpenGraphics(string directory, string stamp)
    {
        if (GraphicsPrewarmDisabled || !MetalLibraryPrewarm.Active || GraphicsPrewarmList.Open(directory) is not { } graphics)
        {
            return [];
        }

        Volatile.Write(ref _graphics, graphics);
        if (graphics.LoadedCount == 0)
        {
            return [];
        }

        if (graphics.ReadComplete() is { } complete &&
            complete.Stamp == stamp &&
            MetalLibraryPrewarm.ListedSources >= Math.Min(complete.Libraries, MetalLibraryPrewarm.MaxEntries))
        {
            return [];
        }

        _graphicsKeys = new ConcurrentDictionary<ulong, byte>();
        _graphicsRan = true;
        return graphics.Loaded();
    }

    /// <summary>
    /// The graphics programs in the order the prewarm translates them, and how many from the
    /// front the guest is held for: those the last session created before its first frame,
    /// then the rest in the order they were first used. With no first-frame list yet, every
    /// one is held for.
    /// </summary>
    internal static List<(GraphicsPrewarmList.Item Item, bool Held)> HoldFirstGraphics(
        IReadOnlyList<GraphicsPrewarmList.Item> items,
        IReadOnlySet<ulong>? firstFrame,
        out int held)
    {
        if (firstFrame is null)
        {
            held = items.Count;
            return items.Select(item => (item, true)).ToList();
        }

        var ordered = new List<(GraphicsPrewarmList.Item, bool)>(items.Count);
        ordered.AddRange(items.Where(item => firstFrame.Contains(item.Identity)).Select(item => (item, true)));
        held = ordered.Count;
        ordered.AddRange(items.Where(item => !firstFrame.Contains(item.Identity)).Select(item => (item, false)));
        return ordered;
    }

    // Translates one recorded graphics program and compiles its library into the library list's
    // slots, where the module the game creates for it takes it from.
    private static void PrewarmGraphicsLibrary(in GraphicsPrewarmList.Item item, IGuestGpuBackend compiler)
    {
        if (!ShaderPrewarmCompiler.TryCompileGraphicsPrewarm(
                item, compiler, _stableImageLimits, out var compiled, out var error, out var stale, MetalRenderHost.BindlessHeapEnabled,
                MetalRenderHost.SampleLocationsPerDrawDefault))
        {
            // Recorded by a session under the other image binding policy (another budget, or a plan the admission rule now
            // decides the other way); the session records this one's anew.
            if (stale)
            {
                Interlocked.Increment(ref _graphicsStale);
                return;
            }

            NoteGraphicsFailure(error);
            return;
        }

        if (compiled is not MetalCompiledGuestShader metal)
        {
            NoteGraphicsFailure($"the compiler produced {compiled?.GetType().Name ?? "nothing"}, not MSL");
            return;
        }

        var shader = metal.Shader;
        _graphicsKeys!.TryAdd(MetalLibraryPrewarm.Key(shader.Source, shader.UsesPerVertexInputs), 0);
        if (MetalLibraryPrewarm.Offer(shader.Source, shader.UsesPerVertexInputs))
        {
            Interlocked.Increment(ref _graphicsCompiled);
        }
    }

    // The stable image budget this start's live host answers (MetalStableImageLimits.Of of the prewarm's device).
    private static SharpEmu.ShaderCompiler.Resources.StableImageDescriptorLimits _stableImageLimits;

    // Graphics records made under another stable image budget, not translated.
    private static int _graphicsStale;

    // Compute records made under the other stable image binding policy (their specialization's StableImageBindings is
    // not the plan's under this host's budget): refused before translation, like stale graphics records, and not counted
    // as failures; the session records them anew under this policy.
    private static int _computeStale;

    internal static int ComputeStale => Volatile.Read(ref _computeStale);

    internal static int ComputeFailed => Volatile.Read(ref _failed);

    // A compute record the prewarm could not compile: stale when its specialization follows the other image binding
    // policy (ResourceMaterializer.ImageBindingPolicyMismatch) or was recorded before its storage image table became a
    // fixed dense one (FixedStorageTableMissing, which names the access), a failure otherwise.
    internal static void NoteComputeRefusal(ComputePrewarmRecord record, string error)
    {
        if (error == SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.ImageBindingPolicyMismatch ||
            error.StartsWith(SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.FixedStorageTableMissing, StringComparison.Ordinal))
        {
            Interlocked.Increment(ref _computeStale);
            return;
        }

        NoteFailure(record, error);
    }

    private static void NoteGraphicsFailure(string error)
    {
        if (Interlocked.Increment(ref _graphicsFailed) <= MaxLoggedPrewarmFailures)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Graphics prewarm failed: error={error}");
        }
    }

    /// <summary>
    /// The recorded computes this start compiles: every one, but those an interrupted
    /// prewarm under the same stamp already finished. A current stamp does not skip the
    /// rest. The libraries land in macOS's per-app Metal shader cache, which the OS caps
    /// and evicts by itself while other titles and builds under the same bundle fill it,
    /// so a finished prewarm says nothing about what the cache still holds. Skipping on
    /// the stamp left Demon's Souls, after an eviction, compiling every compute library
    /// cold on the GPU worker at its first dispatch, drawing nothing for about 100 s.
    /// A library the cache still holds compiles in milliseconds, and a warm prewarm
    /// finishes before the game reaches its splash hold.
    /// </summary>
    internal static List<(ComputePrewarmRecord Record, ShaderCodeCapture Code)> PendingComputes(
        ShaderPrewarmList list,
        string stamp,
        out int resumed)
    {
        var completed = list.ReadProgress(stamp);
        resumed = completed.Count;
        return list.LoadedComputes()
            .Where(item => !completed.Contains(ShaderPrewarmList.Identity(item.Record)) && !IsReplanned(list, item.Record))
            .ToList();
    }

    // A record of the plan its program had until the game showed it another way: until its image tables proved to need heap
    // records (ShaderProgramCache.PreferHeapRecords), or its buffers to place their records in several ways
    // (ShaderProgramCache.ReadBufferFlags). Every later session plans the program the new way from the start, and nothing
    // asks for the module this record describes again. One title's list held 205 of the first kind, a third of all the source
    // it had to compile.
    internal static bool IsReplanned(ShaderPrewarmList list, ComputePrewarmRecord record) =>
        (!record.PreferHeapRecords && MetalRenderHost.BindlessHeapEnabled &&
            list.PrefersHeapRecords(record.Hash, record.CodeSize, record.ContinuationAddressOffset)) ||
        (!record.ReadsBufferFlags() && PortableBufferWord.RuntimeFlagsEnabled &&
            list.ReadsBufferFlags(record.Hash, record.CodeSize, record.ContinuationAddressOffset));

    /// <summary>
    /// Every recorded compute and graphics program holds the guest unless
    /// SHARPEMU_SHADER_PREWARM_HOLD=first (MetalShaderPrecompile): then only those of the
    /// first frame do. Linked computes hold it only in the hold-until-done and precompile-only
    /// modes (MetalShaderPrecompile.HoldsForLinked, OrderComputes).
    /// </summary>
    private static readonly bool HoldsForEveryCompute = MetalShaderPrecompile.Current.HoldsUntilComplete;

    private static MetalShaderPrecompile Precompile => MetalShaderPrecompile.Current;

    // Set by StartCore before its workers start: the default mode's linked records compile behind the game, so the guest
    // goes before Finish (ReleaseHeld), and how many records that leaves behind it.
    private static bool _releasesBeforeFinish;
    private static int _linkedBehind;

    /// <summary>
    /// The pending computes in the order the prewarm compiles them and which hold the guest, as the mode asks: in the
    /// default every record but the linked ones (those compile last, in the linked lane's order, the guest not held for
    /// them), in the hold-until-done and precompile-only modes every record, and with SHARPEMU_SHADER_PREWARM_HOLD=first
    /// those of the first frame (read only in that mode) but the linked ones.
    /// </summary>
    internal static List<(ComputePrewarmRecord Record, ShaderCodeCapture Code, bool Held)> OrderComputes(
        IReadOnlyList<(ComputePrewarmRecord Record, ShaderCodeCapture Code)> pending,
        MetalShaderPrecompile precompile,
        Func<IReadOnlyList<ulong>?> firstFrame,
        Func<ComputePrewarmRecord, bool> isLinked,
        Func<IReadOnlyList<(ComputePrewarmRecord Record, ShaderCodeCapture Code)>, IEnumerable<(ComputePrewarmRecord Record, ShaderCodeCapture Code)>> orderLinked,
        out int held) =>
        HoldFirstLinkedLast(pending, precompile.HoldsUntilComplete ? null : firstFrame(),
            precompile.HoldsForLinked ? static _ => false : isLinked, orderLinked, out held);

    /// <summary>
    /// Whether the guest goes once the <paramref name="held"/> records and the library list after them are compiled,
    /// before the rest of the <paramref name="total"/> (the linked records) and Finish: the default mode with linked
    /// records pending. The hold-until-done and precompile-only modes hold for every record (held equals total there), and
    /// SHARPEMU_SHADER_PREWARM_HOLD=first lets the guest go at its first frame's records with the library list behind it.
    /// </summary>
    internal static bool ReleasesBeforeFinish(MetalShaderPrecompile precompile, int held, int total) =>
        precompile.HoldsUntilComplete && !precompile.HoldsForLinked && held < total;

    /// <summary>
    /// The default mode's release, once what it holds the guest for is compiled: the library list compiled while the guest
    /// is still held (BeginLibraries), the summary, then the guest goes. Called once per session: by Finish, or, with linked
    /// records pending (ReleasesBeforeFinish), by the worker that compiled the last held record (or StartCore when none is
    /// held), and Finish then does not.
    /// </summary>
    private static void ReleaseHeld()
    {
        BeginLibraries();
        if (!CompletePrecompile())
        {
            CompactHeap();
            Gate.SetRunning(false);
        }
    }

    // Translating a large game's list leaves gigabytes of garbage and holes (7 GB of heap for 3 in use). Gone before the game
    // goes on, while nobody sees the pause.
    private static void CompactHeap()
    {
        if (!Gate.InBackground)
        {
            ManagedHeapRelief.Shared.CompactBeforeTheGame();
        }
    }

    /// <summary>
    /// Starts the library list behind the game, or, in the hold-until-done and precompile-only
    /// modes, compiles it to completion while the guest is still held (MetalShaderPrecompile).
    /// </summary>
    private static void BeginLibraries()
    {
        if (!Precompile.HoldsUntilComplete || Gate.InBackground)
        {
            MetalLibraryPrewarm.Begin();
            return;
        }

        var sources = MetalLibraryPrewarm.ListedSources;
        if (sources == 0)
        {
            return;
        }

        Gate.SetTotal(sources, MetalWarmupPhase.Libraries);
        Gate.SetRunning(true);
        Precompile.BeginPhase("libraries", sources);
        MetalLibraryPrewarm.Precompile(() =>
        {
            Gate.Advance();
            Precompile.Advance();
        });
    }

    /// <summary>
    /// The precompile modes' end, once everything is compiled: the summary and, for
    /// precompile-only, the session's close. True when the guest stays held because the
    /// session is closing.
    /// </summary>
    private static bool CompletePrecompile()
    {
        if (Precompile.HoldsForStatic && !Precompile.Completed)
        {
            // The programs only found in the game's files come last.
            MetalStaticPrecompile.WaitForCompletion();
        }

        return Precompile.Complete(
            $"computes={Volatile.Read(ref _compiled)} compute_failed={Volatile.Read(ref _failed)} " +
            $"graphics_libraries={Volatile.Read(ref _graphicsCompiled)} graphics_failed={Volatile.Read(ref _graphicsFailed)} " +
            $"graphics_stale={Volatile.Read(ref _graphicsStale)} compute_stale={Volatile.Read(ref _computeStale)} " +
            $"libraries_held={MetalLibraryPrewarm.HeldLibraries} linked_behind={Volatile.Read(ref _linkedBehind)} " +
            $"{MetalStaticPrecompile.Describe()}");
    }

    /// <summary>
    /// The pending computes in the order the prewarm compiles them, and how many from the
    /// front the guest is held for: those the last session created before its first frame
    /// (in the first-frame list's recorded order, ShaderPrewarmList.ReadFirstFrameComputes,
    /// whatever order the pending ones come in), then the rest in pending order (LoadedComputes:
    /// the soonest needed first). With no first-frame list yet, every one is held for, in
    /// pending order. Demon's Souls records some 1400 computes
    /// across its scenes and creates about a hundred before its first frame; a cold start
    /// held it for all of them, 126 s at the splash screen (run 20261017-075343-ds-base-boot),
    /// while the rest can compile behind the logos and the intro.
    /// </summary>
    /// <summary>
    /// HoldFirst over the records without linked callees, then the linked records (ComputePrewarmRecord with callees), which
    /// the guest is never held for, in upstream's linked lane order (LinkedPrewarmOrder, as
    /// VulkanVideoPresenter.StartLinkedPrewarm compiles them on its background lane): a linked permutation is a whole-module
    /// compile that can take far longer than an ordinary compute (records x callee size), the session serves the caller's
    /// dispatches from a ready permutation or links its kept callees itself meanwhile, and the permutation a session asks
    /// for first goes first.
    /// </summary>
    internal static List<(ComputePrewarmRecord Record, ShaderCodeCapture Code, bool Held)> HoldFirstLinkedLast(
        IReadOnlyList<(ComputePrewarmRecord Record, ShaderCodeCapture Code)> pending,
        IReadOnlyList<ulong>? firstFrame,
        Func<ComputePrewarmRecord, bool> isLinked,
        Func<IReadOnlyList<(ComputePrewarmRecord Record, ShaderCodeCapture Code)>, IEnumerable<(ComputePrewarmRecord Record, ShaderCodeCapture Code)>> orderLinked,
        out int held)
    {
        var ordered = HoldFirst(pending.Where(item => !isLinked(item.Record)).ToList(), firstFrame, out held);
        var linked = pending.Where(item => isLinked(item.Record)).ToList();
        if (linked.Count != 0)
        {
            ordered.AddRange(orderLinked(linked).Select(static item => (item.Record, item.Code, false)));
        }

        return ordered;
    }

    internal static List<(ComputePrewarmRecord Record, ShaderCodeCapture Code, bool Held)> HoldFirst(
        IReadOnlyList<(ComputePrewarmRecord Record, ShaderCodeCapture Code)> pending,
        IReadOnlyList<ulong>? firstFrame,
        out int held)
    {
        if (firstFrame is null)
        {
            held = pending.Count;
            return pending.Select(item => (item.Record, item.Code, true)).ToList();
        }

        var rank = new Dictionary<ulong, int>(firstFrame.Count);
        for (var index = 0; index < firstFrame.Count; index++)
        {
            rank.TryAdd(firstFrame[index], index);
        }

        var ordered = new List<(ComputePrewarmRecord, ShaderCodeCapture, bool)>(pending.Count);
        // OrderBy is stable: a pending duplicate of one identity keeps its pending order.
        ordered.AddRange(pending
            .Select(item => (Item: item, Rank: rank.TryGetValue(ShaderPrewarmList.Identity(item.Record), out var at) ? at : -1))
            .Where(entry => entry.Rank >= 0)
            .OrderBy(entry => entry.Rank)
            .Select(entry => (entry.Item.Record, entry.Item.Code, true)));
        held = ordered.Count;
        ordered.AddRange(pending
            .Where(item => !rank.ContainsKey(ShaderPrewarmList.Identity(item.Record)))
            .Select(item => (item.Record, item.Code, false)));
        return ordered;
    }

    private static long _yieldedTicks;
    private static int _runtimeFirst;

    /// <summary>
    /// The game starts compiling a shader module of its own: from here until it is built,
    /// every prewarm compile not yet started waits (MetalCompileScheduler).
    /// </summary>
    public static void GameCompileStarted() => MetalCompileScheduler.Shared.RuntimeStarted();

    /// <summary>The game's shader module compile is done.</summary>
    public static void GameCompileDone() => MetalCompileScheduler.Shared.RuntimeDone();

    /// <summary>
    /// Holds a compute the guest is not held for while the graphics libraries of past
    /// sessions compile, so those go first; the game's own compiles hold every prewarm
    /// compile back through MetalCompileScheduler. A cold start that let the guest go after
    /// its first frame's computes had its GPU worker wait 120 s in one stretch for the
    /// logos' graphics libraries while 1500 computes compiled in the background
    /// (run 20261017-095415-ds-sc-cold2).
    /// </summary>
    private static void YieldToTheGame()
    {
        if (!MetalLibraryPrewarm.Running)
        {
            return;
        }

        var started = Stopwatch.GetTimestamp();
        while (!Stops() && MetalLibraryPrewarm.Running)
        {
            Thread.Sleep(2);
        }

        Interlocked.Add(ref _yieldedTicks, Stopwatch.GetTimestamp() - started);
    }

    /// <summary>The guest presented its first frame: what it created until now is what the next start holds it for.</summary>
    public static void NoteFirstGuestFrame()
    {
        List?.WriteFirstFrameComputes();
        Graphics?.WriteFirstFrame();
    }

    // SHARPEMU_SLOW_COMPILE_DIR=<dir>: the MSL of each compute a compile or a wait on one took seconds over, for compiling
    // it again offline.
    private static readonly string? SlowCompileDirectory = Environment.GetEnvironmentVariable("SHARPEMU_SLOW_COMPILE_DIR");

    private static void DumpSlowSource(MetalCompiledGuestShader shader)
    {
        if (SlowCompileDirectory is null || shader.Shader.Source.Length == 0)
        {
            return;
        }

        try
        {
            Directory.CreateDirectory(SlowCompileDirectory);
            File.WriteAllText(Path.Combine(SlowCompileDirectory, $"{Identity(shader)}.metal"), shader.Shader.Source);
        }
        catch (IOException)
        {
        }
    }

    /// <summary>
    /// Waits while the prewarm compiles this module's source, so a dispatch that comes for
    /// a compute the background prewarm has in hand takes its cached library instead of
    /// starting the same front-end compile a second time. Not while that compile is held back
    /// behind the game's others (<see cref="MetalAwaitedCompile"/>).
    /// </summary>
    public static void WaitWhileCompiling(MetalCompiledGuestShader shader)
    {
        if (_finished || _inFlight.IsEmpty)
        {
            return;
        }

        if (_inFlight.TryGetValue(Identity(shader), out var compiling) && !compiling.IsOver &&
            !_utilityCompiles.ContainsKey(compiling))
        {
            var started = Stopwatch.GetTimestamp();
            if (!compiling.Wait(10_000))
            {
                // A compile the game waits on for this long holds the frame (and every packet behind it).
                Console.Error.WriteLine(
                    $"[METAL-V2][PREWARM-WAIT] a compute's library waits >10 s on the prewarm compiling it: payload={Identity(shader)} " +
                    $"entry={shader.Shader.EntryPoint} source_chars={shader.Shader.Source.Length}");
                DumpSlowSource(shader);
                compiling.Wait();
            }

            MetalCompileScheduler.NotePrewarmWait(Stopwatch.GetTimestamp() - started);
        }
    }

    private static void FlushProgress(ShaderPrewarmList list, string stamp)
    {
        var batch = new List<ulong>();
        while (_completed.TryDequeue(out var identity))
        {
            batch.Add(identity);
        }

        list.AppendProgress(stamp, batch);
        _index?.Flush();
    }

    // The translators' code, not their build: every commit gives every assembly a new
    // module version id, and keying on it threw away the library list and the learned
    // device data loads at the first start after any commit (AssemblyCodeIdentity).
    private static string StampPart(Type type) => AssemblyCodeIdentity.Of(type.Assembly);

    // The translators decide the MSL; the device and the OS decide what the driver's
    // compiler makes of it.
    internal static string Stamp(IGuestGpuBackend compiler, nint device) =>
        string.Join(
            '|',
            StampPart(typeof(Gen5ShaderTranslator)),
            StampPart(typeof(Gen5MslTranslator)),
            compiler.GetType().FullName,
            MslMathMode.Identity(MslMathMode.Default),
            // The switches decide the MSL as the translators do; what is stored under this stamp
            // and not keyed by source text (the static precompile's finished units) follows them.
            MetalRenderHost.TranslationSwitchStamp,
            // The stable image budget decides which specializations a session asks for (MetalStableImageLimits).
            MetalStableImageLimits.StampPart(MetalStableImageLimits.Of(device)),
            MetalNative.ReadNsString(MetalNative.Send(device, SelName)),
            RuntimeInformation.OSDescription);

    /// <summary>The identity of a compiled module, for the runtime match count: the hash of
    /// its UTF-8 payload, which the shader keeps instead of the payload itself.</summary>
    public static string Identity(MetalCompiledGuestShader shader) => Identity(shader.PayloadHash);

    private static string Identity(ulong payloadHash) =>
        payloadHash.ToString("X16", System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>
    /// A recorded compute program translated as the live host translates it: the compile flags the host answers
    /// (MetalRenderHost.Prewarm*) and its stable image budget (MetalStableImageLimits.Of of the same device), so the
    /// plan admits stable image bindings exactly when the session's did and the recorded specialization applies.
    /// <paramref name="prepared"/> keeps the decoded program and its resource plan for the session's first use of it
    /// (<see cref="ShaderPrewarmList.Prepared"/>), which then neither decodes nor plans it again; null keeps nothing.
    /// </summary>
    internal static bool TryCompileCompute(ComputePrewarmRecord record, ShaderCodeCapture code, IGuestGpuBackend compiler,
        SharpEmu.ShaderCompiler.Resources.StableImageDescriptorLimits stableImageLimits, PreparedComputePrograms? prepared,
        out IGuestCompiledShader? compiled, out string error, PrewarmTranslation? translation = null) =>
        ShaderPrewarmCompiler.TryCompilePrewarm(
            record,
            code,
            compiler,
            MetalRenderHost.PrewarmSharedInt64Atomics,
            MetalRenderHost.PrewarmExecGuardElision,
            MetalRenderHost.PrewarmSignedZeroInfNanPreserve,
            out compiled,
            out _,
            out error,
            stableImageLimits: stableImageLimits,
            runtimeImageSwizzles: MetalRenderHost.PrewarmRuntimeImageSwizzles,
            nonUniformSampledImageIndexing: MetalRenderHost.PrewarmNonUniformSampledImageIndexing,
            // As the live request carries it (MetalRenderHost's IShaderPipelineHost.MaxComputeSharedMemoryBytes); Metal leaves
            // SubgroupVotesAsBallots, ShaderRoundingModeRteFloat32Supported and TableBlocks at their defaults, as here.
            maxComputeSharedMemoryBytes: SharpEmu.ShaderCompiler.Metal.Gen5MslTranslator.MaxComputeSharedMemoryBytes,
            // As the live dispatch plans it (IShaderPipelineHost.SupportsBindlessHeap): a linked record holds the
            // heap policy it was linked with and is refused under another.
            bindlessHeap: MetalRenderHost.BindlessHeapEnabled,
            prepared: prepared,
            translation: translation);

    /// <summary>
    /// Takes the records out of <paramref name="pending"/> whose results an earlier start of this build kept
    /// (<see cref="ComputePrewarmIndex"/>) and whose translation and library are both still on disk: the prewarm would plan
    /// each again, find its library archived and compile nothing. The others stay.
    /// </summary>
    private static List<(ComputePrewarmRecord Record, ShaderCodeCapture Code, ComputePrewarmResult Result)> TakeReady(
        List<(ComputePrewarmRecord Record, ShaderCodeCapture Code)> pending, string directory, string stamp, nint device)
    {
        if (!ComputePrewarmIndex.Enabled || !SkipsArchived || TranslationCache.KeyPrefix is null ||
            MetalBinaryArchive.For(device) is not { } archive)
        {
            return [];
        }

        var index = ComputePrewarmIndex.Open(
            directory, ComputePrewarmIndex.Stamp(stamp + "|" + ComputeHost(MetalStableImageLimits.Of(device))));
        _index = index;
        // The archive lists its files on its own thread; before it has, it holds nothing.
        if (index.Count == 0 || !archive.WaitLoaded(TimeSpan.FromSeconds(10)))
        {
            return [];
        }

        var ready = SplitReady(pending, index, archive.IsStored, TranslationCache.Holds);
        foreach (var (_, _, result) in ready)
        {
            if (_prewarmedShaderIdentities!.TryAdd(Identity(result.SourceHash), 0))
            {
                _ready++;
            }
            else
            {
                _deduplicated++;
            }
        }

        return ready;
    }

    internal static List<(ComputePrewarmRecord Record, ShaderCodeCapture Code, ComputePrewarmResult Result)> SplitReady(
        List<(ComputePrewarmRecord Record, ShaderCodeCapture Code)> pending, ComputePrewarmIndex index,
        Func<UInt128, bool> hasLibrary, Func<string, bool> hasTranslation)
    {
        var ready = new List<(ComputePrewarmRecord, ShaderCodeCapture, ComputePrewarmResult)>();
        pending.RemoveAll(item =>
        {
            if (!index.TryGet(item.Record, out var result) || !hasLibrary(result.LibraryKey) || !hasTranslation(result.TranslationKey))
            {
                return false;
            }

            ready.Add((item.Record, item.Code, result));
            return true;
        });
        return ready;
    }

    /// <summary>
    /// Decodes and plans the ready programs for the session's first use of each (<see cref="ShaderPrewarmList.Prepared"/>) on
    /// threads of their own at Utility, which the guest does not wait for: until its memory limit is reached, and not the
    /// programs the session has planned by then. Each comes to its translation's key again, which checks the index.
    /// </summary>
    private static void PrepareReady(
        List<(ComputePrewarmRecord Record, ShaderCodeCapture Code, ComputePrewarmResult Result)> ready, IGuestGpuBackend compiler, nint device)
    {
        if (List?.Prepared is not { } prepared) return;
        var work = new ConcurrentQueue<(ComputePrewarmRecord Record, ShaderCodeCapture Code, ComputePrewarmResult Result)>(ready);
        var remaining = Math.Max(1, WorkerCount / 2);
        var started = Stopwatch.GetTimestamp();
        var planned = 0;
        _prepareThreads = Enumerable.Range(0, remaining).Select(index => MetalCompileThread.Start(
            $"SharpEmu shader prepare {index}", SharpEmu.HLE.Host.HostThreadQos.Utility, () =>
            {
                while (!_stopping && !prepared.Full && work.TryDequeue(out var item))
                {
                    if (prepared.WasMissed(item.Record.Hash, item.Record.CodeSize)) continue;
                    var learned = ComputePrewarmIndex.LearnedLoads(item.Record.Hash);
                    var translation = new PrewarmTranslation { PlanOnly = true };
                    var good = TryCompileCompute(item.Record, item.Code, compiler, MetalStableImageLimits.Of(device), prepared, out _,
                        out var error, translation);
                    Interlocked.Increment(ref planned);
                    // Loads learned meanwhile change the plan, not the index.
                    if ((!good || translation.Key != item.Result.TranslationKey) &&
                        learned == ComputePrewarmIndex.LearnedLoads(item.Record.Hash))
                    {
                        Console.Error.WriteLine(
                            $"[LOADER][WARN] Shader prewarm results dropped: cs=0x{item.Record.Hash:X16} is not what they say " +
                            $"({(good ? "another translation" : error)}); the next start plans every program again.");
                        _index?.Discard();
                    }
                }

                if (Interlocked.Decrement(ref remaining) == 0)
                {
                    Console.Error.WriteLine(
                        $"[LOADER][INFO] Shader prepare done: planned={planned} of {ready.Count} prepared={prepared.Count} " +
                        $"prepared_mb={prepared.RetainedBytes >> 20} full={(prepared.Full ? 1 : 0)} " +
                        $"ms={Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0}");
                }
            })).ToArray();
    }

    private static MetalCompileThread[] _prepareThreads = [];

    /// <summary>What the live host answers a compute program's plan and request, as <see cref="TryCompileCompute"/> passes it:
    /// a program predicted under other answers (StaticShaderPlanner) is not the one a dispatch asks for.</summary>
    internal static ShaderCorpusHostFlags ComputeHost(SharpEmu.ShaderCompiler.Resources.StableImageDescriptorLimits stableImageLimits) => new()
    {
        SharedInt64Atomics = MetalRenderHost.PrewarmSharedInt64Atomics,
        ExecGuardElision = MetalRenderHost.PrewarmExecGuardElision,
        SignedZeroInfNanPreserve = MetalRenderHost.PrewarmSignedZeroInfNanPreserve,
        RuntimeImageSwizzles = MetalRenderHost.PrewarmRuntimeImageSwizzles,
        NonUniformSampledImageIndexing = MetalRenderHost.PrewarmNonUniformSampledImageIndexing,
        ComputeImageLimits = stableImageLimits,
        GraphicsImageLimits = stableImageLimits,
        BindlessHeap = MetalRenderHost.BindlessHeapEnabled,
    };

    // False when a stop turned the record away before its compile: it is not done, and the next start takes it.
    private static bool PrewarmComputePipeline(
        ComputePrewarmRecord record,
        ShaderCodeCapture code,
        IGuestGpuBackend compiler,
        nint device,
        bool backgroundLinked = false)
    {
        var learned = ComputePrewarmIndex.LearnedLoads(record.Hash);
        var translation = new PrewarmTranslation();
        if (!TryCompileCompute(record, code, compiler, MetalStableImageLimits.Of(device), List?.Prepared, out var compiled, out var error,
                translation))
        {
            NoteComputeRefusal(record, error);
            return true;
        }

        if (compiled is not MetalCompiledGuestShader metal)
        {
            NoteFailure(record, $"the compiler produced {compiled?.GetType().Name ?? "nothing"}, not MSL");
            return true;
        }

        // Records that differ only in what the plan never reads translate to the same
        // MSL; about half of Demon's Souls' 1389 recorded computes repeat another one's
        // source, and a cold start compiled each copy again, side by side with the first.
        var identity = Identity(metal);
        if (translation.Key is { } translationKey)
        {
            _index?.Add(record, learned, new ComputePrewarmResult(
                MetalBinaryArchive.LibraryKey(metal.Shader.Source, metal.Shader.UsesPerVertexInputs), metal.PayloadHash, translationKey));
        }

        if (!_prewarmedShaderIdentities!.TryAdd(identity, 0))
        {
            Interlocked.Increment(ref _deduplicated);
            return true;
        }

        // The title's binary archive holds this compute's library and its pipeline's binary
        // (MetalBinaryArchive): the dispatch opens both from there and asks the driver for
        // neither, so compiling them again here would only fill the driver's own cache, at
        // the cost of a front end and a back end per program (a second start of a title
        // compiled every recorded compute once more, behind the guest's first frame for the
        // held ones). The translation above still ran: its source names the file.
        var clock = Stopwatch.GetTimestamp();
        var stored = SkipsArchived && MetalBinaryArchive.For(device) is { } archive &&
            archive.IsStored(MetalBinaryArchive.LibraryKey(metal.Shader.Source, metal.Shader.UsesPerVertexInputs));
        PrewarmStageClock.Add(PrewarmStageKind.Archive, clock);
        if (stored)
        {
            Interlocked.Increment(ref _archived);
            return true;
        }

        // A background linked compile first waits for its admission (retried until admitted or the prewarm stops), before
        // it takes a prewarm slot, and releases it once its compile is done.
        using var linkedAdmission = backgroundLinked && MetalLinkedCompileAdmission.Enabled
            ? MetalLinkedCompileAdmission.Shared.Enter(record.Hash, metal.Shader.Source.Length, static () => Stops())
            : MetalLinkedCompileAdmission.Ticket.NotAsked;
        if (!linkedAdmission.Entered)
        {
            return false;
        }

        // Waits while the game compiles (MetalCompileScheduler), and holds a prewarm slot
        // until this compile is done.
        using var prewarm = MetalCompileScheduler.Shared.EnterPrewarm(static () => Stops());
        if (!prewarm.Entered)
        {
            return false;
        }

        // The game created this module while the prewarm waited: its own compile fills
        // the cache, and a second one beside it would only compete with it.
        if (_runtimeComputeIdentities?.ContainsKey(identity) == true)
        {
            Interlocked.Increment(ref _runtimeFirst);
            return true;
        }

        var compiling = new MetalAwaitedCompile();
        using var background = MetalCompilerService.Background(compiling.HeldBack);
        if (_onUtilityThread)
        {
            _utilityCompiles[compiling] = 0;
        }

        _inFlight[identity] = compiling;
        var compileStarted = Stopwatch.GetTimestamp();
        try
        {
            CompileComputePipeline(record, metal, device, compiling);
        }
        finally
        {
            var compileSeconds = (PrewarmStageClock.Add(PrewarmStageKind.Compile, compileStarted) - compileStarted) / (double)Stopwatch.Frequency;
            if (compileSeconds > 5)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][PREWARM-SLOW] a compute compile took {compileSeconds:F1} s: payload={identity} " +
                    $"entry={metal.Shader.EntryPoint} source_chars={metal.Shader.Source.Length}");
                DumpSlowSource(metal);
            }

            _inFlight.TryRemove(identity, out _);
            _utilityCompiles.TryRemove(compiling, out _);
            compiling.Finish();
        }

        return true;
    }

    private static void CompileComputePipeline(
        ComputePrewarmRecord record, MetalCompiledGuestShader metal, nint device, MetalAwaitedCompile compiling)
    {
        string error;
        var pool = MetalNative.objc_autoreleasePoolPush();
        nint library = 0;
        nint function = 0;
        nint state = 0;
        try
        {
            library = MetalRenderHost.TryCompileLibrary(
                device, metal.Shader.Source, metal.Shader.UsesPerVertexInputs, out error);
            if (library == 0)
            {
                NoteFailure(record, error, compiling);
                return;
            }

            // The generic function, as the module the dispatch creates makes it (BuildModule).
            function = MetalRenderHost.NewTranslatedFunction(library, metal.Shader, mipStatistics: false, out var functionError);
            if (function == 0)
            {
                NoteFailure(
                    record,
                    $"the library has no entry point {metal.Shader.EntryPoint}" +
                    (functionError != 0 ? $": {MetalNative.DescribeError(functionError)}" : string.Empty));
                return;
            }

            nint pipelineError = 0;
            var entry = function;
            state = MetalCompilerService.Run(
                (ref nint next) => MetalNative.Send(device, SelNewComputePipelineState, entry, ref next),
                $"compute pipeline 0x{record.Hash:X16}",
                ref pipelineError);
            if (state == 0)
            {
                NoteFailure(record, MetalNative.DescribeError(pipelineError), compiling);
                return;
            }

            Interlocked.Increment(ref _compiled);
            // Stored like a dispatch's (NewComputePipelineState), so the next start finds it
            // archived above and compiles nothing: a compute the session never dispatched
            // was otherwise compiled again at every start (Demon's Souls: some 155 a start,
            // most of a minute of the prewarm's threads).
            MetalBinaryArchive.For(device)?.CaptureCompute(
                MetalBinaryArchive.LibraryKey(metal.Shader.Source, metal.Shader.UsesPerVertexInputs), function);
        }
        catch (Exception exception)
        {
            NoteFailure(record, exception.Message);
        }
        finally
        {
            foreach (var handle in (ReadOnlySpan<nint>)[state, function, library])
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, SelRelease);
                }
            }

            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    private static void NoteFailure(ComputePrewarmRecord record, string error, MetalAwaitedCompile? compiling = null)
    {
        // The game took it over: its own compile says what becomes of it.
        if (compiling?.GivenUp == true)
        {
            return;
        }

        if (Interlocked.Increment(ref _failed) <= MaxLoggedPrewarmFailures)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] Shader prewarm failed: cs=0x{record.Hash:X16} shader=0x{record.Address:X16} error={error}");
        }
    }

    private static void Finish(ShaderPrewarmList list, string stamp, long started)
    {
        var runtime = _runtimeComputeIdentities!;
        var prewarmed = _prewarmedShaderIdentities!;
        var matched = runtime.Keys.Count(prewarmed.ContainsKey);
        if (_stopping || _turnedAway)
        {
            // Not complete: the stamp stays unwritten, so the next start compiles what is missing (PendingComputes).
            Gate.SetRunning(false);
            return;
        }

        list.WriteStamp(stamp);
        list.ClearProgress();
        if (_graphicsRan && _graphicsKeys is { } graphicsKeys)
        {
            _graphics?.WriteComplete(stamp, graphicsKeys.Count);
        }

        _finished = true;
        var summary =
            $"[LOADER][INFO] Shader prewarm done: compiled={Volatile.Read(ref _compiled)} " +
            $"failed={Volatile.Read(ref _failed)} same_source={Volatile.Read(ref _deduplicated)} " +
            $"archived={Volatile.Read(ref _archived)} ready={Volatile.Read(ref _ready)} " +
            $"runtime_first={Volatile.Read(ref _runtimeFirst)} " +
            $"graphics_libraries={Volatile.Read(ref _graphicsCompiled)} graphics_failed={Volatile.Read(ref _graphicsFailed)} " +
            $"graphics_stale={Volatile.Read(ref _graphicsStale)} compute_stale={Volatile.Read(ref _computeStale)} " +
            $"ms={Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} " +
            $"yielded_ms={Interlocked.Read(ref _yieldedTicks) * 1000 / Stopwatch.Frequency} " +
            $"runtime_compute_modules={runtime.Count} matched={matched} " +
            // Thread time by stage, all workers together (PrewarmStageClock).
            $"stage_ms=[{PrewarmStageClock.Summary()}] " +
            // What the session has not used yet of the plans kept for its first uses.
            $"prepared={list.Prepared.Count} prepared_mb={list.Prepared.RetainedBytes >> 20}";
        if (Precompile.HoldsUntilComplete)
        {
            // The library list compiles to completion before the guest goes, or the session closes; with linked records
            // behind the game that already happened (or happens on StartCore's thread) and the guest is not held again.
            Console.Error.WriteLine(summary);
            if (!Volatile.Read(ref _releasesBeforeFinish))
            {
                ReleaseHeld();
            }

            return;
        }

        Gate.SetRunning(false);
        MetalLibraryPrewarm.Begin();
        Console.Error.WriteLine(summary);
    }

    /// <summary>A compute module the running title created, counted against the prewarmed ones.</summary>
    public static void NoteRuntimeComputeModule(MetalCompiledGuestShader shader)
    {
        if (_runtimeComputeIdentities is not { } runtime || _prewarmedShaderIdentities is not { } prewarmed)
        {
            return;
        }

        var identity = Identity(shader);
        runtime[identity] = 0;
        if (!_finished || !prewarmed.ContainsKey(identity))
        {
            return;
        }

        var hits = Interlocked.Increment(ref _runtimeHits);
        if (hits is 1 or 10 or 100 or 1000)
        {
            Console.Error.WriteLine(
                $"[LOADER][INFO] Shader prewarm hits: {hits} of runtime_compute_modules={runtime.Count}");
        }
    }

    /// <summary>Stops the workers and closes the list; the gate holds nobody afterwards.</summary>
    public static void Stop()
    {
        _stopping = true;
        Gate.Cancel();
        // Before the static precompile, whose stub vertex functions it uses.
        MetalUnstoredLibraries.Stop();
        MetalStaticPrecompile.Stop();
        MetalLibraryPrewarm.Stop();
        MetalDeviceDataLoadsStore.Stop();
        foreach (var thread in Volatile.Read(ref _threads).Concat(Volatile.Read(ref _prepareThreads)))
        {
            if (!thread.IsCurrentThread)
            {
                thread.Join(TimeSpan.FromSeconds(10));
            }
        }

        Volatile.Write(ref _threads, []);
        if (Interlocked.Exchange(ref _list, null) is { } list)
        {
            list.Dispose();
        }

        Interlocked.Exchange(ref _graphics, null)?.Dispose();
    }

    // The same per-title directory naming as the Vulkan pipeline cache.
    internal static string SanitizeTitleId(string? titleId)
    {
        if (string.IsNullOrWhiteSpace(titleId))
        {
            return "UNKNOWN";
        }

        var source = titleId.Trim();
        var sanitized = new char[source.Length];
        for (var index = 0; index < source.Length; index++)
        {
            var value = source[index];
            sanitized[index] = char.IsAsciiLetterOrDigit(value) || value is '-' or '_'
                ? char.ToUpperInvariant(value)
                : '_';
        }

        return new string(sanitized);
    }
}
