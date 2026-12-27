// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Stores the libraries a session compiled from MSL that no pipeline stored. A library file
/// is written when a pipeline is made from it (MetalBinaryArchive.NoteRenderPipeline,
/// CaptureCompute), but the prewarms compile every program past sessions listed, and the
/// runtime every module the game creates, drawn or not: those never made a pipeline, so they
/// missed the archive and compiled from MSL again at every start (a warm second start of
/// The Oregon Trail: 22 such, all from the library list; Silent Hill: The Short Message:
/// 166 from the list and 34 the game created and did not draw). Each is stored as the static
/// precompile stores a guess (MetalStaticPrecompile.Store) on one Utility thread, once the
/// guest runs and <see cref="Delay"/> after it compiled, unless a pipeline stored it first.
/// The smallest goes first and all of them ahead of the static precompile's guesses, so that a session leaves few behind:
/// one that is not on disk when the process ends compiles from MSL again at the next start. What waits is in a file, not in
/// memory (<see cref="MetalSourceSpill"/>), and one a pipeline stored meanwhile is let go within a second or two, while the
/// guest is still held too: after a new translator's prewarm an open-world title's 1,670 sources, two thirds of them of
/// computes long stored, held 2.7 GB of text for the whole session.
/// SHARPEMU_METAL_V2_STORE_UNSTORED=0 turns it off.
/// </summary>
internal static class MetalUnstoredLibraries
{
    internal const string Variable = "SHARPEMU_METAL_V2_STORE_UNSTORED";

    /// <summary>How long a library waits for a pipeline to store it; settable for tests.</summary>
    internal static TimeSpan Delay { get; set; } = TimeSpan.FromSeconds(20);

    // Past this many the rest wait for a later start.
    private const int MaxPending = 4096;

    private static readonly Regex EntryPoint = new(@"\b(gen5_(?:vs|ps|cs|ms))\s*\(", RegexOptions.CultureInvariant);
    private static readonly string MipStatisticsDeclaration =
        Gen5MslShader.MipStatisticsFunctionConstantName + " [[function_constant(";

    private static readonly ConcurrentDictionary<UInt128, Entry> _pending = new();
    private static readonly object _gate = new();
    // Set at Stop, so the thread's wait between passes ends at once and shutdown, where the
    // archive closes in the last moments of the process, is not held up.
    private static readonly ManualResetEventSlim _stop = new(false);
    private static MetalCompileThread? _thread;
    private static volatile bool _stopping;
    private static int _noted;
    private static int _stored;
    private static int _storedByPipeline;
    private static int _notStorable;
    private static int _failed;
    private static int _noRoom;
    private static int _reported;

    public static bool Enabled { get; } = Environment.GetEnvironmentVariable(Variable) != "0";

    /// <summary>A wait for the compiler this long ends, so that the entries are looked through again.</summary>
    internal static readonly TimeSpan LongestWait = TimeSpan.FromSeconds(5);

    private sealed record Entry(
        MetalBinaryArchive Archive, nint Device, MetalSourceSpill.Place Source, int SourceLength, bool UsesPerVertexInputs, long Ticks);

    private static readonly MetalSourceSpill _sources = new(Path.GetTempPath());

    /// <summary>Libraries waiting to be stored, and the bytes of memory their sources take: none while the file can be written.</summary>
    internal static (int Count, long Bytes) Waiting => (_pending.Count, _sources.KeptBytes);

    internal static bool IsWaiting(UInt128 key) => _pending.ContainsKey(key);

    /// <summary>A library just compiled from <paramref name="source"/> after missing the archive. Any thread.</summary>
    public static void Note(MetalBinaryArchive archive, nint device, UInt128 key, string source, bool usesPerVertexInputs)
    {
        if (!Enabled || _stopping || key == default || _pending.ContainsKey(key))
        {
            return;
        }

        // On the thread that just compiled it: packing takes a thousandth of that time.
        if (_pending.Count >= MaxPending || _sources.Put(MetalLibraryPrewarm.Compress(source)) is not { } place)
        {
            Interlocked.Increment(ref _noRoom);
            return;
        }

        if (!_pending.TryAdd(key, new Entry(archive, device, place, source.Length, usesPerVertexInputs, Stopwatch.GetTimestamp())))
        {
            _sources.Release(place);
            return;
        }

        Interlocked.Increment(ref _noted);
        if (Volatile.Read(ref _thread) is not null)
        {
            return;
        }

        lock (_gate)
        {
            if (_thread is null && !_stopping)
            {
                _thread = MetalCompileThread.Start(
                    "SharpEmu unstored library store",
                    SharpEmu.HLE.Host.HostThreadQos.Utility,
                    Run);
            }
        }
    }

    /// <summary>The entry point a translated source declares, or null when it declares none or several.</summary>
    internal static string? EntryPointOf(string source)
    {
        string? found = null;
        foreach (Match match in EntryPoint.Matches(source))
        {
            var name = match.Groups[1].Value;
            if (found is not null && found != name)
            {
                return null;
            }

            found = name;
        }

        return found;
    }

    /// <summary>Whether a translated source declares the LOD statistics function constant.</summary>
    internal static bool UsesMipStatisticsConstant(string source) =>
        source.Contains(MipStatisticsDeclaration, StringComparison.Ordinal);

    /// <summary>Stops the thread (what is left waits for a later start) and logs what it did.</summary>
    public static void Stop()
    {
        _stopping = true;
        _stop.Set();
        MetalCompileThread? thread;
        lock (_gate)
        {
            thread = _thread;
        }

        if (thread is not null && !thread.IsCurrentThread)
        {
            thread.Join(TimeSpan.FromSeconds(10));
        }

        if (Volatile.Read(ref _noted) != 0 && Interlocked.Exchange(ref _reported, 1) == 0)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[METAL-V2][ARCHIVE] unstored libraries: compiled_from_msl={Volatile.Read(ref _noted)} " +
                $"stored={Volatile.Read(ref _stored)} stored_by_pipeline={Volatile.Read(ref _storedByPipeline)} " +
                $"not_storable={Volatile.Read(ref _notStorable)} failed={Volatile.Read(ref _failed)} no_room={Volatile.Read(ref _noRoom)} left={_pending.Count}"));
        }

        _pending.Clear();
        _sources.Dispose();
    }

    private static void Run()
    {
        while (!_stopping)
        {
            _stop.Wait(1000);
            if (!_stopping)
            {
                // While the guest is held the compiler is the prewarm's: only what is stored already goes.
                Drain(MetalShaderPrewarm.Gate.IsHolding ? TimeSpan.MaxValue : Delay);
            }
        }
    }

    /// <summary>
    /// Stores the libraries noted at least <paramref name="delay"/> ago that no pipeline
    /// stored meanwhile, the smallest first, on the caller's thread; the number written.
    /// </summary>
    internal static int Drain(TimeSpan delay)
    {
        var written = 0;
        while (!_stopping && TakeSmallest(delay) is { } next)
        {
            var outcome = Store(next.Key, next.Entry);
            // Without a slot back among the others: a pipeline may store it meanwhile, or a smaller one be due.
            if (outcome != Outcome.NoSlot || !_pending.TryAdd(next.Key, next.Entry))
            {
                _sources.Release(next.Entry.Source);
            }

            written += outcome == Outcome.Written ? 1 : 0;
        }

        return written;
    }

    private enum Outcome
    {
        Written,
        NotWritten,

        /// <summary>The compiler was not free for it within <see cref="LongestWait"/>.</summary>
        NoSlot,
    }

    // The smallest due entry, taken out. Drops what needs no store on the way, due or not.
    private static (UInt128 Key, Entry Entry)? TakeSmallest(TimeSpan delay)
    {
        (UInt128 Key, Entry Entry)? smallest = null;
        foreach (var (key, entry) in _pending)
        {
            // On disk only: a write under way may still fail, and this entry is what makes good for it.
            if (entry.Archive.IsStored(key))
            {
                if (_pending.TryRemove(key, out var stored))
                {
                    _sources.Release(stored.Source);
                    Interlocked.Increment(ref _storedByPipeline);
                }
            }
            else if (entry.Archive.CrashesCompiler(key))
            {
                if (_pending.TryRemove(key, out var crashing))
                {
                    _sources.Release(crashing.Source);
                    Interlocked.Increment(ref _notStorable);
                }
            }
            else if (entry.Archive.HasLibrary(key))
            {
                continue;
            }
            else if (Stopwatch.GetElapsedTime(entry.Ticks) >= delay && (smallest is null || entry.SourceLength < smallest.Value.Entry.SourceLength))
            {
                smallest = (key, entry);
            }
        }

        return smallest is { } found && _pending.TryRemove(found.Key, out _) ? found : null;
    }

    private static Outcome Store(UInt128 key, Entry entry)
    {
        try
        {
            using var background = MetalCompilerService.Background();
            // Waits while the game compiles, as the static precompile does.
            var asked = Stopwatch.GetTimestamp();
            using var slot = MetalCompileScheduler.Shared.EnterStore(
                entry.SourceLength, () => _stopping || Stopwatch.GetElapsedTime(asked) >= LongestWait);
            if (!slot.Entered)
            {
                return Outcome.NoSlot;
            }

            var source = MetalLibraryPrewarm.Decompress(_sources.Read(entry.Source));
            var entryPoint = EntryPointOf(source);
            if (entryPoint is null)
            {
                Interlocked.Increment(ref _notStorable);
                return Outcome.NotWritten;
            }

            var bytes = MetalStaticPrecompile.Store(
                entry.Archive,
                entry.Device,
                source,
                entryPoint,
                entry.UsesPerVertexInputs,
                UsesMipStatisticsConstant(source),
                // A stored source carries no metadata: its buffer-word declarations are read off it.
                Gen5MslShader.ParseBufferWordConstants(source),
                key,
                out var error);
            if (bytes > 0)
            {
                Interlocked.Increment(ref _stored);
                return Outcome.Written;
            }
            else if (error is null)
            {
                // A vertex function fetching through a vertex descriptor, or stored meanwhile.
                Interlocked.Increment(ref _notStorable);
            }
            else
            {
                Interlocked.Increment(ref _failed);
                MetalV2Diagnostics.Trace($"unstored library 0x{key:X32} not stored: {error}");
            }
        }
        catch (Exception exception) when (!_stopping)
        {
            Interlocked.Increment(ref _failed);
            MetalV2Diagnostics.Trace($"unstored library 0x{key:X32} not stored: {exception.Message}");
        }

        return Outcome.NotWritten;
    }
}
