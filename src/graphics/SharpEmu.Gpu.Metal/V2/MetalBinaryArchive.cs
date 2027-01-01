// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Logging;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The title's own copy of what the driver compiled, kept in MTLBinaryArchive files under
/// the title's pipeline cache, so a start whose macOS Metal cache no longer holds a shader
/// (another bundle id, another title pushed it out, the cache was cleared) does not run the
/// compilers again.
///
/// A serialized archive is a fat file: an air64 slice, a metallib with the AIR of every
/// function in it, and a slice of GPU binaries for this device. That gives two caches:
///
/// <list type="bullet">
/// <item>Libraries. Each library the host compiles from MSL gets one archive file, named by
/// a hash of its source and compile options and written from the first pipeline made from
/// it. Opened as a library (newLibraryWithURL) its AIR slice stands in for the MSL front end:
/// measured on 159 Demon's Souls compute libraries with the macOS cache cleared, 0.13-0.44 ms
/// a library against 330-540 ms through newLibraryWithSource. A compute library's file also
/// holds its pipeline's binary, and opened as an archive (about 6 ms) it stands in for the
/// back end: 0.12 ms a pipeline against 106-181 ms. The name is the content, so a translator
/// change only misses the libraries whose MSL it changed.</item>
/// <item>Render pipelines. Pipelines no loaded archive had are added to a segment
/// (pipelines-STAMP-SEQ.mtla, a new one every <see cref="SegmentBytes"/>) that is serialized
/// off the GPU worker, every <see cref="FlushInterval"/> and at shutdown. An open archive is
/// read into memory whole (33 MB of footprint for a 28 MB file) and a title's segments add up
/// to hundreds of MB, so the next start opens none of them: each segment ends in the list of
/// shader pairs (vertex or mesh library key, pixel library key) of its pipelines, read from
/// the file's tail, and a pipeline creation opens the segments of its pair when it asks, the
/// least recently used closing again past <see cref="ResidentSegmentBytes"/>. It asks them
/// with FailOnBinaryArchiveMiss and compiles only on a miss: 0.2-0.6 ms against 7-21 ms.</item>
/// </list>
///
/// Every file ends in a trailer (magic, format, payload length, XxHash64 of the payload);
/// Metal ignores bytes past the slices, and a file whose trailer does not match is deleted
/// unread: a truncated archive still opens as a library, and a flipped byte goes unnoticed
/// by Metal. A directory written for another device, OS or format is removed at start. A
/// file no start used for <see cref="MaxUnusedAge"/> is removed at start too (a library is
/// used when it is loaded, a segment when it is opened or written): what another
/// translator build wrote and this one never asks for, and static precompile guesses no
/// draw took (a guess is written as last used <see cref="GuessGrace"/> before that age).
/// The rest is bounded to <see cref="DiskBudgetBytes"/>: files this translator build neither
/// wrote nor used since its first start with the archive go first (<see cref="BuildSince"/>),
/// and among either kind files never used since they were written, then the least recently
/// used.
/// SHARPEMU_METAL_V2_BINARY_ARCHIVE=0 turns it off.
///
/// The archiver packs a whole archive or none: one pipeline it refuses fails the
/// serialization of every pipeline in the segment, so a failed segment is searched for the
/// pipelines it refuses (<see cref="RebuildWithoutRefused"/>) and written without them.
/// serializeToURL also reports success and writes nothing when an archive is unchanged since
/// its last serialization, which is what adding a pipeline it already holds leaves it.
/// Metal leaves the folder it collects an archive in behind; <see cref="MetalArchiverFolder"/>
/// removes it.
///
/// Nothing may remove a file or directory an archive of this process (or another) may be
/// serializing into. serializeToURL has the compiler service write DIR/UUID.metallib next to the
/// URL, then moves it over the URL with -[NSFileManager replaceItemAtURL:...error:] on the
/// service's reply thread, and keeps that call's autoreleased NSError unretained until the
/// caller's thread retains it after the reply thread has drained its pool: when the move fails
/// (the directory or the UUID file was removed meanwhile) the serializing thread retains a freed
/// object and the process dies in objc_retain (macOS 27.2, -[_MTLBinaryArchive
/// airntSerializeToURL:options:error:]+432). So <see cref="Dispose"/> returns only once no
/// serialization of this archive is running, and <see cref="Prepare"/> leaves files written
/// within <see cref="LiveWriteGrace"/>, which a live writer may own, and removes another
/// build's directory only when no open archive holds its lease (<see cref="LeaseName"/>: a
/// file every open archive keeps locked shared in its directory, so one idle for longer than
/// the grace keeps its directory too) and nothing in it was written within the grace.
/// </summary>
internal sealed partial class MetalBinaryArchive : IDisposable
{
    internal const uint FormatVersion = 1;
    internal const string Extension = ".mtla";
    internal const string SegmentPrefix = "pipelines-";
    // A title's working set: Black Myth: Wukong's opening alone builds over a thousand render
    // pipelines (about a gigabyte of GPU binaries) and three thousand libraries, so a 1 GiB
    // bound evicted every run's pipelines before the next run could open them, and each boot
    // compiled them all again (minutes of loading, seconds-long stalls in play). 8 GiB was
    // a bound nothing reached but the static precompile's guesses: Demon's Souls' archive
    // grew to 3 GB, 16453 library files of which 11810 (1.6 GB) were never loaded after
    // they were written, and the other titles' were 63-85% such files.
    // SHARPEMU_METAL_V2_BINARY_ARCHIVE_BUDGET_MB=<n> sets it.
    internal static readonly long DiskBudgetBytes =
        long.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BINARY_ARCHIVE_BUDGET_MB"), out var budgetMb) && budgetMb > 0
            ? budgetMb << 20
            : 2L << 30;

    // How long a file may go unused before a start removes it. A library is used when it is
    // loaded and a segment when it is opened, so this is what stopped being asked for, not
    // what is old. SHARPEMU_METAL_V2_BINARY_ARCHIVE_MAX_UNUSED_DAYS=<n> sets it.
    internal static readonly TimeSpan MaxUnusedAge =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BINARY_ARCHIVE_MAX_UNUSED_DAYS"), out var unusedDays) && unusedDays > 0
            ? TimeSpan.FromDays(unusedDays)
            : TimeSpan.FromDays(30);
    internal const long SegmentBytes = 8L << 20;
    internal const long ResidentSegmentBytes = 32L << 20;
    internal const int TrailerBytes = 24;
    internal static readonly TimeSpan FlushInterval = TimeSpan.FromSeconds(15);

    // What a live writer may own: Metal's DIR/UUID.metallib and this class's PATH.PID.N.tmp exist
    // for the length of one serialization (seconds), and a live archive's directory is written
    // whenever it serializes. Older strays are what an interrupted write left.
    internal static readonly TimeSpan LiveWriteGrace = TimeSpan.FromMinutes(10);

    // The lease file of a directory: held open with a shared lock from Prepare to the end of
    // Dispose. A start removing another build's directory must lock it exclusively first.
    internal const string LeaseName = "live.lock";
    private const uint TrailerMagic = 0x41424553; // "SEBA"
    private const uint IndexMagic = 0x58444953; // "SIDX"
    private const int FlushAfterPipelines = 64;

    // A queued capture keeps its descriptor's functions alive; past this many the newest
    // are dropped (their pipelines are stored by a later start).
    // SHARPEMU_METAL_V2_BINARY_ARCHIVE_QUEUE=<n> sets it.
    private static readonly int MaxQueuedJobs =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BINARY_ARCHIVE_QUEUE"), out var queued) && queued > 0 ? queued : 256;

    // MTLPipelineOptionFailOnBinaryArchiveMiss.
    internal const nuint FailOnBinaryArchiveMiss = 1 << 2;

    internal static readonly bool Enabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BINARY_ARCHIVE") != "0";

    private static readonly nint SelRetain = MetalNative.Selector("retain");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelAlloc = MetalNative.Selector("alloc");
    private static readonly nint SelInit = MetalNative.Selector("init");

    internal enum PipelineKind : byte
    {
        Compute,
        Render,
        Mesh,
    }

    private enum JobKind : byte
    {
        Capture,
        Flush,
    }

    private readonly record struct Job(
        JobKind Kind, PipelineKind Pipeline, nint Descriptor, UInt128 Key0, UInt128 Key1, bool AddToSegment,
        ManualResetEventSlim? Done, ulong Pair = 0);

    // A pipeline of the current segment, retained to search the segment when the archiver
    // refuses one of them.
    private readonly record struct SegmentEntry(PipelineKind Kind, nint Descriptor, ulong Pair);

    private sealed class ResidentSegment(nint archive, long bytes)
    {
        public nint Archive { get; } = archive;

        public long Bytes { get; } = bytes;

        public long Tick { get; set; }
    }

    private static MetalBinaryArchive? _current;
    private static int _exitHooked;

    private readonly nint _device;
    private readonly string _root;
    private readonly string _directory;
    private readonly string _libraries;
    private readonly string _translatorStamp;
    private readonly long _budget;
    private readonly TimeSpan _maxUnused;
    private readonly ConcurrentDictionary<UInt128, byte> _known = new();
    private readonly ConcurrentDictionary<UInt128, byte> _pending = new();
    private MetalCrashingPipelines _crashing = null!;
    private readonly BlockingCollection<Job> _jobs = new(MaxQueuedJobs);
    private readonly MetalCompileThread _writer;
    private readonly ManualResetEventSlim _loaded = new(false);
    private readonly object _archivesLock = new();
    private readonly object _trimLock = new();

    // The segments on disk by shader pair, newest first, and the ones open now; under
    // _archivesLock.
    private readonly Dictionary<ulong, List<int>> _segmentsByPair = new();

    // Segments another translator build wrote, by the negative id they are listed under. Their
    // pairs are keyed by the MSL of both shaders, so a pair this build still makes is the same
    // pipeline; a translator change then recompiles only the pipelines whose MSL it changed.
    private readonly Dictionary<int, string> _foreignSegments = new();
    private readonly Dictionary<int, ResidentSegment> _resident = new();
    private long _residentBytes;
    private long _residentTick;
    private int _disposed;

    // StoreLibrary calls past their disposal check; Dispose waits for none.
    private int _storesInFlight;

    // When the writer stops writing queued captures after Dispose (Stopwatch ticks, 0 = open).
    private long _drainDeadline;
    private int _capturesSkippedAtClose;
    private static long _temporarySerial;

    // This archive's hold on its directory's lease file; null when it could not be taken.
    private FileStream? _lease;

    // The writer thread's own.
    private nint _segment;
    private int _segmentSequence;
    private int _segmentDirty;
    private int _segmentPipelines;
    private long _segmentBytes;
    private long _bytesPerPipeline;
    private readonly List<SegmentEntry> _segmentEntries = [];
    private readonly HashSet<ulong> _segmentPairs = [];
    private long _lastFlushTicks;
    private long _writtenSinceTrim;

    private int _libraryHits;
    private int _libraryMisses;
    private int _rejected;
    private int _librariesWritten;
    private int _pipelineHits;
    private int _pipelineMisses;
    private int _pipelinesAdded;
    private int _loadedSegments;
    private int _segmentsOpened;
    private long _segmentOpenTicks;
    private int _capturesDropped;
    private long _acquireTicks;
    private int _acquires;
    private int _maxSegmentsPerPair;
    private int _pipelinesRefused;
    // Every descriptor the archiver refused to add, in any archive of the process (each one
    // logged as "could not be archived"); read by the periodic [METAL-V2][PERF] line.
    private static int _addsRefused;
    private int _librariesStored;
    // The libraries StoreLibrary wrote this session and no one has loaded yet.
    private readonly ConcurrentDictionary<UInt128, byte> _guesses = new();
    private int _guessesUsed;
    private int _earlierGuessesUsed;
    private long _libraryBytesStored;
    private long _loadedSegmentBytes;

    // Adds the time an AcquirePipelineArchives call took to the closed line's acquire_ms.
    private readonly struct AcquireTimer(MetalBinaryArchive archive, long started) : IDisposable
    {
        public void Dispose()
        {
            Interlocked.Add(ref archive._acquireTicks, Stopwatch.GetTimestamp() - started);
            Interlocked.Increment(ref archive._acquires);
        }
    }

    private MetalBinaryArchive(nint device, string root, string translatorStamp, long budget, TimeSpan maxUnused)
    {
        _device = device;
        _root = root;
        _translatorStamp = Hex64(XxHash3.HashToUInt64(MemoryMarshal.AsBytes(translatorStamp.AsSpan())));
        _budget = budget;
        _maxUnused = maxUnused;
        _directory = Path.Combine(root, Hex64(XxHash3.HashToUInt64(MemoryMarshal.AsBytes(DeviceStamp(device).AsSpan()))));
        _libraries = Path.Combine(_directory, "libraries");
        _lastFlushTicks = Stopwatch.GetTimestamp();
        // Pipelines asked for before the segments are listed miss them, so the listing runs at the
        // class of the compiles that wait; the writes after it at Utility (RunWriter).
        _writer = MetalCompileThread.Create("SharpEmu Metal v2 binary archive", SharpEmu.HLE.Host.HostThreadQos.UserInitiated, RunWriter);
    }

    /// <summary>The title's archive, or null while there is none.</summary>
    public static MetalBinaryArchive? Current => Volatile.Read(ref _current);

    /// <summary>The process's archive, once the presenter started it, for this device.</summary>
    public static MetalBinaryArchive? For(nint device) =>
        Volatile.Read(ref _current) is { } archive && archive._device == device ? archive : null;

    /// <summary>The library directory, for tests.</summary>
    internal string LibraryDirectory => _libraries;

    /// <summary>The device, OS and format directory, for tests.</summary>
    internal string Directory => _directory;

    /// <summary>What the open segments may add up to; for tests. SHARPEMU_METAL_V2_BINARY_ARCHIVE_RESIDENT_MB=<n> sets it.</summary>
    internal long ResidentLimit { get; set; } =
        long.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BINARY_ARCHIVE_RESIDENT_MB"), out var residentMb) && residentMb > 0
            ? residentMb << 20
            : ResidentSegmentBytes;

    /// <summary>Segments opened for a pipeline lookup and pipelines the archiver refused, for tests.</summary>
    internal (int SegmentsOpened, int PipelinesRefused) SegmentCounters =>
        (Volatile.Read(ref _segmentsOpened), Volatile.Read(ref _pipelinesRefused));

    /// <summary>How long a disposed archive's writer still writes queued captures; for tests.</summary>
    internal TimeSpan DrainLimit { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>How long new pipelines wait before a segment is written without being asked for; tests that count writes
    /// turn it off, as a slow machine takes longer than <see cref="FlushInterval"/> between two captures.</summary>
    internal TimeSpan PeriodicFlush { get; set; } = FlushInterval;

    /// <summary>Called with the target path on the serializing thread before each serialization, for tests.</summary>
    internal Action<string>? BeforeSerialize { get; set; }

    /// <summary>Queued captures the writer dropped because the archive was closing, for tests.</summary>
    internal int CapturesSkippedAtClose => Volatile.Read(ref _capturesSkippedAtClose);

    /// <summary>Whether Dispose has told the writer when to stop writing queued captures, for tests.</summary>
    internal bool Closing => Volatile.Read(ref _drainDeadline) != 0;

    /// <summary>The descriptors the archiver is taken to refuse, for tests: the real refusals
    /// cannot be made on demand.</summary>
    internal Func<nint, bool>? RefusedByArchiver { get; set; }

    // Tests: the archiver refuses an archive of more pipelines than this, as it refused a whole
    // segment of Black Myth: Wukong's every part of which it took.
    internal int? RefusesArchivesOver { get; set; }

    // Tests: the next this many writes of a whole segment fail as the archiver's own refusal
    // does (Astro Bot's "expecting 'fragment' stage in pipeline no. '14'"), while the same
    // pipelines archive in any other archive: the shape no pipeline made here reproduces.
    internal int RefusesNextSegmentWrites { get; set; }

    /// <summary>
    /// How the segment writes that failed ended: rewritten whole from a fresh archive, written in
    /// pieces, and what was not persisted at all (segments none of whose new pipelines reached a
    /// file, and pipelines in no file, refused ones included).
    /// </summary>
    public (long RewrittenFresh, long WrittenInPieces, long SegmentsLost, long PipelinesLost) SegmentRecovery =>
        (Interlocked.Read(ref _segmentsRewrittenFresh), Interlocked.Read(ref _segmentsWrittenInPieces),
            Interlocked.Read(ref _segmentsLost), Interlocked.Read(ref _pipelinesLost));

    /// <summary>The recovery counters of the process's archive, for the PERF line.</summary>
    public static (long RewrittenFresh, long WrittenInPieces, long SegmentsLost, long PipelinesLost) CurrentSegmentRecovery =>
        Volatile.Read(ref _current)?.SegmentRecovery ?? default;

    /// <summary>The last line that told how a failed segment write ended, for tests.</summary>
    internal string? LastRecoveryOutcome { get; private set; }

    public (int LibraryHits, int LibraryMisses, int Rejected, int LibrariesWritten,
        int PipelineHits, int PipelineMisses, int PipelinesAdded, int LoadedSegments) Counters =>
        (Volatile.Read(ref _libraryHits), Volatile.Read(ref _libraryMisses), Volatile.Read(ref _rejected),
            Volatile.Read(ref _librariesWritten), Volatile.Read(ref _pipelineHits), Volatile.Read(ref _pipelineMisses),
            Volatile.Read(ref _pipelinesAdded), Volatile.Read(ref _loadedSegments));

    /// <summary>Descriptors any archive of the process refused to add (validation the live
    /// creation path does not apply), since the process started.</summary>
    public static int AddsRefused => Volatile.Read(ref _addsRefused);

    /// <summary>The library files <see cref="StoreLibrary"/> wrote and their bytes on disk.</summary>
    public (int Libraries, long Bytes) Stored => (Volatile.Read(ref _librariesStored), Interlocked.Read(ref _libraryBytesStored));

    /// <summary>The library files <see cref="StoreLibrary"/> wrote this session that the game has asked for since.</summary>
    public int StoredUsed => Volatile.Read(ref _guessesUsed);

    /// <summary>The library files <see cref="StoreLibrary"/> wrote in an earlier session that the game asked for first in this one.</summary>
    public int EarlierStoredUsed => Volatile.Read(ref _earlierGuessesUsed);

    /// <summary>The budget the archive keeps its files under, in bytes.</summary>
    public long Budget => _budget;

    /// <summary>
    /// When this translator build first opened the title's archive. It touches what it loads, so a file neither written nor
    /// touched since then holds nothing it asked for: another build's MSL, or a program no session of this one has used.
    /// </summary>
    internal DateTime BuildSince { get; private set; }

    /// <summary>Whether a file was written or used since <paramref name="buildSince"/>.</summary>
    internal static bool OfBuild(FileInfo file, DateTime buildSince) =>
        file.LastWriteTimeUtc >= buildSince || file.CreationTimeUtc >= buildSince;

    /// <summary>
    /// What takes disk space and has to stay when the archive makes room: the files this build wrote or used, but for guesses
    /// (<see cref="StoreLibrary(UInt128, PipelineKind, nint)"/>) nothing has loaded. Without the library files of
    /// <paramref name="apart"/>, which the caller counts itself: it stored them, and the game may have loaded some since.
    /// </summary>
    public long KeptDiskBytes(IEnumerable<UInt128> apart)
    {
        try
        {
            return KeptBytes(new DirectoryInfo(_directory).EnumerateFiles("*" + Extension, SearchOption.AllDirectories), BuildSince,
                apart.Select(LibraryName).ToHashSet(StringComparer.Ordinal));
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The archive's files could not be counted: {exception.Message}");
            return 0;
        }
    }

    internal static long KeptBytes(IEnumerable<FileInfo> files, DateTime buildSince, IReadOnlySet<string> apart)
    {
        var total = 0L;
        foreach (var file in files)
        {
            try
            {
                total += !apart.Contains(file.Name) && OfBuild(file, buildSince) && !IsUnusedGuess(file) ? file.Length : 0;
            }
            catch (FileNotFoundException)
            {
                // A trim, or another process of the title, removed it since it was listed.
            }
        }

        return total;
    }

    /// <summary>What the archive's files take on disk now, in bytes.</summary>
    public long DiskBytes()
    {
        try
        {
            return new DirectoryInfo(_directory).EnumerateFiles("*" + Extension, SearchOption.AllDirectories).Sum(static file => file.Length);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
    }

    /// <summary>
    /// Opens the title's archive for the process before the shader prewarm starts, so the
    /// prewarm's libraries are taken from it too. Failure leaves the backend without one.
    /// </summary>
    public static void Start(nint device)
    {
        if (!Enabled || device == 0 || Volatile.Read(ref _current) is not null)
        {
            return;
        }

        try
        {
            var root = SharpEmuPaths.UserPath(
                "pipeline_cache",
                MetalShaderPrewarm.SanitizeTitleId(VideoOutBackendServices.GetApplicationTitleId()),
                "metal-v2",
                "binary-archive");
            var archive = Open(root, device, TranslatorStamp(), DiskBudgetBytes, MaxUnusedAge);
            if (Interlocked.CompareExchange(ref _current, archive, null) is not null)
            {
                archive.Dispose();
                return;
            }

            if (Interlocked.Exchange(ref _exitHooked, 1) == 0)
            {
                AppDomain.CurrentDomain.ProcessExit += static (_, _) => Stop();
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Metal binary archive could not open: {exception.Message}");
        }
    }

    /// <summary>Makes <paramref name="archive"/> the process's archive, for tests; returns the one it replaced.</summary>
    internal static MetalBinaryArchive? Install(MetalBinaryArchive? archive) => Interlocked.Exchange(ref _current, archive);

    /// <summary>Writes what is pending and closes the process's archive.</summary>
    public static void Stop() => Interlocked.Exchange(ref _current, null)?.Dispose();

    /// <summary>
    /// Opens (creating) the archive under <paramref name="root"/>: removes directories of
    /// other devices, OSes and formats and the files unused for <paramref name="maxUnused"/>
    /// (by default <see cref="MaxUnusedAge"/>), lists the library files and starts the
    /// writer, which loads the segments of <paramref name="translatorStamp"/>.
    /// </summary>
    internal static MetalBinaryArchive Open(string root, nint device, string translatorStamp, long budget, TimeSpan? maxUnused = null)
    {
        var archive = new MetalBinaryArchive(device, root, translatorStamp, budget, maxUnused ?? MaxUnusedAge);
        archive.Prepare();
        archive._crashing = new MetalCrashingPipelines(archive._directory);
        archive._writer.Start();
        return archive;
    }

    /// <summary>The translators decide the MSL; segments of another stamp hold pipelines of
    /// functions this build no longer makes.</summary>
    internal static string TranslatorStamp() =>
        string.Join(
            '|',
            AssemblyCodeIdentity.Of(typeof(Gen5ShaderTranslator).Assembly),
            AssemblyCodeIdentity.Of(typeof(Gen5MslTranslator).Assembly));

    // The device and the OS decide what the driver makes of AIR, and what a binary slice is
    // for; the format is this file's.
    private static string DeviceStamp(nint device) =>
        string.Join(
            '|',
            FormatVersion.ToString(CultureInfo.InvariantCulture),
            MetalNative.ReadNsString(MetalNative.Send(device, MetalNative.Selector("name"))),
            RuntimeInformation.OSDescription,
            RuntimeInformation.OSArchitecture);

    /// <summary>
    /// The library key of a source: its text and the options it compiles with (the math mode,
    /// the MSL version the per-vertex-inputs flag picks). A binary built in the safe math
    /// mode is another binary than the relaxed one, so the mode is part of the seed; the
    /// safe seed is the one every library was keyed with before the mode existed.
    /// </summary>
    public static UInt128 LibraryKey(string source, bool usesPerVertexInputs) =>
        LibraryKey(source, usesPerVertexInputs, MslMathMode.Default);

    internal static UInt128 LibraryKey(string source, bool usesPerVertexInputs, nuint mathMode)
    {
        var version = usesPerVertexInputs ? Gen5MslShader.PerVertexInputsLanguageVersion : MetalNative.MslLanguageVersion;
        var seed = (long)(((ulong)FormatVersion << 48) ^ version ^ ((ulong)mathMode << 40));
        return XxHash128.HashToUInt128(MemoryMarshal.AsBytes(source.AsSpan()), seed);
    }

    /// <summary>
    /// The library stored for <paramref name="key"/>, owned by the caller, or zero. A file
    /// that fails its trailer or that Metal will not open is deleted. Any thread.
    /// </summary>
    public nint TryLoadLibrary(UInt128 key)
    {
        if (key == default || !_known.ContainsKey(key))
        {
            Interlocked.Increment(ref _libraryMisses);
            return 0;
        }

        var path = LibraryPath(key);
        if (!TryVerify(path, out _))
        {
            Reject(key, path);
            return 0;
        }

        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            nint error = 0;
            var library = MetalNative.Send(_device, MetalNative.Selector("newLibraryWithURL:error:"), FileUrl(path), ref error);
            if (library == 0)
            {
                Reject(key, path);
                return 0;
            }

            // Read before the file is touched, which makes it one like any other.
            var guess = IsUnusedGuess(new FileInfo(path));
            Touch(path);
            Interlocked.Increment(ref _libraryHits);
            if (_guesses.TryRemove(key, out _))
            {
                Interlocked.Increment(ref _guessesUsed);
            }
            else if (guess)
            {
                Interlocked.Increment(ref _earlierGuessesUsed);
            }

            return library;
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    /// <summary>
    /// The library file of <paramref name="key"/> opened as an archive, for the compute
    /// pipeline its binary slice holds; owned by the caller, or zero.
    /// </summary>
    public nint OpenLibraryArchive(UInt128 key) =>
        key != default && _known.ContainsKey(key) ? OpenArchive(LibraryPath(key)) : 0;

    /// <summary>
    /// The segments holding pipelines of the shader pair as an NSArray for a descriptor's
    /// binaryArchives, retained for the caller, or zero before the segments are listed or
    /// when none holds the pair. Opens the ones that are closed (reading each whole) outside
    /// the lock, so a lookup of the GPU worker never waits for a file another thread (a
    /// buffer-word variant builder) is reading; two lookups that open the same segment at
    /// once both read it, and the second copy is released.
    /// </summary>
    public nint AcquirePipelineArchives(UInt128 vertexKey, UInt128 pixelKey)
    {
        if (!_loaded.IsSet)
        {
            return 0;
        }

        var pair = PairKey(vertexKey, pixelKey);
        var acquireStarted = Stopwatch.GetTimestamp();
        using var acquireTimer = new AcquireTimer(this, acquireStarted);
        List<(int Sequence, string Path)>? closed = null;
        lock (_archivesLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_segmentsByPair.TryGetValue(pair, out var sequences))
            {
                return 0;
            }

            if (sequences.Count > _maxSegmentsPerPair) _maxSegmentsPerPair = sequences.Count;
            foreach (var sequence in sequences)
            {
                if (!_resident.ContainsKey(sequence))
                {
                    (closed ??= []).Add((sequence, SegmentFile(sequence)));
                }
            }

            if (closed is null)
            {
                return ResidentArray(sequences);
            }
        }

        var opened = new (nint Archive, long Length)[closed.Count];
        var started = Stopwatch.GetTimestamp();
        for (var index = 0; index < closed.Count; index++)
        {
            opened[index] = ReadSegment(closed[index].Path);
        }

        Interlocked.Add(ref _segmentOpenTicks, Stopwatch.GetTimestamp() - started);
        List<string>? touched = null;
        nint array;
        lock (_archivesLock)
        {
            var disposed = Volatile.Read(ref _disposed) != 0;
            _segmentsByPair.TryGetValue(pair, out var sequences);
            for (var index = 0; index < closed.Count; index++)
            {
                var (sequence, path) = closed[index];
                var (archive, length) = opened[index];
                if (archive == 0)
                {
                    Interlocked.Increment(ref _rejected);
                    if (!disposed)
                    {
                        DropSegment(sequence, path);
                    }

                    continue;
                }

                if (disposed || sequences is null || !sequences.Contains(sequence) || _resident.ContainsKey(sequence))
                {
                    // Gone, dropped meanwhile, or another lookup opened it first.
                    MetalArchiverFolder.Release(archive);
                    continue;
                }

                AdmitSegment(sequence, archive, length, sequences);
                (touched ??= []).Add(path);
            }

            if (disposed || !_segmentsByPair.TryGetValue(pair, out sequences))
            {
                return 0;
            }

            array = ResidentArray(sequences);
        }

        foreach (var path in touched ?? [])
        {
            Touch(path);
        }

        return array;
    }

    /// <summary>
    /// The archive key of a pixel library for a pipeline made with its LOD statistics counters
    /// (Gen5MslShader.UsesMipStatisticsConstant): another function of the same library, so
    /// another pair. The key itself without them.
    /// </summary>
    internal static UInt128 LodStatisticsKey(UInt128 key, bool counters) =>
        key == default || !counters ? key : key ^ new UInt128(0x4C4F44535441545FUL, 0x434F554E54455253UL);

    /// <summary>The key a shader pair is listed under in a segment's tail.</summary>
    internal static ulong PairKey(UInt128 vertexKey, UInt128 pixelKey)
    {
        Span<UInt128> keys = [vertexKey, pixelKey];
        return XxHash3.HashToUInt64(MemoryMarshal.AsBytes(keys));
    }

    /// <summary>Counts a pipeline created from (or missed by) an archive.</summary>
    public void NotePipelineLookup(bool hit) =>
        Interlocked.Increment(ref hit ? ref _pipelineHits : ref _pipelineMisses);

    /// <summary>
    /// Stores the library of <paramref name="key"/> with the compute pipeline of
    /// <paramref name="function"/>, off the caller's thread, unless it is stored already.
    /// </summary>
    public void CaptureCompute(UInt128 key, nint function)
    {
        if (!NeedsLibrary(key) || function == 0 || !_pending.TryAdd(key, 0))
        {
            return;
        }

        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLComputePipelineDescriptor"), SelAlloc), SelInit);
        if (descriptor == 0)
        {
            _pending.TryRemove(key, out _);
            return;
        }

        MetalNative.SendVoid(descriptor, MetalNative.Selector("setComputeFunction:"), function);
        if (!TryEnqueue(new Job(JobKind.Capture, PipelineKind.Compute, descriptor, key, default, false, null)))
        {
            MetalNative.SendVoid(descriptor, SelRelease);
            _pending.TryRemove(key, out _);
        }
    }

    /// <summary>Whether the library file of <paramref name="key"/> is on disk (or being written).</summary>
    public bool HasLibrary(UInt128 key) => key != default && (_known.ContainsKey(key) || _pending.ContainsKey(key));

    /// <summary>
    /// Whether storing the library of <paramref name="key"/> takes the Metal compiler service down, or has in this session,
    /// so that this session does not try it again.
    /// </summary>
    public bool CrashesCompiler(UInt128 key) => _crashing.Contains(key);

    /// <summary>Whether no later session tries to store the library of <paramref name="key"/> either.</summary>
    public bool IsKnownToCrashCompiler(UInt128 key) => _crashing.IsListed(key);

    /// <summary>Whether the library file of <paramref name="key"/> is written (a compute's holds its pipeline's binary too).</summary>
    public bool IsStored(UInt128 key) => key != default && _known.ContainsKey(key);

    /// <summary>
    /// Stores the library file of <paramref name="key"/> from a pipeline that is never made:
    /// the functions of <paramref name="descriptor"/> added to an archive of their own and
    /// written, on the caller's thread (which waits for the driver's back end). For the
    /// static precompile, which compiles programs the game has not drawn yet and keeps none
    /// of them; the runtime's <see cref="TryLoadLibrary"/> then opens the file as the
    /// library. The bytes written, or -1 when the file was there already or failed.
    /// </summary>
    public long StoreLibrary(UInt128 key, PipelineKind kind, nint descriptor) =>
        StoreLibrary(key, kind, descriptor, out _);

    /// <summary>As <see cref="StoreLibrary(UInt128, PipelineKind, nint)"/>; <paramref name="refusal"/>
    /// is the archiver's reason when it refused the descriptor (null when it was stored or
    /// skipped).</summary>
    public long StoreLibrary(UInt128 key, PipelineKind kind, nint descriptor, out string? refusal)
    {
        refusal = null;
        // Counted before the disposal check (both full fences): Dispose sets _disposed and then
        // waits for _storesInFlight to drain, so a store either sees the disposal or is waited for.
        Interlocked.Increment(ref _storesInFlight);
        try
        {
            return StoreLibraryOpen(key, kind, descriptor, ref refusal);
        }
        finally
        {
            Interlocked.Decrement(ref _storesInFlight);
        }
    }

    private long StoreLibraryOpen(UInt128 key, PipelineKind kind, nint descriptor, ref string? refusal)
    {
        if (descriptor == 0 || CrashesCompiler(key) || !NeedsLibrary(key) || !_pending.TryAdd(key, 0))
        {
            return -1;
        }

        var pool = MetalNative.objc_autoreleasePoolPush();
        var archive = NewArchive(null);
        try
        {
            if (archive == 0)
            {
                return -1;
            }

            var stored = Add(archive, kind, descriptor, out refusal, out var loss);
            NoteLoss(loss, key, $"{kind} library");
            if (!stored)
            {
                return -1;
            }

            var bytes = Serialize(archive, LibraryPath(key));
            if (bytes < 0)
            {
                return -1;
            }

            // A guess no draw has loaded yet: least recently used first (GuessGrace).
            BackdateGuess(LibraryPath(key));
            _guesses.TryAdd(key, 0);
            _known.TryAdd(key, 0);
            Interlocked.Increment(ref _librariesWritten);
            Interlocked.Increment(ref _librariesStored);
            Interlocked.Add(ref _libraryBytesStored, bytes);
            NoteWritten(bytes);
            return bytes;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] {exception.Message}");
            return -1;
        }
        finally
        {
            if (archive != 0)
            {
                MetalArchiverFolder.Release(archive);
            }

            MetalNative.objc_autoreleasePoolPop(pool);
            Forget(key);
        }
    }

    /// <summary>
    /// Takes a render or mesh pipeline just created from <paramref name="descriptor"/>:
    /// added to the current segment when no loaded archive had it, and written as the
    /// library file of either stage key that has none. The descriptor is retained until
    /// the writer is done with it. The two stages' entry points must differ, so each file's
    /// library has one function of the name its module asks for. The pair is listed under
    /// <paramref name="pixelPairKey"/> when given (<see cref="LodStatisticsKey"/>: the same
    /// pixel library makes another pipeline with its counters), while the library file keeps
    /// the key a library load asks for: written under the counters' key, the pixel library
    /// of every pipeline made only with counters missed at each start and compiled again
    /// from its MSL, and its file was never read.
    /// </summary>
    public void NoteRenderPipeline(
        nint descriptor, PipelineKind kind, UInt128 vertexKey, UInt128 pixelKey, bool missed, UInt128? pixelPairKey = null,
        bool specialized = false, UInt128 variantVertexFile = default, UInt128 variantPixelFile = default)
    {
        if (descriptor == 0 || Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        var pairKey = PairKey(vertexKey, pixelPairKey ?? pixelKey);
        (vertexKey, pixelKey) = LibraryFileKeys(vertexKey, pixelKey, specialized, variantVertexFile, variantPixelFile);

        // Before the segments are loaded nothing could hit; a pipeline they hold would be
        // stored twice, and one they do not is stored by a later start.
        missed &= _loaded.IsSet;
        var vertex = NeedsLibrary(vertexKey) && _pending.TryAdd(vertexKey, 0) ? vertexKey : default;
        var pixel = pixelKey != vertexKey && NeedsLibrary(pixelKey) && _pending.TryAdd(pixelKey, 0) ? pixelKey : default;
        if (!missed && vertex == default && pixel == default)
        {
            return;
        }

        MetalNative.Send(descriptor, SelRetain);
        if (!TryEnqueue(new Job(JobKind.Capture, kind, descriptor, vertex, pixel, missed, null, pairKey)))
        {
            Interlocked.Increment(ref _capturesDropped);
            MetalNative.SendVoid(descriptor, SelRelease);
            Forget(vertex);
            Forget(pixel);
        }
    }

    /// <summary>
    /// The stage keys a noted pipeline may be written as the library file of. A pipeline of
    /// specialized functions (a buffer-word variant) is never written under its modules' keys:
    /// the file would hold that variant's strides and formats, and the next start would load
    /// it as the library of every draw of the module. It is written under the keys of its
    /// specialized stages instead (MetalRenderHost.StageBufferWordArchiveKey, zero for a stage
    /// that declares none or a module with no key), which name exactly those values.
    /// </summary>
    internal static (UInt128 Vertex, UInt128 Pixel) LibraryFileKeys(
        UInt128 vertexKey, UInt128 pixelKey, bool specialized, UInt128 variantVertexFile = default, UInt128 variantPixelFile = default) =>
        specialized ? (variantVertexFile, variantPixelFile) : (vertexKey, pixelKey);

    /// <summary>
    /// Serializes the current segment now, after every job queued before it. With
    /// <paramref name="wait"/>, whether the writer got that far within
    /// <paramref name="timeout"/> (30 s by default; <see cref="Timeout.InfiniteTimeSpan"/> waits
    /// for it); false also when the flush could not be queued. Without, whether it was queued.
    /// </summary>
    public bool Flush(bool wait, TimeSpan? timeout = null)
    {
        // Not disposed: a wait that times out leaves the writer to set it later.
        var done = wait ? new ManualResetEventSlim(false) : null;
        var limit = timeout ?? TimeSpan.FromSeconds(30);
        if (!TryEnqueue(new Job(JobKind.Flush, default, 0, default, default, false, done), wait ? limit : TimeSpan.Zero))
        {
            return false;
        }

        return done?.Wait(limit) ?? true;
    }

    /// <summary>Waits for the writer to have loaded the pipeline segments, for tests.</summary>
    internal bool WaitLoaded(TimeSpan timeout) => _loaded.Wait(timeout);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        // Invariant (see the class summary): once Dispose returns, no serialization of this
        // archive is running, so the owner may remove its directory and the process may exit.
        // The writer writes what is queued for DrainLimit, then drops the rest of the captures
        // (a later start stores them) and finishes the one serialization it is in.
        Volatile.Write(ref _drainDeadline, Stopwatch.GetTimestamp() + (long)(DrainLimit.TotalSeconds * Stopwatch.Frequency));
        _jobs.CompleteAdding();
        while (!_writer.Join(DrainLimit + TimeSpan.FromSeconds(30)))
        {
            Console.Error.WriteLine("[METAL-V2][ARCHIVE][WARN] The writer is still in a serialization; waiting for it.");
        }

        var waited = Stopwatch.GetTimestamp();
        while (Volatile.Read(ref _storesInFlight) != 0)
        {
            if (Stopwatch.GetElapsedTime(waited) >= TimeSpan.FromSeconds(30))
            {
                Console.Error.WriteLine("[METAL-V2][ARCHIVE][WARN] A library store is still serializing; waiting for it.");
                waited = Stopwatch.GetTimestamp();
            }

            Thread.Sleep(1);
        }

        lock (_archivesLock)
        {
            foreach (var segment in _resident.Values)
            {
                MetalArchiverFolder.Release(segment.Archive);
            }

            _resident.Clear();
            _residentBytes = 0;
            _segmentsByPair.Clear();
        }

        // Nothing of this archive writes any more: another start may take the directory.
        Interlocked.Exchange(ref _lease, null)?.Dispose();

        var (hits, misses, rejected, written, pipelineHits, pipelineMisses, added, segments) = Counters;
        Console.Error.WriteLine(
            $"[METAL-V2][ARCHIVE] closed library_hits={hits} library_misses={misses} rejected={rejected} " +
            $"libraries_written={written} pipeline_hits={pipelineHits} pipeline_misses={pipelineMisses} " +
            $"pipelines_added={added} pipelines_refused={Volatile.Read(ref _pipelinesRefused)} " +
            $"segments_rewritten_fresh={SegmentRecovery.RewrittenFresh} segments_written_in_pieces={SegmentRecovery.WrittenInPieces} " +
            $"segments_lost={SegmentRecovery.SegmentsLost} pipelines_lost={SegmentRecovery.PipelinesLost} " +
            $"segments_listed={segments} segments_opened={Volatile.Read(ref _segmentsOpened)} " +
            $"segment_open_ms={Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _segmentOpenTicks)).TotalMilliseconds:F0} " +
            $"captures_dropped={Volatile.Read(ref _capturesDropped)} captures_skipped_at_close={Volatile.Read(ref _capturesSkippedAtClose)} acquires={Volatile.Read(ref _acquires)} " +
            $"acquire_ms={Volatile.Read(ref _acquireTicks) * 1000.0 / Stopwatch.Frequency:F0} max_segments_per_pair={_maxSegmentsPerPair}");
    }

    private bool NeedsLibrary(UInt128 key) =>
        key != default && Volatile.Read(ref _disposed) == 0 && !_known.ContainsKey(key) && !_pending.ContainsKey(key);

    private void Forget(UInt128 key)
    {
        if (key != default)
        {
            _pending.TryRemove(key, out _);
        }
    }

    private bool TryEnqueue(Job job) => TryEnqueue(job, TimeSpan.Zero);

    private bool TryEnqueue(Job job, TimeSpan timeout)
    {
        try
        {
            return _jobs.TryAdd(job, timeout);
        }
        catch (InvalidOperationException)
        {
            // Closed: shutdown has begun.
            return false;
        }
    }

    private string LibraryPath(UInt128 key) => Path.Combine(_libraries, LibraryName(key));

    internal static string LibraryName(UInt128 key) => key.ToString("x32", CultureInfo.InvariantCulture) + Extension;

    private string SegmentPath(int sequence) =>
        Path.Combine(_directory, $"{SegmentPrefix}{_translatorStamp}-{sequence.ToString("D5", CultureInfo.InvariantCulture)}{Extension}");

    // Where a listed segment lives: this build's own by sequence, another build's by its file.
    private string SegmentFile(int sequence) =>
        sequence < 0 && _foreignSegments.TryGetValue(sequence, out var path) ? path : SegmentPath(sequence);

    private void Reject(UInt128 key, string path)
    {
        Interlocked.Increment(ref _rejected);
        _known.TryRemove(key, out _);
        TryDelete(path);
    }

    /// <summary>What this archive removed at open (unused) and in its trims (over the budget), for tests.</summary>
    internal (int UnusedFiles, long UnusedBytes, int BudgetFiles, long BudgetBytes) Removed { get; private set; }

    // The creation time of an empty file beside the archive's directories, named after the translator build and touched at
    // every start; one no start touched for _maxUnused is removed, as the archive's own files are.
    private DateTime FirstStart()
    {
        const string Suffix = ".build";
        var now = DateTime.UtcNow;
        try
        {
            System.IO.Directory.CreateDirectory(_root);
            var marker = new FileInfo(Path.Combine(_root, _translatorStamp + Suffix));
            if (!marker.Exists)
            {
                using (marker.Create())
                {
                }

                marker.Refresh();
            }

            Touch(marker.FullName);
            foreach (var other in new DirectoryInfo(_root).EnumerateFiles("*" + Suffix))
            {
                if (other.LastWriteTimeUtc < now - _maxUnused)
                {
                    TryDelete(other.FullName);
                }
            }

            return marker.CreationTimeUtc;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Without the marker every file counts as this build's, which is the order without one.
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The build's first start is unknown: {exception.Message}");
            return DateTime.MinValue;
        }
    }

    // Removes what other devices, OSes and formats wrote, what an interrupted write left and
    // what no start used for _maxUnused, then lists the libraries on disk.
    private void Prepare()
    {
        BuildSince = FirstStart();
        TakeLease();
        var liveBefore = DateTime.UtcNow - LiveWriteGrace;
        foreach (var other in System.IO.Directory.EnumerateDirectories(_root))
        {
            if (!string.Equals(Path.GetFullPath(other), Path.GetFullPath(_directory), StringComparison.Ordinal))
            {
                RemoveUnlessLive(other, liveBefore);
            }
        }

        var unusedBefore = DateTime.UtcNow - _maxUnused;
        var unusedFiles = 0;
        var unusedBytes = 0L;
        foreach (var file in new DirectoryInfo(_directory).EnumerateFiles("*", SearchOption.AllDirectories))
        {
            if (!file.Name.EndsWith(Extension, StringComparison.Ordinal))
            {
                // A fresh one may be a live serialization's (another start of the title); the
                // lease file is the open archives' own, and the list of what crashes the compiler every start's.
                if (file.LastWriteTimeUtc < liveBefore &&
                    !(file.Name is LeaseName or MetalCrashingPipelines.FileName &&
                      string.Equals(file.DirectoryName, Path.GetFullPath(_directory), StringComparison.Ordinal)))
                {
                    TryDelete(file.FullName);
                }
            }
            else if (file.LastWriteTimeUtc < unusedBefore)
            {
                unusedFiles++;
                unusedBytes += file.Length;
                TryDelete(file.FullName);
            }
        }

        Removed = (unusedFiles, unusedBytes, 0, 0);
        if (unusedFiles > 0)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[METAL-V2][ARCHIVE] removed {unusedFiles} files ({unusedBytes / 1048576.0:F1} MB) unused for {_maxUnused.TotalDays:F0} days"));
        }

        foreach (var path in System.IO.Directory.EnumerateFiles(_libraries, "*" + Extension))
        {
            if (UInt128.TryParse(Path.GetFileNameWithoutExtension(path), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var key))
            {
                _known.TryAdd(key, 0);
            }
            else
            {
                TryDelete(path);
            }
        }
    }

    private void RunWriter()
    {
        try
        {
            using (MetalAutoreleasePool.Enter())
            {
                LoadSegments();
                lock (_trimLock)
                {
                    Trim();
                }
            }
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] Loading the pipeline segments failed: {exception.Message}");
        }
        finally
        {
            _loaded.Set();
        }

        MetalCompileThread.ApplyToCurrent(SharpEmu.HLE.Host.HostThreadQos.Utility);
        using var background = MetalCompilerService.Background();
        try
        {
            while (!_jobs.IsCompleted)
            {
                if (_jobs.TryTake(out var job, TimeSpan.FromSeconds(1)))
                {
                    using (MetalAutoreleasePool.Enter())
                    {
                        Run(job);
                    }
                }

                if (_segmentDirty != 0 &&
                    (_segmentDirty >= FlushThreshold() ||
                     Stopwatch.GetElapsedTime(_lastFlushTicks) >= PeriodicFlush))
                {
                    using (MetalAutoreleasePool.Enter())
                    {
                        FlushSegment();
                    }
                }
            }
        }
        catch (InvalidOperationException)
        {
            // Completed while taking.
        }

        using (MetalAutoreleasePool.Enter())
        {
            FlushSegment();
            if (_segment != 0)
            {
                CloseSegment();
            }
        }
    }

    private void Run(Job job)
    {
        try
        {
            if (job.Kind == JobKind.Flush)
            {
                FlushSegment();
                return;
            }

            if (Volatile.Read(ref _drainDeadline) is var deadline and not 0 && Stopwatch.GetTimestamp() > deadline)
            {
                // Closing and out of time: the finally releases the descriptor.
                Interlocked.Increment(ref _capturesSkippedAtClose);
                return;
            }

            // A compute pipeline is its library; a draw's is both of its libraries (the pair) and what it draws to.
            var compute = job.Pipeline == PipelineKind.Compute;
            var description = compute
                ? "Compute library"
                : $"pair={job.Pair:x16} {Describe(new SegmentEntry(job.Pipeline, job.Descriptor, job.Pair))}";
            var crashKey = compute ? job.Key0 : XxHash128.HashToUInt128(MemoryMarshal.AsBytes(description.AsSpan()));
            if (_crashing.Contains(crashKey))
            {
                Interlocked.Increment(ref _capturesKnownToCrash);
                return;
            }

            var loss = job.AddToSegment ? AddToSegment(job.Pipeline, job.Descriptor, job.Pair) : MetalCompilerLoss.None;
            // Its libraries would be written from the same pipeline.
            if (loss == MetalCompilerLoss.None && (job.Key0 != default || job.Key1 != default))
            {
                loss = WriteLibraries(job.Pipeline, job.Descriptor, job.Key0, job.Key1);
            }

            NoteLoss(loss, crashKey, description);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] {exception.Message}");
        }
        finally
        {
            if (job.Descriptor != 0)
            {
                MetalNative.SendVoid(job.Descriptor, SelRelease);
            }

            Forget(job.Key0);
            Forget(job.Key1);
            job.Done?.Set();
        }
    }

    private int _capturesKnownToCrash;

    /// <summary>Captures left out because the compiler service goes away on them, for tests.</summary>
    internal int CapturesKnownToCrash => Volatile.Read(ref _capturesKnownToCrash);

    /// <summary>What the compiler service is taken to do on a descriptor, for tests: no shader made here takes it away.</summary>
    internal Func<nint, MetalCompilerLoss>? CompilerLossForTest { get; set; }

    /// <summary>What a compile for the library of <paramref name="key"/>, or for the pipeline of that key, did to the compiler service.</summary>
    internal void NoteLoss(MetalCompilerLoss loss, UInt128 key, string description)
    {
        if (loss == MetalCompilerLoss.None)
        {
            _crashing.Clear(key);
            return;
        }

        Console.Error.WriteLine(_crashing.Add(key, description, loss)
            ? $"[METAL-V2][ARCHIVE][WARN] The Metal compiler crashes on a pipeline when it is archived; no start tries it again: {description}"
            : $"[METAL-V2][ARCHIVE][WARN] The Metal compiler service went away on a pipeline that need not be why; the next start tries it again: {description}");
    }

    // What the compiler service did on it.
    private MetalCompilerLoss AddToSegment(PipelineKind kind, nint descriptor, ulong pair)
    {
        if (_segment == 0)
        {
            _segment = NewArchive(null);
            if (_segment == 0)
            {
                return MetalCompilerLoss.None;
            }
        }

        if (Add(_segment, kind, descriptor, out _, out var loss))
        {
            MetalNative.Send(descriptor, SelRetain);
            _segmentEntries.Add(new SegmentEntry(kind, descriptor, pair));
            _segmentPairs.Add(pair);
            _segmentPipelines++;
            _segmentDirty++;
            Interlocked.Increment(ref _pipelinesAdded);
        }

        return loss;
    }

    // A flush also serializes what was added since the last one, so it is sized by what the
    // pipelines took so far: a segment ends within a few pipelines of SegmentBytes instead of
    // a flush interval's worth past it.
    private int FlushThreshold() =>
        _bytesPerPipeline <= 0
            ? FlushAfterPipelines
            : (int)Math.Clamp((SegmentBytes - _segmentBytes) / _bytesPerPipeline, 1, FlushAfterPipelines);

    private void FlushSegment()
    {
        _lastFlushTicks = Stopwatch.GetTimestamp();
        if (_segment == 0 || _segmentDirty == 0)
        {
            return;
        }

        _segmentDirty = 0;
        var path = SegmentPath(_segmentSequence);
        var bytes = WriteSegment(_segment, _segmentEntries, path, out var failure);
        if (bytes < 0)
        {
            bytes = Recover(path, failure ?? "unknown");
        }
        else
        {
            _segmentSaved = _segmentEntries.Count;
        }

        if (bytes < 0 || bytes >= SegmentBytes || _closeAfterFlush)
        {
            // Full, unwritable or written in pieces: the next pipeline starts the next segment,
            // and this one's memory goes with its archive.
            _closeAfterFlush = false;
            CloseSegment();
        }
        else
        {
            _segmentBytes = bytes;
            _bytesPerPipeline = Math.Max(bytes / Math.Max(_segmentPipelines, 1), 1);
        }

        NoteWritten(Math.Max(bytes, 0));
    }

    private void CloseSegment()
    {
        MetalArchiverFolder.Release(_segment);
        _segment = 0;
        ReleaseEntries(_segmentEntries);
        _segmentEntries.Clear();
        _segmentPairs.Clear();
        _segmentPipelines = 0;
        _segmentBytes = 0;
        _segmentSaved = 0;
        _segmentSequence++;
    }

    /// <summary>
    /// Writes the segment again after the archiver refused its archive whole, and says once how
    /// that ended, with the archiver's message (the one clue to the shape it could not pack): a
    /// warning only when pipelines were not persisted. The previous file of the segment stays
    /// until a write replaces it (Serialize writes to a temporary file and moves it into place).
    /// </summary>
    private long Recover(string path, string failure)
    {
        var pipelines = _segmentEntries.Count;
        var savedBefore = _segmentSaved;
        _recoveryKind = null;
        _recoverySaved = 0;
        _recoveryNotSaved = 0;
        var bytes = RebuildWithoutRefused(path);
        long lost;
        string outcome;
        if (bytes < 0 || _recoveryKind is null)
        {
            // An earlier flush's file of this segment still holds what it held; the rest is in no file.
            lost = pipelines - savedBefore;
            outcome = $"not saved: {lost} of {pipelines} pipelines are in no file ({savedBefore} kept by the segment's earlier write)";
        }
        else
        {
            lost = _recoveryNotSaved;
            outcome = $"{_recoveryKind}: {_recoverySaved} pipelines saved, {_recoveryNotSaved} not";
            _segmentSaved = _closeAfterFlush ? 0 : _recoverySaved;
        }

        if (bytes < 0 || (_recoverySaved == 0 && pipelines != 0))
        {
            Interlocked.Increment(ref _segmentsLost);
        }

        Interlocked.Add(ref _pipelinesLost, lost);
        var line = $"[METAL-V2][ARCHIVE]{(lost > 0 ? "[WARN]" : "")} A pipeline segment could not be written whole " +
                   $"({failure}); {outcome}.";
        LastRecoveryOutcome = line;
        Console.Error.WriteLine(line);
        return bytes;
    }

    private static void ReleaseEntries(List<SegmentEntry> entries)
    {
        foreach (var entry in entries)
        {
            MetalNative.SendVoid(entry.Descriptor, SelRelease);
        }
    }

    // The archiver packs all the pipelines of an archive or none. Tests stand in for the
    // pipelines it refuses. Quiet: a failure is told once, with how the recovery ended (Recover).
    private long WriteSegment(nint archive, List<SegmentEntry> entries, string path, out string? failure)
    {
        if (RefusesNextSegmentWrites > 0)
        {
            RefusesNextSegmentWrites--;
            failure = "the archiver refused the archive whole (test)";
            return -1;
        }

        if ((RefusedByArchiver is { } refused && entries.Exists(entry => refused(entry.Descriptor))) ||
            entries.Count > RefusesArchivesOver)
        {
            failure = "a pipeline was refused (test)";
            return -1;
        }

        return Serialize(archive, path, entries.Select(static entry => entry.Pair).Distinct().ToArray(), quiet: true, out failure);
    }

    /// <summary>
    /// Writes the current segment again without the pipelines the archiver refuses, found by
    /// halves: the pipelines of the other half are archived again (the driver has them cached)
    /// into archives of their own and written to a scratch file. The refused are described once
    /// and dropped; the segment goes on from the archive made without them. The segment's
    /// length, or -1 when none of it could be written.
    /// </summary>
    private long RebuildWithoutRefused(string path)
    {
        var entries = _segmentEntries.ToArray();
        var refused = new List<SegmentEntry>();
        FindRefused(entries, 0, entries.Length, path + ".probe", refused);
        TryDelete(path + ".probe");
        if (refused.Count == 0)
        {
            return WriteWithoutRefusal(entries, path);
        }

        var good = entries.Where(entry => !refused.Contains(entry)).ToList();
        foreach (var entry in refused)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The archiver refused a pipeline, which is not stored: {Describe(entry)}");
        }

        Interlocked.Add(ref _pipelinesRefused, refused.Count);
        var archive = good.Count == 0 ? 0 : NewArchive(null);
        long bytes = -1;
        if (archive != 0)
        {
            foreach (var entry in good)
            {
                Add(archive, entry.Kind, entry.Descriptor);
            }

            bytes = WriteSegment(archive, good, path, out _);
        }

        if (bytes < 0)
        {
            if (archive != 0)
            {
                MetalArchiverFolder.Release(archive);
            }

            return -1;
        }

        MetalArchiverFolder.Release(_segment);
        _segment = archive;
        ReleaseEntries(refused);
        _segmentEntries.Clear();
        _segmentEntries.AddRange(good);
        _segmentPairs.Clear();
        _segmentPairs.UnionWith(good.Select(static entry => entry.Pair));
        _segmentPipelines = good.Count;
        _recoveryKind = "written without the pipelines the archiver refuses alone";
        _recoverySaved = good.Count;
        _recoveryNotSaved = refused.Count;
        return bytes;
    }

    /// <summary>
    /// Writes a segment no pipeline of which the archiver refuses alone, though it refused the
    /// segment's archive whole: in Black Myth: Wukong's gameplay every half archived and the whole
    /// did not ("expecting 'fragment' stage in pipeline no. 5"), and the segment was dropped, so
    /// its dozens of pipelines were built again on the next run, each a stall of 0.3-1.4 s. The
    /// segment is written from a fresh archive of its pipelines, and failing that in pieces, each
    /// a segment of its own at the next sequence numbers, halved only as far as the archiver needs.
    /// </summary>
    private long WriteWithoutRefusal(SegmentEntry[] entries, string path)
    {
        var fresh = NewArchive(null);
        if (fresh == 0)
        {
            return -1;
        }

        foreach (var entry in entries)
        {
            Add(fresh, entry.Kind, entry.Descriptor);
        }

        var bytes = WriteSegment(fresh, entries.ToList(), path, out _);
        if (bytes >= 0)
        {
            Interlocked.Increment(ref _segmentsRewrittenFresh);
            MetalArchiverFolder.Release(_segment);
            _segment = fresh;
            _recoveryKind = "rewritten from a fresh archive";
            _recoverySaved = entries.Length;
            return bytes;
        }

        MetalArchiverFolder.Release(fresh);
        var sequence = _segmentSequence;
        var written = WritePieces(entries, 0, entries.Length, ref sequence);
        Interlocked.Increment(ref _segmentsWrittenInPieces);
        _recoveryKind = "written in pieces";
        // The pieces are segments of their own, so this one ends: the next pipeline starts the
        // segment after the last piece (CloseSegment moves past the current sequence).
        _segmentSequence = Math.Max(sequence - 1, _segmentSequence);
        _closeAfterFlush = true;
        return written;
    }

    // Writes entries[start..start + count] as one segment at the sequence, or in halves when the
    // archiver refuses it whole; a single pipeline it refuses is dropped. The bytes written.
    private long WritePieces(SegmentEntry[] entries, int start, int count, ref int sequence)
    {
        var piece = entries.AsSpan(start, count).ToArray();
        var archive = NewArchive(null);
        if (archive == 0)
        {
            // No archive to write the piece into: its pipelines are in no file.
            _recoveryNotSaved += count;
            return 0;
        }

        try
        {
            foreach (var entry in piece)
            {
                Add(archive, entry.Kind, entry.Descriptor);
            }

            var refusedHere = (RefusedByArchiver is { } refused && piece.Any(entry => refused(entry.Descriptor))) ||
                count > RefusesArchivesOver;
            var bytes = refusedHere
                ? -1
                : Serialize(archive, SegmentPath(sequence), piece.Select(static entry => entry.Pair).Distinct().ToArray(), quiet: true);
            if (bytes >= 0)
            {
                sequence++;
                _recoverySaved += count;
                return bytes;
            }
        }
        finally
        {
            MetalArchiverFolder.Release(archive);
        }

        if (count == 1)
        {
            Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The archiver refused a pipeline, which is not stored: {Describe(entries[start])}");
            Interlocked.Increment(ref _pipelinesRefused);
            _recoveryNotSaved++;
            return 0;
        }

        var half = count / 2;
        return WritePieces(entries, start, half, ref sequence) + WritePieces(entries, start + half, count - half, ref sequence);
    }

    private long _segmentsRewrittenFresh;
    private long _segmentsWrittenInPieces;
    private long _segmentsLost;
    private long _pipelinesLost;
    private bool _closeAfterFlush;
    // The pipelines of the open segment its file holds (its last successful write), and what the
    // recovery of a failed write did: writer thread only.
    private int _segmentSaved;
    private string? _recoveryKind;
    private int _recoverySaved;
    private int _recoveryNotSaved;

    // Narrows entries[start..start + count], which do not archive as a whole, to the ones
    // that do not archive alone.
    private void FindRefused(SegmentEntry[] entries, int start, int count, string probe, List<SegmentEntry> refused)
    {
        if (count == 1)
        {
            refused.Add(entries[start]);
            return;
        }

        var half = count / 2;
        if (!Archives(entries, start, half, probe))
        {
            FindRefused(entries, start, half, probe, refused);
        }

        if (!Archives(entries, start + half, count - half, probe))
        {
            FindRefused(entries, start + half, count - half, probe, refused);
        }
    }

    private bool Archives(SegmentEntry[] entries, int start, int count, string probe)
    {
        if ((RefusedByArchiver is { } refused && entries.Skip(start).Take(count).Any(entry => refused(entry.Descriptor))) ||
            count > RefusesArchivesOver)
        {
            return false;
        }

        var archive = NewArchive(null);
        if (archive == 0)
        {
            return true;
        }

        try
        {
            for (var index = start; index < start + count; index++)
            {
                Add(archive, entries[index].Kind, entries[index].Descriptor);
            }

            return Serialize(archive, probe, null, quiet: true) >= 0;
        }
        finally
        {
            MetalArchiverFolder.Release(archive);
        }
    }

    // What tells a refused pipeline apart: its stages and the attachments it draws to.
    private static string Describe(SegmentEntry entry)
    {
        static string Name(nint descriptor, string selector)
        {
            var function = MetalNative.Send(descriptor, MetalNative.Selector(selector));
            return function == 0 ? "none" : MetalNative.ReadNsString(MetalNative.Send(function, MetalNative.Selector("name"))) ?? "?";
        }

        var descriptor = entry.Descriptor;
        var colors = MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments"));
        var formats = new List<string>();
        for (nuint index = 0; index < 8; index++)
        {
            var format = MetalNative.SendUInteger(
                MetalNative.SendAtIndex(colors, MetalNative.Selector("objectAtIndexedSubscript:"), index),
                MetalNative.Selector("pixelFormat"));
            if (format != 0)
            {
                formats.Add($"{index}:{format}");
            }
        }

        return $"{entry.Kind} {(entry.Kind == PipelineKind.Mesh ? "mesh" : "vertex")}=" +
               $"{Name(descriptor, entry.Kind == PipelineKind.Mesh ? "meshFunction" : "vertexFunction")} " +
               $"fragment={Name(descriptor, "fragmentFunction")} colors=[{string.Join(' ', formats)}] " +
               $"depth={MetalNative.SendUInteger(descriptor, MetalNative.Selector("depthAttachmentPixelFormat"))} " +
               $"stencil={MetalNative.SendUInteger(descriptor, MetalNative.Selector("stencilAttachmentPixelFormat"))} " +
               $"samples={MetalNative.SendUInteger(descriptor, MetalNative.Selector(entry.Kind == PipelineKind.Mesh ? "rasterSampleCount" : "sampleCount"))}";
    }

    // What the compiler service did on it.
    private MetalCompilerLoss WriteLibraries(PipelineKind kind, nint descriptor, UInt128 first, UInt128 second)
    {
        if (kind != PipelineKind.Compute && !StageEntryPointsDiffer(kind, descriptor))
        {
            return MetalCompilerLoss.None;
        }

        var archive = NewArchive(null);
        if (archive == 0)
        {
            return MetalCompilerLoss.None;
        }

        try
        {
            if (!Add(archive, kind, descriptor, out _, out var loss))
            {
                return loss;
            }

            var target = first != default ? first : second;
            var path = LibraryPath(target);
            var bytes = Serialize(archive, path);
            if (bytes < 0)
            {
                return MetalCompilerLoss.None;
            }

            _known.TryAdd(target, 0);
            Interlocked.Increment(ref _librariesWritten);
            NoteWritten(bytes);
            if (first != default && second != default)
            {
                var copy = LibraryPath(second);
                File.Copy(path, copy, overwrite: true);
                _known.TryAdd(second, 0);
                Interlocked.Increment(ref _librariesWritten);
                NoteWritten(bytes);
            }
        }
        finally
        {
            MetalArchiverFolder.Release(archive);
        }

        return MetalCompilerLoss.None;
    }

    // A file's library is found by entry point name, so a stage whose name another stage
    // in the same pipeline shares cannot be told apart in it.
    private static bool StageEntryPointsDiffer(PipelineKind kind, nint descriptor)
    {
        var first = MetalNative.Send(descriptor, MetalNative.Selector(kind == PipelineKind.Mesh ? "meshFunction" : "vertexFunction"));
        var second = MetalNative.Send(descriptor, MetalNative.Selector("fragmentFunction"));
        if (first == 0 || second == 0)
        {
            return true;
        }

        return !string.Equals(
            MetalNative.ReadNsString(MetalNative.Send(first, MetalNative.Selector("name"))),
            MetalNative.ReadNsString(MetalNative.Send(second, MetalNative.Selector("name"))),
            StringComparison.Ordinal);
    }

    private bool Add(nint archive, PipelineKind kind, nint descriptor) => Add(archive, kind, descriptor, out _, out _);

    private bool Add(nint archive, PipelineKind kind, nint descriptor, out string? refusal, out MetalCompilerLoss loss)
    {
        if (CompilerLossForTest?.Invoke(descriptor) is { } forced and not MetalCompilerLoss.None)
        {
            refusal = "the compiler service went away (test)";
            loss = forced;
            return false;
        }

        refusal = null;
        var selector = kind switch
        {
            PipelineKind.Compute => "addComputePipelineFunctionsWithDescriptor:error:",
            PipelineKind.Mesh => "addMeshRenderPipelineFunctionsWithDescriptor:error:",
            _ => "addRenderPipelineFunctionsWithDescriptor:error:",
        };
        nint error = 0;
        if (MetalCompilerService.Run(
                (ref nint next) => SendBoolError(archive, MetalNative.Selector(selector), descriptor, ref next) ? 1 : 0,
                $"a {kind} pipeline for the archive",
                ref error,
                out loss) != 0)
        {
            return true;
        }

        refusal = $"the archiver refused the {kind} pipeline: {MetalNative.DescribeError(error)}";
        Interlocked.Increment(ref _addsRefused);
        Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] A {kind} pipeline could not be archived: {MetalNative.DescribeError(error)}");
        return false;
    }

    private void LoadSegments()
    {
        var segments = new List<(int Sequence, string Path)>();
        var foreign = new List<FileInfo>();
        foreach (var path in System.IO.Directory.EnumerateFiles(_directory, SegmentPrefix + "*" + Extension))
        {
            var name = Path.GetFileNameWithoutExtension(path).AsSpan(SegmentPrefix.Length);
            var dash = name.IndexOf('-');
            if (dash < 0 || !int.TryParse(name[(dash + 1)..], NumberStyles.None, CultureInfo.InvariantCulture, out var sequence))
            {
                TryDelete(path);
                continue;
            }

            if (!name[..dash].SequenceEqual(_translatorStamp.AsSpan()))
            {
                // Another translator's pipelines. The ones whose shaders it changed are never
                // asked for again and age out under the budget like any unused file.
                foreign.Add(new FileInfo(path));
                continue;
            }

            segments.Add((sequence, path));
        }

        segments.Sort(static (left, right) => right.Sequence.CompareTo(left.Sequence));
        _segmentSequence = segments.Count == 0 ? 0 : segments[0].Sequence + 1;

        // After this build's own, newest first: a pair asks its segments in list order.
        foreign.Sort(static (left, right) => right.LastWriteTimeUtc.CompareTo(left.LastWriteTimeUtc));
        foreach (var file in foreign)
        {
            int id;
            lock (_archivesLock)
            {
                id = -1 - _foreignSegments.Count;
                _foreignSegments[id] = file.FullName;
            }

            segments.Add((id, file.FullName));
        }

        long listedBytes = 0;
        var listed = 0;
        foreach (var (sequence, path) in segments)
        {
            if (!TryReadPairs(path, out var pairs, out var length))
            {
                // Not a segment of this format, or one written before segments listed their
                // pairs: nothing says what it holds.
                Interlocked.Increment(ref _rejected);
                TryDelete(path);
                continue;
            }

            lock (_archivesLock)
            {
                foreach (var pair in pairs)
                {
                    if (!_segmentsByPair.TryGetValue(pair, out var sequences))
                    {
                        _segmentsByPair[pair] = sequences = [];
                    }

                    // Newest first, as the segments are taken.
                    sequences.Add(sequence);
                }
            }

            listedBytes += length;
            listed++;
        }

        _loadedSegments = listed;
        _loadedSegmentBytes = listedBytes;
        Console.Error.WriteLine(
            $"[METAL-V2][ARCHIVE] opened {_directory} libraries={_known.Count} segments={listed} " +
            $"segment_mb={listedBytes / 1048576.0:F1} other_translator_segments={foreign.Count}");
    }

    // Under _archivesLock: the resident segments of a pair's list as an NSArray retained for
    // the caller (zero when none is), each marked as just used.
    private nint ResidentArray(List<int> sequences)
    {
        nint array = 0;
        foreach (var sequence in sequences)
        {
            if (!_resident.TryGetValue(sequence, out var open))
            {
                continue;
            }

            open.Tick = ++_residentTick;
            if (array == 0)
            {
                array = MetalNative.Send(MetalNative.Send(MetalNative.Class("NSMutableArray"), SelAlloc), SelInit);
            }

            MetalNative.SendVoid(array, MetalNative.Selector("addObject:"), open.Archive);
        }

        return array;
    }

    // Outside _archivesLock: reads and checks the whole file, then has Metal read it again.
    // The archive and the file's length, or zero when the file fails its trailer or Metal
    // will not open it.
    private (nint Archive, long Length) ReadSegment(string path) =>
        TryVerify(path, out var length) && OpenArchive(path) is var archive and not 0 ? (archive, length) : (0, 0);

    // Under _archivesLock: an opened segment becomes resident, closing the least recently
    // used past ResidentLimit (never one of the lookup's: they are in wanted).
    private void AdmitSegment(int sequence, nint archive, long length, List<int> wanted)
    {
        while (_residentBytes + length > ResidentLimit)
        {
            var victim = -1;
            var oldest = long.MaxValue;
            foreach (var (key, segment) in _resident)
            {
                if (segment.Tick < oldest && !wanted.Contains(key))
                {
                    victim = key;
                    oldest = segment.Tick;
                }
            }

            if (victim < 0)
            {
                break;
            }

            MetalArchiverFolder.Release(_resident[victim].Archive);
            _residentBytes -= _resident[victim].Bytes;
            _resident.Remove(victim);
        }

        _resident[sequence] = new ResidentSegment(archive, length) { Tick = ++_residentTick };
        _residentBytes += length;
        Interlocked.Increment(ref _segmentsOpened);
    }

    private void DropSegment(int sequence, string path)
    {
        TryDelete(path);
        foreach (var pair in _segmentsByPair.Where(entry => entry.Value.Contains(sequence)).Select(static entry => entry.Key).ToArray())
        {
            _segmentsByPair[pair].Remove(sequence);
            if (_segmentsByPair[pair].Count == 0)
            {
                _segmentsByPair.Remove(pair);
            }
        }
    }

    // The writer's and the static precompile's threads (StoreLibrary).
    private void NoteWritten(long bytes)
    {
        if (Interlocked.Add(ref _writtenSinceTrim, bytes) < _budget / 16)
        {
            return;
        }

        lock (_trimLock)
        {
            if (Interlocked.Read(ref _writtenSinceTrim) >= _budget / 16)
            {
                Interlocked.Exchange(ref _writtenSinceTrim, 0);
                Trim();
            }
        }
    }

    // A guess (StoreLibrary) is written as if last used this long before MaxUnusedAge runs
    // out, so one no draw loads goes within a week instead of a month.
    internal static readonly TimeSpan GuessGrace = TimeSpan.FromDays(7);

    // Whether a file was used after it was written: a load or an open touches it.
    internal static bool UsedSinceWritten(FileInfo file) =>
        file.LastWriteTimeUtc - file.CreationTimeUtc > TimeSpan.FromMinutes(1);

    // Least recently used first, and the files never used since they were written before
    // every used one: a library's file is touched when it is loaded, a segment when it is
    // opened or written. Most of an archive that outgrew the budget was such files (the
    // static precompile's guesses), written recently, which least recently used alone kept
    // ahead of files the title loads. Before all of those go the files this build has no use
    // for: a guess of this session is written as long unused (GuessGrace) and would otherwise
    // make room for what an older build left.
    internal static IOrderedEnumerable<FileInfo> EvictionOrder(IEnumerable<FileInfo> files, DateTime buildSince) => files
        .OrderBy(file => OfBuild(file, buildSince))
        .ThenBy(static file => UsedSinceWritten(file))
        .ThenBy(static file => file.LastWriteTimeUtc);

    private void Trim()
    {
        var files = new DirectoryInfo(_directory).GetFiles("*" + Extension, SearchOption.AllDirectories);
        var total = 0L;
        foreach (var file in files)
        {
            total += file.Length;
        }

        if (total <= _budget)
        {
            return;
        }

        var startTotal = total;
        var removed = 0;
        var current = Path.GetFullPath(SegmentPath(_segmentSequence));
        foreach (var file in EvictionOrder(files, BuildSince).ToArray())
        {
            if (total <= _budget - _budget / 10)
            {
                break;
            }

            if (string.Equals(file.FullName, current, StringComparison.Ordinal))
            {
                continue;
            }

            if (UInt128.TryParse(Path.GetFileNameWithoutExtension(file.Name), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var key))
            {
                _known.TryRemove(key, out _);
            }

            total -= file.Length;
            removed++;
            TryDelete(file.FullName);
        }

        Removed = Removed with { BudgetFiles = Removed.BudgetFiles + removed, BudgetBytes = Removed.BudgetBytes + startTotal - total };
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[METAL-V2][ARCHIVE] removed {removed} files ({(startTotal - total) / 1048576.0:F1} MB) over the " +
            $"{_budget / 1048576.0:F0} MB budget, other builds' first, then unused since written, then least recently used"));
    }

    private nint NewArchive(string? path)
    {
        var descriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLBinaryArchiveDescriptor"), SelAlloc), SelInit);
        if (descriptor == 0)
        {
            return 0;
        }

        try
        {
            if (path is not null)
            {
                MetalNative.SendVoid(descriptor, MetalNative.Selector("setUrl:"), FileUrl(path));
            }

            nint error = 0;
            return MetalNative.Send(_device, MetalNative.Selector("newBinaryArchiveWithDescriptor:error:"), descriptor, ref error);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    private nint OpenArchive(string path)
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            return NewArchive(path);
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    // Serializes to a temporary name, appends the trailer (and the pairs of a segment) and
    // moves it into place, so a reader never sees a half-written file. The final length, or -1.
    private long Serialize(nint archive, string path, ulong[]? pairs = null, bool quiet = false) =>
        Serialize(archive, path, pairs, quiet, out _);

    // The same, with the reason a write failed.
    private long Serialize(nint archive, string path, ulong[]? pairs, bool quiet, out string? failure)
    {
        failure = null;
        // Unique per call: two archives of the process (tests) may write the same path.
        var temporary = string.Create(CultureInfo.InvariantCulture,
            $"{path}.{Environment.ProcessId}.{Interlocked.Increment(ref _temporarySerial)}.tmp");
        BeforeSerialize?.Invoke(path);
        nint error = 0;
        var folder = MetalArchiverFolder.ForSerializing(archive);
        var serialized = SendBoolError(archive, MetalNative.Selector("serializeToURL:error:"), FileUrl(temporary), ref error);
        MetalArchiverFolder.RemoveUnlessUsed(archive, folder);
        if (!serialized)
        {
            failure = MetalNative.DescribeError(error);
            if (!quiet)
            {
                Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] An archive could not be written: {failure}");
            }

            TryDelete(temporary);
            return -1;
        }

        if (!File.Exists(temporary))
        {
            // Success with no file: the archive holds what it held when it was last
            // serialized (the pipeline it was given again was in it already), and that file
            // is still there.
            return File.Exists(path) ? new FileInfo(path).Length : -1;
        }

        try
        {
            AppendTrailer(temporary, pairs);
            File.Move(temporary, path, overwrite: true);
            return new FileInfo(path).Length;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            failure = exception.Message;
            if (!quiet)
            {
                Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] An archive could not be written: {exception.Message}");
            }

            TryDelete(temporary);
            return -1;
        }
    }

    /// <summary>
    /// Appends the trailer that <see cref="TryVerify"/> checks to a serialized archive; a
    /// segment's first lists the shader pairs of its pipelines (<see cref="TryReadPairs"/>) in
    /// the bytes the trailer covers.
    /// </summary>
    internal static void AppendTrailer(string path, IReadOnlyCollection<ulong>? pairs = null)
    {
        var file = File.ReadAllBytes(path);
        var payload = file;
        if (pairs is { Count: > 0 })
        {
            payload = new byte[file.Length + pairs.Count * 8 + 8];
            file.CopyTo(payload, 0);
            var tail = payload.AsSpan(file.Length);
            var offset = 0;
            foreach (var pair in pairs)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(tail[offset..], pair);
                offset += 8;
            }

            BinaryPrimitives.WriteUInt32LittleEndian(tail[offset..], (uint)pairs.Count);
            BinaryPrimitives.WriteUInt32LittleEndian(tail[(offset + 4)..], IndexMagic);
        }

        Span<byte> trailer = stackalloc byte[TrailerBytes];
        WriteTrailer(payload, trailer);
        using var stream = new FileStream(path, FileMode.Append, FileAccess.Write);
        stream.Write(payload.AsSpan(file.Length));
        stream.Write(trailer);
    }

    /// <summary>
    /// The shader pairs a segment lists, read from the end of the file without checking the
    /// rest (<see cref="TryVerify"/> does when the segment is opened); false when the tail is
    /// not a trailer after a list.
    /// </summary>
    internal static bool TryReadPairs(string path, out ulong[] pairs, out long length)
    {
        pairs = [];
        length = 0;
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            length = stream.Length;
            Span<byte> tail = stackalloc byte[TrailerBytes + 8];
            if (length < tail.Length)
            {
                return false;
            }

            stream.Seek(-tail.Length, SeekOrigin.End);
            stream.ReadExactly(tail);
            var trailer = tail[8..];
            if (BinaryPrimitives.ReadUInt32LittleEndian(trailer) != TrailerMagic ||
                BinaryPrimitives.ReadUInt32LittleEndian(trailer[4..]) != FormatVersion ||
                BinaryPrimitives.ReadInt64LittleEndian(trailer[8..]) != length - TrailerBytes ||
                BinaryPrimitives.ReadUInt32LittleEndian(tail[4..]) != IndexMagic)
            {
                return false;
            }

            var count = BinaryPrimitives.ReadUInt32LittleEndian(tail);
            if (count == 0 || count * 8L + tail.Length > length)
            {
                return false;
            }

            var keys = new byte[count * 8];
            stream.Seek(-(tail.Length + keys.Length), SeekOrigin.End);
            stream.ReadExactly(keys);
            pairs = new ulong[count];
            for (var index = 0; index < pairs.Length; index++)
            {
                pairs[index] = BinaryPrimitives.ReadUInt64LittleEndian(keys.AsSpan(index * 8));
            }

            return true;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    internal static void WriteTrailer(ReadOnlySpan<byte> payload, Span<byte> trailer)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(trailer, TrailerMagic);
        BinaryPrimitives.WriteUInt32LittleEndian(trailer[4..], FormatVersion);
        BinaryPrimitives.WriteInt64LittleEndian(trailer[8..], payload.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(trailer[16..], XxHash64.HashToUInt64(payload));
    }

    /// <summary>Whether a file is a whole archive this format wrote; its length when it is.</summary>
    // The segment is hashed through a pooled buffer rather than read whole: segments run to
    // tens of megabytes, and one array per segment opened during play was a large object each
    // (Black Myth: Wukong's full collections).
    internal static bool TryVerify(string path, out long length)
    {
        length = 0;
        var buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(1 << 20);
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1);
            var total = stream.Length;
            if (total <= TrailerBytes)
            {
                return false;
            }

            Span<byte> trailer = stackalloc byte[TrailerBytes];
            stream.Seek(total - TrailerBytes, SeekOrigin.Begin);
            stream.ReadExactly(trailer);
            var payloadLength = total - TrailerBytes;
            if (BinaryPrimitives.ReadUInt32LittleEndian(trailer) != TrailerMagic ||
                BinaryPrimitives.ReadUInt32LittleEndian(trailer[4..]) != FormatVersion ||
                BinaryPrimitives.ReadInt64LittleEndian(trailer[8..]) != payloadLength)
            {
                return false;
            }

            stream.Seek(0, SeekOrigin.Begin);
            var hash = new XxHash64();
            for (var remaining = payloadLength; remaining > 0;)
            {
                var chunk = buffer.AsSpan(0, (int)Math.Min(remaining, buffer.Length));
                stream.ReadExactly(chunk);
                hash.Append(chunk);
                remaining -= chunk.Length;
            }

            if (BinaryPrimitives.ReadUInt64LittleEndian(trailer[16..]) != hash.GetCurrentHashAsUInt64())
            {
                return false;
            }

            length = total;
            return true;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return false;
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // Autoreleased.
    private static nint FileUrl(string path) =>
        MetalNative.Send(MetalNative.Class("NSURL"), MetalNative.Selector("fileURLWithPath:"), MetalNative.NsString(path));

    // A guess is written as last used before it was made (BackdateGuess), until something loads it.
    internal static bool IsUnusedGuess(FileInfo file) => file.CreationTimeUtc - file.LastWriteTimeUtc > TimeSpan.FromMinutes(1);

    /// <summary>
    /// A guess that would be made again now, because the game has created its program again: it gets the time a new one has
    /// (<see cref="GuessGrace"/>). A file something loaded keeps its time.
    /// </summary>
    public void RenewGuess(UInt128 key)
    {
        var file = new FileInfo(LibraryPath(key));
        if (file.Exists && IsUnusedGuess(file))
        {
            BackdateGuess(file.FullName);
        }
    }

    private void BackdateGuess(string path)
    {
        try
        {
            File.SetLastWriteTimeUtc(path, DateTime.UtcNow - (_maxUnused > GuessGrace ? _maxUnused - GuessGrace : TimeSpan.Zero));
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Only the eviction order depends on it.
        }
    }

    private static void Touch(string path)
    {
        try
        {
            File.SetLastWriteTimeUtc(path, DateTime.UtcNow);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Only the eviction order depends on it.
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Another start may hold it; the next trim tries again.
        }
    }

    // Creates this archive's directory and holds its lease shared. A start removing the
    // directory holds the lease exclusively for the moment it takes, so the open is tried again
    // (and the directory made again) until that start is done.
    private void TakeLease()
    {
        const int Attempts = 40;
        Exception? last = null;
        for (var attempt = 0; attempt < Attempts; attempt++)
        {
            try
            {
                System.IO.Directory.CreateDirectory(_libraries);
                _lease = new FileStream(Path.Combine(_directory, LeaseName), FileMode.OpenOrCreate, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                return;
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                last = exception;
                Thread.Sleep(25);
            }
        }

        // Without it only LiveWriteGrace keeps another build's start from removing the directory.
        Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] The directory's lease could not be taken: {last?.Message}");
        System.IO.Directory.CreateDirectory(_libraries);
    }

    // Removes another build's or OS's directory unless an open archive holds its lease or
    // something in it was written since liveBefore (the lease of a build that takes none, or
    // of a file system that locks nothing).
    private static void RemoveUnlessLive(string other, DateTime liveBefore)
    {
        FileStream? lease = null;
        try
        {
            var path = Path.Combine(other, LeaseName);
            if (File.Exists(path))
            {
                // Exclusive: fails while any open archive holds it shared.
                lease = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            }

            if (!WrittenSince(other, liveBefore))
            {
                TryDeleteDirectory(other);
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // Held, or gone meanwhile: not this start's to remove.
        }
        finally
        {
            lease?.Dispose();
        }
    }

    // Whether anything in the tree of path was written at or after since.
    private static bool WrittenSince(string path, DateTime since)
    {
        try
        {
            var directory = new DirectoryInfo(path);
            return directory.LastWriteTimeUtc >= since ||
                directory.EnumerateFileSystemInfos("*", SearchOption.AllDirectories).Any(entry => entry.LastWriteTimeUtc >= since);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return true;
        }
    }

    private static void TryDeleteDirectory(string path)
    {
        try
        {
            System.IO.Directory.Delete(path, recursive: true);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // The next start tries again.
        }
    }

    private static string Hex64(ulong value) => value.ToString("x16", CultureInfo.InvariantCulture);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    [return: MarshalAs(UnmanagedType.I1)]
    private static partial bool SendBoolError(nint receiver, nint selector, nint argument, ref nint error);
}
