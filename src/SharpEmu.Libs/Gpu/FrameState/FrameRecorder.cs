// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Gpu.FrameState;

/// <summary>
/// Records a few frames of a running game, for a replay without the game (docs/macos/frame-replay.md). Exists only under
/// <c>SHARPEMU_FRAME_RECORD_DIR</c>; the live switch <c>SHARPEMU_FRAME_RECORD=N</c> then records the next N frames.
/// </summary>
/// <remarks>
/// <para><b>Start.</b> At a frame boundary the guest's call waits here while the GPU finishes and writes its images back; then
/// guest memory is saved, with the mappings and the queues' registers. The guest's other threads run on: every page they may write is
/// watched first, so what they store meanwhile is recorded like any later store.</para>
/// <para><b>Guest stores.</b> A native store into a watched page faults into <see cref="TryTakeFault"/>, which keeps the page as it
/// was and lets the store go; the next look watches the page again and records the words that changed. Stores the emulator makes for
/// the guest pass no watch and say so themselves (<see cref="FrameRecordHooks.HostStored"/>). The stacks of guest threads are never
/// watched and compared at each frame. A word that changed to a value the GPU was told to write there is the GPU's.</para>
/// <para><b>Order.</b> A guest thread acts on what the GPU told it: labels, interrupts, flips, frame boundaries. Each is an event at
/// the place the guest could first know of it, and the replay waits there: nothing the guest did after it happens before it.</para>
/// </remarks>
public sealed unsafe partial class FrameRecorder
{
    public const string FolderVariable = "SHARPEMU_FRAME_RECORD_DIR";
    public const string LimitVariable = "SHARPEMU_FRAME_RECORD_MAX_GB";
    // What stays free on the disk (a test writes megabytes and needs none).
    public static long KeepFreeBytes { get; set; } = 40L << 30;
    // One request looks at frame after frame for a start, this long at most; each time the queues get this long to finish what they
    // have. The writing back of the images, once begun, and the last frame's end have a limit of their own.
    internal static TimeSpan MostSearch = TimeSpan.FromSeconds(60);
    internal static TimeSpan MostQueueWait = TimeSpan.FromSeconds(4);
    private static readonly TimeSpan MostIdleWait = TimeSpan.FromSeconds(60);
    // While frames are recorded the guest is never this long without a word, and all of them take no longer than that.
    internal static TimeSpan MostSilence = TimeSpan.FromSeconds(20);
    internal static TimeSpan MostRecording = TimeSpan.FromSeconds(180);
    private static readonly TimeSpan TellEvery = TimeSpan.FromSeconds(2);
    // Within a look, on the thread that looks: 0 before the labels or pages are read (again), then each page once it was read (tests).
    internal static Action<ulong>? BetweenReads;
    // How long the watch over a recording waits for the lock before it says that somebody never gives it back.
    private static readonly TimeSpan MostGateWait = TimeSpan.FromSeconds(4);
    // A recording that broke off is begun again this often.
    private const int MostRestarts = 2;
    // The replay holds the events in one array.
    private const long MostEventBytes = 2_000_000_000;
    private const long EnoughEventBytes = 1_200_000_000;
    // Looks that must find a page unchanged before it is watched again: one the guest writes all the time stays open, and is compared.
    private const int QuietLooks = 3;
    private static readonly TimeSpan QuietTime = TimeSpan.FromMilliseconds(2);
    // How often one look reads labels and pages before it keeps the guest from storing meanwhile.
    private const int MostPasses = 3;
    private const int MostNamed = 20;
    private const ulong Page = TrackerLayout.PageBytes;
    // As much as the host protects at once.
    private const ulong FaultBytes = Page < 0x4000 ? 0x4000 : Page;
    private const ulong BlockBytes = PagesPerBlock * Page;
    private const int PagesPerBlock = TrackerLayout.PagesPerBlock;
    // Memory no watch reaches (it lies outside the GPU's address space) is compared by hash: before each submission while small.
    private const ulong SmallUnwatchedBytes = 4UL << 20;

    private enum Phase
    {
        Armed,
        Saving,
        Recording,
        // The guest's part is complete; the GPU still works on the last frame, and asks and writes for it.
        Closing,
    }

    // A page the guest may write now: what of it the recording has already.
    private sealed class OpenPage(byte[] known, bool whole)
    {
        public byte[] Known { get; } = known;

        // Opened while memory was being saved: which of its contents went into the file is unknown, so all of it is recorded once.
        public bool Whole { get; set; } = whole;

        // Looks that found it unchanged since the last that did not, and when that was.
        public int Quiet { get; set; }

        public long Changed { get; set; } = Stopwatch.GetTimestamp();

        // What the look under way read last, and whether it found the page changed.
        public byte[]? Now { get; set; }

        public bool Read { get; set; }
    }

    private readonly string _root;
    private readonly long _mostBytes;
    private readonly IGuestBackedSpace _guest;
    private readonly GuestGpuMemory _memory;
    private readonly IFrameStateBackend? _given;

    // The graphics backend is there before the first frame, not always before guest memory is.
    private IFrameStateBackend? Backend => _given ?? GuestGpu.Current as IFrameStateBackend;
    private readonly byte* _backing;

    // Guards everything below but the notes. Never taken by code that holds a page-guard lock.
    private readonly object _gate = new();
    private readonly Dictionary<ulong, PageMask> _watched = [];
    private readonly Dictionary<ulong, OpenPage> _dirty = [];
    private readonly HashSet<ulong> _explained = [];
    private bool _stopped;
    private volatile Phase _phase;
    private int _requested;
    private int _attempts;
    private int _restarts;
    private long _searchStart;
    private readonly List<string> _refusals = [];
    // What the guest did while memory was being saved: the first events.
    private readonly List<(FrameEventKind Kind, byte[] Body)> _early = [];
    private bool _sawBoundary;
    private ulong _boundaryTicket;

    private string _folder = "";
    private FrameState? _state;
    private FileStream? _events;
    private ConcurrentDictionary<ulong, ulong[]> _hashes = [];
    private List<(ulong Address, ulong Size)> _unwatched = [];
    private readonly Dictionary<ulong, ulong> _unwatchedHashes = [];
    // What fibers run on, or ran on in this recording: merged, in pages as large as the host protects.
    private (ulong Start, ulong End)[] _stacks = [];
    // Bytes recorded as the guest's, by page.
    private readonly Dictionary<ulong, long> _guestBytes = [];
    private ulong _unwatchedBytes;
    private object? _viewSnapshot;
    private FrameView[] _views = [];
    private long _pageBytes;
    private long _storedBytes;
    private double _snapshotSeconds;
    private int _frames;
    private int _boundaries;
    private int _eventCount;
    private int _submissions;
    private int _labelsSeen;
    private long _hostStores;
    // For the log alone: read and counted without the lock.
    private int _faults;
    private int _looks;
    private long _lookTicks;
    private long _told;
    private long _writeBytes;
    private long _ambiguousBytes;
    private readonly uint[] _progress = new uint[8];
    private string[] _lost = [];
    private byte[] _displayBytes = [];
    private Timer? _tick;
    private Timer? _guard;
    private int _guarding;
    // When the guest last sent something (a fault is no progress: a thread can meet the same one for ever), and when what is waited for began.
    private long _heard;
    private long _since;
    private long _lastLook;
    private TimeSpan _lookCost;

    // What the GPU was told to write, from the threads that record its work.
    private readonly object _notes = new();
    private readonly Dictionary<ulong, List<uint>> _gpuWords = [];
    private readonly Dictionary<ulong, List<byte[]>> _awaited = [];
    // The longest write at each start: a frame writes the same ranges again and again.
    private readonly Dictionary<ulong, ulong> _gpuRanges = [];
    // The FaultBytes pages that hold a label still awaited, or one that was.
    private readonly HashSet<ulong> _awaitedPages = [];
    private long _unboundedWrites;

    internal FrameRecorder(string root, long mostBytes, GuestGpuMemory memory, IFrameStateBackend? backend)
    {
        _root = root;
        _mostBytes = mostBytes;
        _guest = memory.AddressSpace as IGuestBackedSpace ?? throw new InvalidOperationException("Frames can be recorded only of guest memory with one backing object.");
        _memory = memory;
        _given = backend;
        _backing = (byte*)_guest.BackingAliasRange.Base;
        if (_backing == null)
        {
            throw new InvalidOperationException("Frames cannot be recorded: guest memory has no second view of its backing object.");
        }
    }

    internal bool IsRecording => _phase == Phase.Recording;

    /// <summary>The folder of the last finished recording (tests).</summary>
    internal string? Finished { get; private set; }

    internal string? LastError { get; private set; }

    internal void Request(int frames)
    {
        if (frames == 0)
        {
            return;
        }

        if (Backend is null)
        {
            Fail("this GPU backend cannot save its state");
            return;
        }

        if (_stopped)
        {
            return;
        }

        if (_phase != Phase.Armed || Interlocked.CompareExchange(ref _requested, frames, 0) != 0)
        {
            Say("WARN", "a recording is under way already; this request is dropped");
            return;
        }

        Volatile.Write(ref _since, Stopwatch.GetTimestamp());
        var period = TimeSpan.FromMilliseconds(Math.Clamp(MostSilence.TotalMilliseconds / 10, 10, 1000));
        Interlocked.Exchange(ref _guard, new Timer(_ => Guard(), null, period, period))?.Dispose();
    }

    /// <summary>The game ends: what is under way is given up while its memory is there.</summary>
    public void Stop()
    {
        lock (_gate)
        {
            if (_stopped)
            {
                return;
            }

            _stopped = true;
            const string why = "the game ended before its frames were recorded";
            if (_phase != Phase.Armed)
            {
                Abandon(new InvalidDataException(why), final: true);
            }
            else if (Volatile.Read(ref _requested) != 0)
            {
                Fail(why);
            }
        }
    }

    // ---- what the guest's calls give the GPU side ----

    private void TakeRecord(FrameRecordKind type, ReadOnlySpan<byte> payload)
    {
        NoteHeard();
        if (_phase == Phase.Armed && (!IsCut(type) || Volatile.Read(ref _requested) == 0 || !Begin()))
        {
            return;
        }

        lock (_gate)
        {
            if (_phase != Phase.Recording)
            {
                return;
            }

            try
            {
                Look();
                var cut = IsCut(type);
                if (cut && _boundaries > 0 && _boundaries < _frames && _events!.Position > EnoughEventBytes)
                {
                    Say("WARN", $"{_events.Position >> 20} MiB of events after {_boundaries} of {_frames} frames: the recording ends here");
                    _frames = _boundaries;
                }

                if (cut && _boundaries++ == _frames)
                {
                    LookAtUnwatched();
                    _phase = Phase.Closing;
                }

                if (_phase == Phase.Recording)
                {
                    switch (type)
                    {
                        case FrameRecordKind.SubmitCommandStream:
                            _submissions++;
                            if (_unwatchedBytes <= SmallUnwatchedBytes)
                            {
                                LookAtUnwatched();
                            }

                            break;
                        case FrameRecordKind.FrameBoundary or FrameRecordKind.FlipRequest:
                            LookAtUnwatched();
                            break;
                    }

                    var number = (uint)type;
                    Append(FrameEventKind.Record, MemoryMarshal.AsBytes(new ReadOnlySpan<uint>(in number)), payload);
                    return;
                }
            }
            catch (Exception exception)
            {
                Abandon(exception);
                return;
            }
        }

        Close();
    }

    // The answers to what the GPU side asks about the last frame, and the ranges it writes, belong to the recording. The guest's
    // records wait meanwhile.
    private void Close()
    {
        Exception? failure = null;
        try
        {
            var settled = Task.Factory.StartNew(Backend!.Settle, TaskCreationOptions.LongRunning);
            if (!settled.Wait(MostIdleWait))
            {
                failure = new TimeoutException($"the GPU did not finish the last frame within {MostIdleWait.TotalSeconds:F0} s");
            }
        }
        catch (AggregateException exception)
        {
            failure = exception.InnerException ?? exception;
        }

        lock (_gate)
        {
            if (_phase != Phase.Closing)
            {
                return;
            }

            try
            {
                if (failure is not null)
                {
                    throw failure;
                }

                Finish();
            }
            catch (Exception exception)
            {
                Abandon(exception);
            }
        }
    }

    // A call that waited for the GPU has come to its end, and the guest is about to hear so.
    private void TakeCall(FrameCallKind call, ReadOnlySpan<byte> request)
    {
        NoteHeard();
        if (_phase == Phase.Armed)
        {
            return;
        }

        lock (_gate)
        {
            try
            {
                if (LookOrFollow())
                {
                    AppendCall((uint)call, request, default);
                }
            }
            catch (Exception exception)
            {
                Abandon(exception);
            }
        }
    }

    // The memory manager hears of a mapping: before one goes, after one has come.
    private void TakeSpan(FrameSpanChange change, ulong address, ulong size, GuestPageProtection protection)
    {
        if (_phase == Phase.Armed)
        {
            return;
        }

        lock (_gate)
        {
            try
            {
                if (_phase == Phase.Armed)
                {
                    return;
                }

                var recorded = LookOrFollow();
                if (change == FrameSpanChange.Unregister)
                {
                    if (recorded)
                    {
                        AppendSpan(change, address, size, protection);
                    }

                    Unwatch(address, size);
                    return;
                }

                // Watched before it is read: a store after the read is a fault.
                Watch(address, size);
                if (!recorded)
                {
                    return;
                }

                if (change == FrameSpanChange.Register)
                {
                    RecordContent(address, size, zeros: _phase == Phase.Saving);
                }

                AppendSpan(change, address, size, protection);
            }
            catch (Exception exception)
            {
                Abandon(exception);
            }
        }
    }

    private void AppendSpan(FrameSpanChange change, ulong address, ulong size, GuestPageProtection protection)
    {
        Span<byte> bytes = stackalloc byte[24];
        MemoryMarshal.Write(bytes, (uint)change);
        MemoryMarshal.Write(bytes[4..], (uint)protection);
        MemoryMarshal.Write(bytes[8..], address);
        MemoryMarshal.Write(bytes[16..], size);
        Append(FrameEventKind.Span, bytes, default);
    }

    // The emulator has stored for the guest, through a view no watch covers.
    private void TakeHostStore(ulong address, ulong size)
    {
        if (_phase is not (Phase.Recording or Phase.Saving))
        {
            return;
        }

        lock (_gate)
        {
            try
            {
                if (_phase is not (Phase.Recording or Phase.Saving))
                {
                    return;
                }

                _hostStores++;
                for (var end = address + size; address < end;)
                {
                    var page = address & ~(Page - 1);
                    var length = Math.Min(end, page + Page) - address;
                    if (!_dirty.ContainsKey(page))
                    {
                        if (KeepAndRelease(page & ~(FaultBytes - 1)) && _dirty.TryGetValue(page, out var open))
                        {
                            // What was there before is gone. Taken as the opposite, every word of the range has changed; only a word
                            // the GPU wrote with the same value stays the GPU's.
                            foreach (ref var value in open.Known.AsSpan((int)(address - page), (int)length))
                            {
                                value = (byte)~value;
                            }
                        }
                        else if (!Touches(_stacks, page, page + Page))
                        {
                            // Not the guest's to write, or outside the GPU's spans: no look comes by here.
                            _ = LookOrFollow();
                            RecordContent(address, length, zeros: true);
                        }
                    }

                    address += length;
                }
            }
            catch (Exception exception)
            {
                Abandon(exception);
            }
        }
    }

    private void TakeStack(ulong start, ulong end)
    {
        lock (_gate)
        {
            if (_phase != Phase.Armed)
            {
                LeaveStack(start, end);
            }
        }
    }

    // True when what follows is recorded. While memory is being saved the pages have to wait, the mappings must not.
    private bool LookOrFollow()
    {
        switch (_phase)
        {
            case Phase.Recording:
                Look();
                return true;
            case Phase.Saving:
                FollowViews();
                return true;
            default:
                return false;
        }
    }

    /// <summary>A guest store met a watch: true when it was this recorder's (the page may have other watchers).</summary>
    internal bool TryTakeFault(ulong address)
    {
        if (_phase == Phase.Armed)
        {
            return false;
        }

        _faults++;
        lock (_gate)
        {
            if (_phase == Phase.Armed)
            {
                return false;
            }

            try
            {
                return KeepAndRelease(address & ~(FaultBytes - 1));
            }
            catch (Exception exception)
            {
                // Takes every watch back, this page's too: the store goes on.
                Abandon(exception);
                return true;
            }
        }
    }

    // ---- what the GPU side tells the guest ----

    /// <summary>Before the guest is told: what it does next may follow from it.</summary>
    private void NoteProgress(FrameProgress kind)
    {
        if (_phase != Phase.Recording)
        {
            return;
        }

        lock (_gate)
        {
            if (_phase == Phase.Recording)
            {
                Look();
                ReadOnlySpan<uint> words = [(uint)kind, ++_progress[(int)kind]];
                Append(FrameEventKind.Progress, MemoryMarshal.AsBytes(words), default);
            }
        }
    }

    // What the guest's libraries answered the GPU side.
    private void NoteAnswer(FrameAnswerKind kind, byte[] question, byte[] answer)
    {
        if (_phase is not (Phase.Recording or Phase.Closing))
        {
            return;
        }

        lock (_gate)
        {
            if (_phase is Phase.Recording or Phase.Closing)
            {
                _state!.Answers.Add(((uint)kind, question, answer));
            }
        }
    }

    private void NoteGpuWrite(ulong address, ulong size, OverlapWrite origin)
    {
        lock (_notes)
        {
            if (origin == OverlapWrite.Unbounded)
            {
                _unboundedWrites++;
            }
            else if (size != 0)
            {
                _gpuRanges[address] = Math.Max(size, _gpuRanges.GetValueOrDefault(address));
            }
        }
    }

    private void NoteGpuValue(ulong address, ReadOnlySpan<byte> value)
    {
        lock (_notes)
        {
            for (var at = 0; at + sizeof(uint) <= value.Length; at += sizeof(uint))
            {
                var key = address + (ulong)at;
                if (!_gpuWords.TryGetValue(key, out var values))
                {
                    _gpuWords[key] = values = [];
                }

                var word = MemoryMarshal.Read<uint>(value[at..]);
                if (!values.Contains(word))
                {
                    values.Add(word);
                }
            }

            address += (ulong)FrameRecordingFiles.LabelStart(value.Length);
            value = value[FrameRecordingFiles.LabelStart(value.Length)..];

            if (!_awaited.TryGetValue(address, out var awaited))
            {
                _awaited[address] = awaited = [];
                _awaitedPages.Add(address & ~(FaultBytes - 1));
            }

            awaited.Add(value.ToArray());
        }
    }

    // ---- start and end ----

    // A frame ends where the guest says so; a title that never does ends one with each flip it asks for.
    private bool IsCut(FrameRecordKind type)
    {
        _sawBoundary |= type == FrameRecordKind.FrameBoundary;
        return type == FrameRecordKind.FrameBoundary || (!_sawBoundary && type == FrameRecordKind.FlipRequest);
    }

    private bool Begin()
    {
        var clock = Stopwatch.StartNew();
        _frames = Volatile.Read(ref _requested);
        if (_frames == 0)
        {
            return false;
        }

        if (_attempts++ == 0 && _restarts == 0)
        {
            _searchStart = Stopwatch.GetTimestamp();
            _refusals.Clear();
        }

        try
        {
            _folder = Path.Combine(_root, $"frames-{DateTime.UtcNow.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture)}-{Environment.ProcessId}");
            Directory.CreateDirectory(_folder);
            var free = new DriveInfo(Path.GetFullPath(_folder)).AvailableFreeSpace;
            var most = Math.Min(_mostBytes, free - KeepFreeBytes);
            if (most < 1L << 30)
            {
                throw new IOException($"{free >> 30} GiB are free and {KeepFreeBytes >> 30} GiB have to stay free");
            }

            var state = new FrameState { Start = DescribeRun() };
            lock (_gate)
            {
                RefuseWhenStopped();
                Reset();
                _state = state;
                _phase = Phase.Saving;
                AttachMappings();
                state.Views = _views = SnapshotViews(out _viewSnapshot);
                _memory.ForEachSpan((address, size) =>
                {
                    for (var end = address + size; address < end;)
                    {
                        var protection = _memory.Pages.Permissions.Lookup(address, out var valid);
                        valid = Math.Min(valid <= address ? end : valid, end);
                        state.Spans.Add((address, valid - address, (uint)protection));
                        address = valid;
                    }
                });
                _stacks = Merge(_memory.Pages.Stacks.Snapshot.Select(static stack => WholeFaultPages(stack.Start, stack.End)));
                foreach (var (address, size, _) in state.Spans)
                {
                    Watch(address, size);
                }
            }

            SaveLibraries(state);
            // Off this thread: it has a limit.
            var bytes = new MemoryStream();
            var writer = new BinaryWriter(bytes);
            // 0: the queues still work; 1: the state is being saved; 2: given up, the work in the queue does nothing any more.
            var step = 0;
            using var begun = new ManualResetEventSlim();
            var begin = begun;
            var lost = Task.Factory.StartNew(() => Backend!.SaveFrameState(writer, () =>
            {
                if (Interlocked.CompareExchange(ref step, 1, 0) != 0)
                {
                    return false;
                }

                begin.Set();
                return true;
            }), TaskCreationOptions.LongRunning);
            // A backend that fails before it asks ends the wait as well.
            for (var waited = Stopwatch.StartNew(); !begun.Wait(1) && !lost.IsCompleted;)
            {
                if (waited.Elapsed > MostQueueWait && Interlocked.CompareExchange(ref step, 2, 0) == 0)
                {
                    _ = lost.ContinueWith(static late => _ = late.Exception, TaskContinuationOptions.OnlyOnFaulted);
                    throw new TimeoutException($"the queues did not finish what they had within {MostQueueWait.TotalSeconds:F0} s: {Backend!.DescribeQueues()}");
                }
            }

            var idle = clock.Elapsed.TotalSeconds;
            if (!lost.Wait(MostIdleWait))
            {
                throw new TimeoutException($"the GPU's work and its images did not reach guest memory within {MostIdleWait.TotalSeconds:F0} s");
            }

            writer.Flush();
            state.Backend = bytes.ToArray();
            _lost = [.. lost.Result];
            var ranges = state.Views.Select(static view => (view.Offset, view.Size)).ToList();
            (_pageBytes, _storedBytes) = FramePages.Save(
                Path.Combine(_folder, FrameRecordingFiles.Pages), _backing, ranges, most, _hashes);
            lock (_gate)
            {
                RefuseWhenStopped();
                FindUnwatched(state);
                state.DisplayTable = _displayBytes = DisplayTable();
                _events = new FileStream(Path.Combine(_folder, FrameRecordingFiles.Events), FileMode.CreateNew, FileAccess.Write, FileShare.Read, 1 << 20);
                foreach (var (kind, body) in _early)
                {
                    Append(kind, body, default);
                }

                _early.Clear();
                FrameRecordHooks.Attach(NoteGpuWrite, NoteGpuValue);
                _since = _heard = Stopwatch.GetTimestamp();
                _phase = Phase.Recording;
                _snapshotSeconds = clock.Elapsed.TotalSeconds;
            }

            _tick = new Timer(_ => Tick(), null, 1, 1);
            Volatile.Write(ref _requested, 0);
            Say("INFO", $"start found at frame boundary {_attempts} after the request, {Stopwatch.GetElapsedTime(_searchStart).TotalSeconds:F1} s of looking: " +
                $"every queue between two submissions after {idle * 1000:F0} ms");
            _attempts = 0;
            Say("INFO", $"recording {_frames} frames into {_folder}: {_pageBytes >> 20} MiB of guest memory saved as {_storedBytes >> 20} MiB in " +
                $"{_snapshotSeconds:F1} s, {state.Views.Length} views, {state.Spans.Count} spans, {state.Records.Count} state records");
            return true;
        }
        catch (Exception exception)
        {
            lock (_gate)
            {
                Abandon(exception is AggregateException { InnerException: { } inner } ? inner : exception);
            }

            return false;
        }
    }

    private void RefuseWhenStopped()
    {
        if (_stopped)
        {
            throw new InvalidDataException("the game ended before its frames were recorded");
        }
    }

    private void NoteHeard()
    {
        if (_phase != Phase.Armed)
        {
            Volatile.Write(ref _heard, Stopwatch.GetTimestamp());
        }
    }

    // On a timer from the request to its end. A recording that stands still is given up: the game gets its pages back whatever
    // became of it, and the request does not wait for ever for a frame that never comes.
    private void Guard()
    {
        if (Interlocked.Exchange(ref _guarding, 1) != 0)
        {
            return;
        }

        try
        {
            var phase = _phase;
            if (phase is Phase.Recording or Phase.Closing && Stopwatch.GetElapsedTime(_told) > TellEvery)
            {
                _told = Stopwatch.GetTimestamp();
                Say("INFO", $"{(phase == Phase.Closing ? "the GPU finishes the last frame" : "recording")}: {Reached()}");
            }

            // The start and the end have limits of their own.
            if (phase is not (Phase.Armed or Phase.Recording) || StandsStill(phase) is not { } why)
            {
                return;
            }

            // Asks locks of the engine, which may be what stands still.
            var queues = Task.Factory.StartNew(() => Backend!.DescribeQueues(), TaskCreationOptions.LongRunning);
            why += $"; {(queues.Wait(MostGateWait) ? queues.Result : "the queues do not answer")}";
            if (!Monitor.TryEnter(_gate, MostGateWait))
            {
                Say("ERROR", $"a thread keeps the recorder's lock for more than {MostGateWait.TotalSeconds:F0} s: its page watches are taken back without it");
                Detach();
                _phase = Phase.Armed;
                UnwatchAll();
                Fail(why);
                return;
            }

            try
            {
                if (_phase != phase || StandsStill(phase) is null)
                {
                    return;
                }

                if (phase == Phase.Recording)
                {
                    Abandon(new TimeoutException(why), final: true);
                }
                else
                {
                    Fail(why);
                }
            }
            finally
            {
                Monitor.Exit(_gate);
            }
        }
        catch (Exception exception)
        {
            Say("ERROR", $"the watch over the recording failed: {exception}");
        }
        finally
        {
            Volatile.Write(ref _guarding, 0);
        }
    }

    private string Reached() =>
        $"{_boundaries} of {_frames} frames, {_submissions} submissions, {_eventCount} events, {_faults} faults, {_dirty.Count} pages open " +
        $"and {_hostStores} stores of the emulator, {_looks} looks in {_lookTicks * 1000 / Stopwatch.Frequency} ms, last word " +
        $"{Stopwatch.GetElapsedTime(Volatile.Read(ref _heard)).TotalSeconds:F1} s ago";

    private string? StandsStill(Phase phase)
    {
        if (phase == Phase.Armed)
        {
            return Volatile.Read(ref _requested) != 0 && _attempts == 0 && Stopwatch.GetElapsedTime(Volatile.Read(ref _since)) > MostSearch
                ? $"no frame boundary came within {MostSearch.TotalSeconds:F0} s of the request"
                : null;
        }

        var silent = Stopwatch.GetElapsedTime(Volatile.Read(ref _heard));
        var whole = Stopwatch.GetElapsedTime(Volatile.Read(ref _since));
        return silent > MostSilence
            ? $"the game has sent nothing for {silent.TotalSeconds:F0} s ({Reached()})"
            : whole > MostRecording ? $"the frames did not end within {MostRecording.TotalSeconds:F0} s ({Reached()})" : null;
    }

    private void Tick()
    {
        if (!Monitor.TryEnter(_gate))
        {
            return;
        }

        try
        {
            if (_phase != Phase.Recording)
            {
                return;
            }

            // Looks take at most a fifth of the time. Labels are looked at every time: they come and go.
            if (Stopwatch.GetElapsedTime(_lastLook) < _lookCost * 4)
            {
                LookAtLabels();
                return;
            }

            var start = Stopwatch.GetTimestamp();
            Look();
            _lastLook = Stopwatch.GetTimestamp();
            _lookCost = Stopwatch.GetElapsedTime(start, _lastLook);
        }
        catch (Exception exception)
        {
            Abandon(exception);
        }
        finally
        {
            Monitor.Exit(_gate);
        }
    }

    // Caller holds the gate.
    private void Finish()
    {
        Detach();
        var state = _state!;
        // What the guest stored since the last recorded frame is no part of it.
        foreach (var page in _dirty.Keys)
        {
            NoteExplained(page, Page);
        }

        CountAmbiguousBytes();
        var unexplained = CountUnexplainedPages(out var example);
        _phase = Phase.Armed;
        _tick?.Dispose();
        UnwatchAll();
        _events!.Dispose();
        state.Save(Path.Combine(_folder, FrameRecordingFiles.State));
        var header = new FrameRecordingHeader
        {
            Frames = _frames,
            BackingBytes = _guest.BackingAliasRange.Size,
            PageBytes = _pageBytes,
            StoredBytes = _storedBytes,
            EventBytes = new FileInfo(Path.Combine(_folder, FrameRecordingFiles.Events)).Length,
            Events = _eventCount,
            Submissions = _submissions,
            GuestWriteBytes = _writeBytes,
            LabelsSeen = _labelsSeen,
            AmbiguousBytes = _ambiguousBytes,
            UnexplainedPages = unexplained,
            SnapshotSeconds = _snapshotSeconds,
            Lost = _lost,
            TitleId = VideoOutExports.GetApplicationTitleId(),
            Settings = FrameRecordingFiles.ReadSettings(),
        };
        File.WriteAllText(Path.Combine(_folder, FrameRecordingFiles.Header), JsonSerializer.Serialize(header, FrameRecordingFiles.Json));
        Finished = _folder;
        foreach (var lost in _lost.Take(MostNamed))
        {
            Say("WARN", $"not in the recording: {lost}");
        }

        if (_lost.Length > MostNamed)
        {
            Say("WARN", $"not in the recording: {_lost.Length - MostNamed} more, all in {FrameRecordingFiles.Header}");
        }

        if (unexplained != 0)
        {
            Say("WARN", $"{unexplained} pages changed with no store recorded for them (first at backing 0x{example:X}; {_unboundedWrites} GPU writes " +
                "named no range): a replay that depends on them differs");
        }

        Say("INFO", $"done: {_folder}, {_submissions} submissions, {_eventCount} events, {_writeBytes >> 10} KiB of guest stores " +
            $"({_ambiguousBytes >> 10} KiB of them where the GPU writes too), {_labelsSeen} labels, {_hostStores} stores of the emulator itself");
        Reset();
        _restarts = 0;
        Interlocked.Exchange(ref _guard, null)?.Dispose();
        LiveSwitches.FrameRecord.SetNow(0);
    }

    // Caller holds the gate.
    private void Abandon(Exception exception, bool final = false)
    {
        var started = _phase is Phase.Recording or Phase.Closing;
        Detach();
        _phase = Phase.Armed;
        _tick?.Dispose();
        try
        {
            UnwatchAll();
        }
        catch (Exception second)
        {
            Say("ERROR", $"the page watches could not all be taken back: {second.Message}");
        }

        _events?.Dispose();
        Reset();
        // Only the files this recorder made: the folder is the caller's.
        foreach (var name in new[] { FrameRecordingFiles.Pages, FrameRecordingFiles.Events, FrameRecordingFiles.State })
        {
            File.Delete(Path.Combine(_folder, name));
        }

        // The folder goes with them unless somebody put something into it.
        if (Directory.Exists(_folder) && !Directory.EnumerateFileSystemEntries(_folder).Any())
        {
            Directory.Delete(_folder);
        }

        var why = exception is IOException or TimeoutException or InvalidDataException or InvalidOperationException ? exception.Message : exception.ToString();
        if (!_refusals.Contains(why))
        {
            _refusals.Add(why);
            if (exception is InvalidOperationException)
            {
                Say("INFO", $"where: {exception}");
            }
        }

        // The disk will not get larger; anything else may be over at the next frame.
        var again = !final && !_stopped && exception is not IOException && (started ? _restarts++ < MostRestarts : Stopwatch.GetElapsedTime(_searchStart) < MostSearch);
        if (!again)
        {
            Fail(_refusals.Count == 1 ? why : $"{_refusals.Count} reasons: {string.Join(" | ", _refusals)}");
            return;
        }

        if (started)
        {
            _searchStart = Stopwatch.GetTimestamp();
            _attempts = 0;
            Volatile.Write(ref _since, _searchStart);
        }

        if (started || _attempts < 4 || _attempts % 20 == 0)
        {
            Say("WARN", $"{(started ? "the recording broke off" : $"no start at frame boundary {_attempts} after the request")}: {why}; trying again at the next one");
        }

        Volatile.Write(ref _requested, _frames);
    }

    private void Fail(string why)
    {
        LastError = why;
        Interlocked.Exchange(ref _guard, null)?.Dispose();
        Say("ERROR", $"no recording: {why}");
        _attempts = _restarts = 0;
        Volatile.Write(ref _requested, 0);
        LiveSwitches.FrameRecord.SetNow(0);
    }

    private void Reset()
    {
        _events = null;
        _state = null;
        _hashes = [];
        _dirty.Clear();
        _early.Clear();
        _guestBytes.Clear();
        _explained.Clear();
        _unwatched = [];
        _stacks = [];
        _unwatchedHashes.Clear();
        _unwatchedBytes = 0;
        _boundaries = _eventCount = _submissions = _labelsSeen = _faults = _looks = 0;
        _hostStores = 0;
        _views = [];
        _viewSnapshot = null;
        _lookTicks = 0;
        _writeBytes = _ambiguousBytes = 0;
        Array.Clear(_progress);
        lock (_notes)
        {
            _gpuWords.Clear();
            _awaited.Clear();
            _awaitedPages.Clear();
            _gpuRanges.Clear();
            _unboundedWrites = 0;
        }
    }

    // ---- watches (caller holds the gate) ----

    private void Watch(ulong address, ulong size)
    {
        var end = address + size;
        for (var block = address & ~(BlockBytes - 1); block < end; block += BlockBytes)
        {
            var had = _watched.GetValueOrDefault(block);
            var add = new PageMask();
            for (var page = Math.Max(address, block) & ~(Page - 1); page < Math.Min(end, block + BlockBytes);)
            {
                var access = _memory.Pages.Permissions.Lookup(page, out var valid);
                valid = Math.Min(valid <= page ? page + Page : valid, Math.Min(end, block + BlockBytes));
                for (; page < valid; page += Page)
                {
                    var index = (int)((page - block) / Page);
                    if ((access & GuestPageProtection.Write) != 0 && !had.Get(index) && !_dirty.ContainsKey(page) &&
                        !Touches(_stacks, page, page + Page))
                    {
                        add.Set(index);
                    }
                }
            }

            if (add.Any)
            {
                _memory.Pages.AddWatchMask(block, in add, blockReads: false);
                _watched[block] = had | add;
            }
        }
    }

    private static (ulong Start, ulong End) WholeFaultPages(ulong start, ulong end) =>
        (start & ~(FaultBytes - 1), (end + FaultBytes - 1) & ~(FaultBytes - 1));

    // Watched until now, a stack from now on: what changed in it shows against the saved copy.
    private void LeaveStack(ulong start, ulong end)
    {
        (start, end) = WholeFaultPages(start, end);
        // One used again and again is there already.
        if (_stacks.Any(stack => stack.Start <= start && end <= stack.End))
        {
            return;
        }

        _stacks = Merge(_stacks.Append((start, end)));
        Unwatch(start, end - start);
        // Until the memory is saved the list is still to be made.
        if (_phase == Phase.Recording)
        {
            _unwatched.Add((start, end - start));
            _unwatchedBytes += end - start;
        }
    }

    private void Unwatch(ulong address, ulong size)
    {
        var end = address + size;
        foreach (var block in _watched.Keys.Where(block => block < end && address < block + BlockBytes).ToArray())
        {
            var keep = _watched[block];
            var drop = new PageMask();
            for (var index = 0; index < PagesPerBlock; index++)
            {
                var page = block + ((ulong)index * Page);
                if (keep.Get(index) && page >= address && page < end)
                {
                    drop.Set(index);
                    keep.Unset(index);
                }
            }

            if (drop.Any)
            {
                _memory.Pages.RemoveWatchMask(block, in drop, blockReads: false);
                _watched[block] = keep;
            }
        }

        foreach (var page in _dirty.Keys.Where(page => page >= address && page < end).ToArray())
        {
            _dirty.Remove(page);
        }
    }

    private void UnwatchAll()
    {
        foreach (var (block, mask) in _watched)
        {
            if (mask.Any)
            {
                _memory.Pages.RemoveWatchMask(block, in mask, blockReads: false);
            }
        }
        _watched.Clear();
    }

    private bool KeepAndRelease(ulong start)
    {
        var block = start & ~(BlockBytes - 1);
        if (!_watched.TryGetValue(block, out var mask))
        {
            return false;
        }

        // The store may take back a label the guest has just seen: said now, while it is there.
        if (_phase == Phase.Recording && HoldsAwaitedLabel(start))
        {
            LookAtLabels();
        }

        var release = new PageMask();
        for (var page = start; page < start + FaultBytes; page += Page)
        {
            var index = (int)((page - block) / Page);
            if (mask.Get(index) && Bytes(page, Page) is { IsEmpty: false } bytes)
            {
                _dirty[page] = new OpenPage(bytes.ToArray(), _phase == Phase.Saving);
                release.Set(index);
                mask.Unset(index);
            }
        }

        if (!release.Any)
        {
            return false;
        }

        _watched[block] = mask;
        _memory.Pages.RemoveWatchMask(block, in release, blockReads: false);
        return true;
    }

    private bool HoldsAwaitedLabel(ulong start)
    {
        lock (_notes)
        {
            return _awaitedPages.Contains(start);
        }
    }

    // ---- looks (caller holds the gate) ----

    // One moment of the guest's memory: when a store is recorded, so is what it followed from - a label the guest had seen, a store
    // before it in another page. Labels and pages are read one after the other while the guest goes on, so a look in which a page had
    // changed reads all of them again, until nothing changed between two passes; the last pass protects the pages first. Labels go
    // before the stores: a store the GPU waited for is found behind its label by the replay (FrameReplayer.TryStoreAhead), but
    // nothing tells it that a store came too early.
    private void Look()
    {
        var start = Stopwatch.GetTimestamp();
        LookAtLabels();
        if (_dirty.Count != 0)
        {
            LookAtOpenPages();
        }

        _looks++;
        _lookTicks += Stopwatch.GetTimestamp() - start;
    }

    private void LookAtOpenPages()
    {
        // Watched before it is read once more: a store after that is a fault.
        var closing = WatchAgain(static open => open.Quiet >= QuietLooks && Stopwatch.GetElapsedTime(open.Changed) >= QuietTime);
        for (var pass = 1; ; pass++)
        {
            BetweenReads?.Invoke(0);
            if (pass > 1)
            {
                if (pass == MostPasses)
                {
                    closing.AddRange(WatchAgain(static _ => true));
                }

                LookAtLabels(followViews: false);
            }

            var changed = false;
            foreach (var (page, open) in closing.Concat(_dirty))
            {
                var bytes = Bytes(page, Page);
                if (!bytes.IsEmpty && (open.Read ? !bytes.SequenceEqual(open.Now) : open.Whole || !bytes.SequenceEqual(open.Known)))
                {
                    // Compared and kept from one copy: the guest goes on storing.
                    bytes.CopyTo(open.Now ??= new byte[Page]);
                    open.Read = changed = true;
                }

                BetweenReads?.Invoke(page);
            }

            if (!changed || pass == MostPasses)
            {
                break;
            }
        }

        using var batch = new MemoryStream();
        foreach (var (page, open) in closing.Concat(_dirty))
        {
            if (!open.Read)
            {
                open.Quiet++;
                continue;
            }

            var now = open.Now!;
            open.Read = false;
            open.Quiet = 0;
            open.Changed = Stopwatch.GetTimestamp();
            NoteExplained(page, Page);
            if (open.Whole)
            {
                open.Whole = false;
                AddWrite(batch, page, now);
            }
            else
            {
                AddChangedWords(batch, page, MemoryMarshal.Cast<byte, uint>(open.Known), MemoryMarshal.Cast<byte, uint>(now));
            }

            now.CopyTo(open.Known, 0);
            FlushLargeBatch(batch);
        }

        AppendWrites(batch);
    }

    // Open pages that are watched from now on; the caller still has to look at them once.
    private List<KeyValuePair<ulong, OpenPage>> WatchAgain(Func<OpenPage, bool> which)
    {
        var closing = _dirty.Where(entry => which(entry.Value)).ToList();
        if (closing.Count == 0)
        {
            return closing;
        }

        foreach (var (page, _) in closing)
        {
            _dirty.Remove(page);
        }

        foreach (var (page, _) in closing)
        {
            Watch(page, Page);
        }

        return closing;
    }

    private void AddChangedWords(MemoryStream batch, ulong page, ReadOnlySpan<uint> before, ReadOnlySpan<uint> now)
    {
        lock (_notes)
        {
            for (var word = 0; word < now.Length; word++)
            {
                var first = word;
                while (word < now.Length && now[word] != before[word] &&
                       !(_gpuWords.TryGetValue(page + ((ulong)word * sizeof(uint)), out var values) && values.Contains(now[word])))
                {
                    word++;
                }

                if (word == first)
                {
                    continue;
                }

                AddWrite(batch, page + ((ulong)first * sizeof(uint)), MemoryMarshal.AsBytes(now[first..word]));
                _guestBytes[page] = _guestBytes.GetValueOrDefault(page) + ((word - first) * sizeof(uint));
            }
        }
    }

    // Guest stores into pages that a write of the GPU covers as well.
    private void CountAmbiguousBytes()
    {
        (ulong Start, ulong End)[] ranges;
        lock (_notes)
        {
            ranges = Merge(_gpuRanges.Select(static range => (range.Key, range.Key + range.Value)));
        }

        foreach (var (page, bytes) in _guestBytes)
        {
            if (Touches(ranges, page, page + Page))
            {
                _ambiguousBytes += bytes;
            }
        }
    }

    /// <summary>The ranges in order, those that touch made one.</summary>
    internal static (ulong Start, ulong End)[] Merge(IEnumerable<(ulong Start, ulong End)> ranges)
    {
        var merged = new List<(ulong Start, ulong End)>();
        foreach (var (start, end) in ranges.OrderBy(static range => range.Start))
        {
            if (merged.Count != 0 && start <= merged[^1].End)
            {
                merged[^1] = (merged[^1].Start, Math.Max(end, merged[^1].End));
            }
            else
            {
                merged.Add((start, end));
            }
        }

        return [.. merged];
    }

    /// <summary>Whether any of the merged ranges has a byte of [start, end).</summary>
    internal static bool Touches((ulong Start, ulong End)[] merged, ulong start, ulong end)
    {
        var (low, high) = (0, merged.Length);
        while (low < high)
        {
            var middle = (low + high) / 2;
            if (merged[middle].End > start)
            {
                high = middle;
            }
            else
            {
                low = middle + 1;
            }
        }

        return low < merged.Length && merged[low].Start < end;
    }

    // The range as it is now, as stores. A range that was never seen before says nothing about zeros: they are there already.
    private void RecordContent(ulong address, ulong size, bool zeros)
    {
        using var batch = new MemoryStream();
        for (var end = address + size; address < end;)
        {
            var length = Math.Min(end - address, Page - (address & (Page - 1)));
            var bytes = Bytes(address, length);
            if (!bytes.IsEmpty)
            {
                NoteExplained(address, length);
                // Zeros are news only where the saved memory has something else.
                if (zeros || bytes.ContainsAnyExcept((byte)0) || !SavedAsZero(address))
                {
                    AddWrite(batch, address, bytes);
                    FlushLargeBatch(batch);
                }
            }

            address += length;
        }

        AppendWrites(batch);
    }

    private bool SavedAsZero(ulong address) =>
        !TryGetOffset(address, out var offset, out _) ||
        !_hashes.TryGetValue(offset / FramePages.BlockBytes * FramePages.BlockBytes, out var saved) ||
        saved[offset % FramePages.BlockBytes / FramePages.PageBytes] == 0;

    // Labels first, then what may have let the GPU write them: a mapping or the display's table that changed before the look is in the
    // recording ahead of the label.
    // Without the views where bytes read before are still to be recorded: they belong to the memory mapped until now.
    private void LookAtLabels(bool followViews = true)
    {
        List<(ulong Address, byte[] Value)>? seen = null;
        lock (_notes)
        {
            foreach (var (address, awaited) in _awaited)
            {
                var now = Bytes(address, (ulong)awaited[0].Length);
                // The newest that landed: the ones before it were overwritten unseen.
                for (var landed = awaited.Count - 1; landed >= 0; landed--)
                {
                    var value = awaited[landed];
                    if ((value.Length == now.Length ? now : Bytes(address, (ulong)value.Length)).SequenceEqual(value))
                    {
                        (seen ??= []).Add((address, value));
                        awaited.RemoveRange(0, landed + 1);
                        break;
                    }
                }
            }

            foreach (var (address, _) in seen ?? [])
            {
                if (_awaited[address].Count == 0)
                {
                    _awaited.Remove(address);
                }
            }
        }

        if (followViews)
        {
            FollowViews();
        }

        var table = DisplayTable();
        if (!table.AsSpan().SequenceEqual(_displayBytes))
        {
            _displayBytes = table;
            Append(FrameEventKind.DisplayTable, _displayBytes, default);
        }

        foreach (var (address, value) in seen ?? [])
        {
            _labelsSeen++;
            Append(FrameEventKind.LabelSeen, MemoryMarshal.AsBytes(new ReadOnlySpan<ulong>(in address)), value);
        }
    }

    // Views outside the spans the GPU's manager knows of: the guest allocator's arena, module data.
    private void FindUnwatched(FrameState state)
    {
        var spans = Merge(state.Spans.Select(static span => (span.Address, span.Address + span.Size)));
        var next = 0;
        // Both in order: one walk over tens of thousands of each.
        foreach (var view in state.Views.OrderBy(static view => view.Address))
        {
            while (next < spans.Length && spans[next].End <= view.Address)
            {
                next++;
            }

            var at = view.Address;
            for (var span = next; span < spans.Length && spans[span].Start < view.End; span++)
            {
                if (spans[span].Start > at)
                {
                    _unwatched.Add((at, spans[span].Start - at));
                }

                at = spans[span].End;
            }

            if (at < view.End)
            {
                _unwatched.Add((at, view.End - at));
            }
        }

        foreach (var (start, end) in _stacks)
        {
            foreach (var span in spans)
            {
                var (from, to) = (Math.Max(start, span.Start), Math.Min(end, span.End));
                if (from < to)
                {
                    _unwatched.Add((from, to - from));
                }
            }
        }

        // The hashes are the saved copy's, so a store since then shows at the first look.
        foreach (var (_, size) in _unwatched)
        {
            _unwatchedBytes += size;
        }

        Say("INFO", $"{_unwatchedBytes >> 10} KiB of guest memory lie outside the GPU's spans or are stacks ({_stacks.Length} ranges), and are compared " +
            (_unwatchedBytes <= SmallUnwatchedBytes ? "before each submission" : "at each frame"));
    }

    private void LookAtUnwatched()
    {
        if (_unwatched.Count == 0)
        {
            return;
        }

        // Pieces of whole pages are hashed side by side, up to a block each; what is smaller than a page is compared by content.
        var pieces = new List<(ulong Address, ulong Offset, int Pages)>();
        using var batch = new MemoryStream();
        foreach (var (address, size) in _unwatched)
        {
            for (var at = address; at < address + size;)
            {
                var left = address + size - at;
                if (!TryGetOffset(at, out var offset, out var contiguous) || contiguous == 0)
                {
                    // Unmapped since.
                    at += Math.Min(left, FramePages.PageBytes - (at % FramePages.PageBytes));
                    continue;
                }

                left = Math.Min(left, contiguous);
                if (at % FramePages.PageBytes != 0 || offset % FramePages.PageBytes != 0 || left < FramePages.PageBytes)
                {
                    left = Math.Min(left, FramePages.PageBytes - (at % FramePages.PageBytes));
                    RecordContentIfChanged(batch, at, left);
                }
                else
                {
                    left = Math.Min(left, FramePages.BlockBytes) / FramePages.PageBytes * FramePages.PageBytes;
                    pieces.Add((at, offset, (int)(left / FramePages.PageBytes)));
                }

                at += left;
            }
        }

        var found = new (ulong Page, ulong Hash)[pieces.Count][];
        Parallel.For(0, pieces.Count, new ParallelOptions { MaxDegreeOfParallelism = pieces.Count < 4 ? 1 : Math.Clamp(Environment.ProcessorCount - 2, 1, 8) }, index =>
        {
            var (address, offset, pages) = pieces[index];
            var host = _backing + offset;
            var present = HostPages.Present(host, pages * FramePages.PageBytes);
            var changed = new List<(ulong, ulong)>();
            for (var page = 0; page < pages; page++)
            {
                var at = (ulong)(page * FramePages.PageBytes);
                var known = _unwatchedHashes.TryGetValue(address + at, out var hash)
                    ? hash
                    : _hashes.TryGetValue((offset + at) / FramePages.BlockBytes * FramePages.BlockBytes, out var saved)
                        ? saved[(offset + at) % FramePages.BlockBytes / FramePages.PageBytes]
                        : 0;
                var now = present[page] ? FramePages.Hash(new ReadOnlySpan<byte>(host + at, FramePages.PageBytes)) : 0;
                if (now != known)
                {
                    changed.Add((address + at, now));
                }
            }

            found[index] = [.. changed];
        });
        for (var index = 0; index < pieces.Count; index++)
        {
            foreach (var (page, _) in found[index])
            {
                // Hashed again from the copy that is recorded: the guest goes on storing.
                var bytes = new ReadOnlySpan<byte>(_backing + pieces[index].Offset + (page - pieces[index].Address), FramePages.PageBytes).ToArray();
                _unwatchedHashes[page] = FramePages.Hash(bytes);
                AddWrite(batch, page, bytes);
                NoteExplained(page, FramePages.PageBytes);
                FlushLargeBatch(batch);
            }
        }

        AppendWrites(batch);
    }

    private void RecordContentIfChanged(MemoryStream batch, ulong address, ulong length)
    {
        var bytes = Bytes(address, length);
        if (bytes.IsEmpty)
        {
            return;
        }

        var hash = FramePages.Hash(bytes);
        if (!_unwatchedHashes.TryGetValue(address, out var known) || known != hash)
        {
            _unwatchedHashes[address] = hash;
            AddWrite(batch, address, bytes);
            NoteExplained(address, length);
        }
    }

    // Pages that differ from the saved ones, and that neither the guest nor the GPU is known to have written.
    private int CountUnexplainedPages(out ulong example)
    {
        lock (_notes)
        {
            foreach (var (address, size) in _gpuRanges)
            {
                NoteExplained(address, size);
            }

            foreach (var address in _gpuWords.Keys)
            {
                NoteExplained(address, sizeof(uint));
            }
        }

        var count = 0;
        var first = ulong.MaxValue;
        var views = Merge(_state!.Views.Select(static view => (view.Offset, view.Offset + view.Size)));
        var gate = new object();
        Parallel.ForEach(_hashes, new ParallelOptions { MaxDegreeOfParallelism = Math.Clamp(Environment.ProcessorCount - 2, 1, 8) }, entry =>
        {
            var host = _backing + entry.Key;
            for (var page = 0; page < FramePages.BlockPages; page++)
            {
                var offset = entry.Key + (ulong)(page * FramePages.PageBytes);
                // A page that was zero is looked at only where it exists: a look must not create it.
                if (_explained.Contains(offset) || (entry.Value[page] == 0 && !HostPages.IsPresent(host + (page * FramePages.PageBytes))) ||
                    FramePages.Hash(new ReadOnlySpan<byte>(host + (page * FramePages.PageBytes), FramePages.PageBytes)) == entry.Value[page])
                {
                    continue;
                }

                // Not one of the saved ones when no view showed it.
                if (entry.Value[page] != 0 || Touches(views, offset, offset + 1))
                {
                    lock (gate)
                    {
                        count++;
                        first = Math.Min(first, offset);
                    }
                }
            }
        });
        example = first;
        return count;
    }

    private void NoteExplained(ulong address, ulong size)
    {
        for (var at = address; at < address + size;)
        {
            if (!TryGetOffset(at, out var offset, out var contiguous) || contiguous == 0)
            {
                at = (at & ~(Page - 1)) + Page;
                continue;
            }

            var length = Math.Min(contiguous, address + size - at);
            for (var page = offset / FramePages.PageBytes; page <= (offset + length - 1) / FramePages.PageBytes; page++)
            {
                _explained.Add(page * FramePages.PageBytes);
            }

            at += length;
        }
    }

    // ---- bytes and events ----

    private ReadOnlySpan<byte> Bytes(ulong address, ulong size) =>
        _guest.TryResolveBackingAlias(address, size, out var host) ? new ReadOnlySpan<byte>((void*)host, (int)size) : default;

    private byte[] DisplayTable() => FrameRecordingMessages.DisplayTableOf(Volatile.Read(ref _eopOrder));

    private static void AddWrite(MemoryStream batch, ulong address, ReadOnlySpan<byte> bytes)
    {
        Span<byte> head = stackalloc byte[12];
        MemoryMarshal.Write(head, address);
        MemoryMarshal.Write(head[8..], bytes.Length);
        batch.Write(head);
        batch.Write(bytes);
    }

    private void FlushLargeBatch(MemoryStream batch)
    {
        if (batch.Length > 64 << 20)
        {
            AppendWrites(batch);
            batch.SetLength(0);
        }
    }

    private void AppendWrites(MemoryStream batch)
    {
        if (batch.Length != 0)
        {
            // The bytes may be the guest's answer to a label that landed after the look before them.
            if (_phase == Phase.Recording)
            {
                LookAtLabels(followViews: false);
            }

            _writeBytes += batch.Length;
            Append(FrameEventKind.Write, batch.GetBuffer().AsSpan(0, (int)batch.Length), default);
        }
    }

    private void AppendCall(uint opcode, ReadOnlySpan<byte> request, ReadOnlySpan<byte> response)
    {
        ReadOnlySpan<uint> head = [opcode, (uint)request.Length];
        Append(FrameEventKind.Call, MemoryMarshal.AsBytes(head), [.. request, .. response]);
    }

    private void Append(FrameEventKind kind, ReadOnlySpan<byte> head, ReadOnlySpan<byte> body)
    {
        if (_phase == Phase.Saving && _events is null)
        {
            _early.Add((kind, [.. head, .. body]));
            return;
        }

        var file = _events!;
        if (file.Position + head.Length + body.Length > MostEventBytes)
        {
            throw new IOException($"the events of the recording take more than {MostEventBytes >> 20} MiB");
        }

        if (_storedBytes + file.Position + head.Length + body.Length > _mostBytes)
        {
            throw new IOException($"the recording takes more than {_mostBytes >> 30} GiB");
        }

        Span<byte> mark = stackalloc byte[5];
        mark[0] = (byte)kind;
        MemoryMarshal.Write(mark[1..], head.Length + body.Length);
        file.Write(mark);
        file.Write(head);
        file.Write(body);
        _eventCount++;
    }

    private static void Say(string level, string text) => Console.Error.WriteLine($"[FRAME-RECORD][{level}] {text}");
}
