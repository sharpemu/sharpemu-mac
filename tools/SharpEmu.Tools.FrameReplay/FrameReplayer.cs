// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.FrameReplay;

internal sealed record FrameReplayOptions
{
    public int Loops { get; init; } = 30;

    /// <summary>The first passes do not count: the runtime still compiles, and the caches fill.</summary>
    public int WarmUp { get; init; } = 14;

    /// <summary>Where the pictures and dumps go; null: none are made.</summary>
    public string? Pictures { get; init; }

    public bool HashMemory { get; init; }

    public FrameReplaySwitch? Switch { get; init; }

    /// <summary>With <see cref="HashMemory"/>: where every page's own hash goes.</summary>
    public string? PageHashes { get; init; }

    public bool KeepsGpuBusy { get; init; }

    public IReadOnlyList<(ulong Address, ulong Bytes)> Dumps { get; init; } = [];

    /// <summary>Without any finished GPU work or a program being compiled for this long, a wait of the guest has failed.</summary>
    public TimeSpan Patience { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>The same once the GPU side stands still.</summary>
    public TimeSpan StillPatience { get; init; } = TimeSpan.FromSeconds(5);
}

/// <summary>
/// Plays a recording: this process holds the recorded guest's memory, gives the GPU side the recorded state, and then the recorded
/// submissions, stores and waits in their order, as fast as the GPU side allows (docs/macos/frame-replay.md).
/// </summary>
internal sealed unsafe partial class FrameReplayer
{
    private readonly string _folder;
    private readonly FrameReplayOptions _options;
    private readonly FrameRecordingHeader _header;
    private readonly FrameState _state;
    private readonly byte[] _events;
    private readonly ReplayGuest _guest;
    private readonly ReplayVideoOut _videoOut;
    private readonly CpuContext _context;
    private readonly IGuestGpuBackend _gpu;
    private readonly IFrameStateBackend _backend;
    private volatile bool _stopping;
    private volatile string? _failure;

    // Every value a label is seen with, in order, by address and length.
    private readonly Dictionary<(ulong Address, int Length), List<int>> _labelEvents = [];
    // What the GPU was told to write to each label since the guest last stored there, and with which work.
    private readonly Dictionary<ulong, List<(byte[] Value, ulong Work)>> _told = [];
    // By event: the labels its stores touch.
    private readonly Dictionary<int, List<ulong>> _labelStores = [];
    // Frame boundaries whose wait has not come.
    private readonly Dictionary<ulong, (IdleOutcome Outcome, Func<IdleOutcome>? Wait)> _boundaries = [];
    // The buffer of the submission that comes next.
    private byte[]? _commands;
    private int _commandBytes;
    private int _createdShaders;

    private readonly uint[] _progress = new uint[8];
    // When the GPU had finished each frame, and with which work.
    private readonly ConcurrentQueue<(long At, ulong Work)> _flips = new();
    private readonly ConcurrentQueue<(ulong Work, double Start, double End)> _gpuTimes = new();
    private readonly ConcurrentQueue<(ulong Work, double Start, double End)> _fillTimes = new();
    private string _doing = "the start";

    private readonly record struct Event(FrameEventKind Kind, int At, int Length);

    private readonly List<Event> _index = [];
    // Stores that release the GPU for a label recorded before them (TryStoreAhead), and before which label they go.
    private readonly HashSet<int> _storedEarly = [];
    private readonly Dictionary<int, List<int>> _storesBefore = [];

    private const string ShaderProfileVariable = "SHARPEMU_METAL_V2_PROFILE_SHADERS";

    public FrameReplayer(string folder, FrameReplayOptions options)
    {
        // A command buffer per dispatch, committed inside what the recorded commands make in one go: labels then never come.
        if (Environment.GetEnvironmentVariable(ShaderProfileVariable) == "1")
        {
            throw new InvalidOperationException($"{ShaderProfileVariable}=1 does not work with a replay. SHARPEMU_METAL_V2_PROFILE_PASSES=1 times every encoder, with its programs");
        }

        _folder = folder;
        _options = options;
        _header = FrameRecordingFiles.ReadHeader(folder);
        _state = FrameState.Load(Path.Combine(folder, FrameRecordingFiles.State));
        _events = File.ReadAllBytes(Path.Combine(folder, FrameRecordingFiles.Events));
        ReadEvents();
        var start = MemoryMarshal.Read<FrameStart>(_state.Start);
        ConfigureHost(start);
        var clock = Stopwatch.StartNew();
        _guest = new ReplayGuest(folder, _header, _state);
        _context = new CpuContext(_guest.Memory, Generation.Gen5);
        _videoOut = new ReplayVideoOut(_state, _header.TitleId, start.HdrRequested != 0, Say, Fail) { FlipFinished = NoteFlip };
        VideoOutBackendServices.Bridge = _videoOut;
        FrameRecordHooks.Interrupt = () => Interlocked.Increment(ref _progress[(int)FrameProgress.Interrupt]);
        _gpu = GuestGpu.Current;
        _backend = _gpu as IFrameStateBackend ?? throw new InvalidOperationException("This GPU backend cannot take a saved state.");
        Say($"{folder}: {_header.Frames} frames, {_header.Submissions} submissions, {_header.PageBytes >> 20} MiB of memory in {_guest.Views.Count} views loaded in {clock.Elapsed.TotalSeconds:F1} s");
        foreach (var lost in _header.Lost)
        {
            Say($"WARNING, not in the recording: {lost}");
        }

        if (_header.UnexplainedPages != 0)
        {
            Say($"WARNING, {_header.UnexplainedPages} pages changed while recording with no store recorded for them");
        }

        if (_guest.OutOfReach.Count != 0)
        {
            Say($"{_guest.OutOfReach.Count} ranges no shader store can reach, as the recording's kernel said");
        }
    }

    /// <summary>
    /// Gives this process the settings the recording was made with, but for those it was started with itself. Before anything reads
    /// a setting.
    /// </summary>
    public static void AdoptSettings(string folder)
    {
        var header = FrameRecordingFiles.ReadHeader(folder);
        var own = FrameRecordingFiles.ReadSettings();
        foreach (var (name, value) in header.Settings.Where(static entry => FrameRecordingFiles.IsOfTheFrames(entry.Key)))
        {
            if (!own.TryGetValue(name, out var now))
            {
                Environment.SetEnvironmentVariable(name, value);
                Say($"{name}={value}, as recorded");
            }
            else if (now != value)
            {
                Say($"{name}={now}; recorded with {value}");
            }
        }

        foreach (var (name, value) in own)
        {
            if (!header.Settings.ContainsKey(name))
            {
                Say($"{name}={value}; recorded without it");
            }
        }
    }

    private static void ConfigureHost(in FrameStart start)
    {
        SharpEmu.Libs.Kernel.ConsoleHardware.Configure((start.ConsoleFlags & 1) != 0);
        if (start.UpscalingQuality != 0)
        {
            Say("WARNING, recorded with PS5-mode upscaling: this replay runs without");
        }

        if (start.HasVideoOptions == 0)
        {
            return;
        }

        var options = HostVideoOptions.Default with
        {
            Width = start.Width, Height = start.Height, VSync = start.VSync != 0, HdrMode = (HostHdrMode)start.HdrMode,
            DisplayResolution = (GuestDisplayResolution)start.DisplayResolution, OverlayEnabled = false,
        };
        if (!HostVideoHost.TryConfigureVideo(options))
        {
            throw new InvalidOperationException("The recorded video options could not be set.");
        }
    }

    /// <summary>Plays the recording.</summary>
    public FrameReplayResult Run()
    {
        StartThread("SharpEmu replay watchdog", Watch);
        StartThread("SharpEmu replay gates", StepInCalls);
        _videoOut.TakeDisplayTable(_state.DisplayTable);
        foreach (var (kind, payload) in _state.Records)
        {
            GiveRecord((FrameRecordKind)kind, payload, 0);
        }

        if (_createdShaders != 0)
        {
            Say($"{_createdShaders} programs of the recording only say what could be compiled ahead: not used");
        }

        LoadState();
        WriteDumps("start");
        WaitUntilPrepared();
        FindLabelStores();
        FrameRecordHooks.Attach(null, NoteLabel);
        FrameRecordHooks.AttachReplay(MayGoOn, (work, start, end) => _gpuTimes.Enqueue((work, start, end)));
        var passes = new List<Pass>();
        var turns = new List<(int Loop, Pass Pass)>();
        ulong hash = 0;
        var loops = Math.Max(1, _options.Loops);
        // Of a few passes the first half: the first one of all is slow, it finds the order.
        var warmUp = loops > _options.WarmUp ? _options.WarmUp : loops / 2;
        if (_options.Switch is not null)
        {
            // Whole groups A B B A, behind a warm-up that has met both values.
            warmUp = Math.Max(4, (warmUp + 3) / 4 * 4);
            loops = warmUp + Math.Max(4, (loops - warmUp + 3) / 4 * 4);
        }

        for (var loop = 0; loop < loops; loop++)
        {
            if (loop != 0)
            {
                _doing = "going back to the first frame";
                _guest.Rewind();
                _videoOut.TakeDisplayTable(_state.DisplayTable);
                _videoOut.Rewind();
                _boundaries.Clear();
                LoadState();
                ForgetLabels();
            }

            // The first pass finds the order, thousands of waits one behind the other, and work of no use stood before each of them.
            if (_options.KeepsGpuBusy && loop == Math.Min(1, loops - 1))
            {
                _backend.KeepGpuBusy((start, end) => _fillTimes.Enqueue((0, start, end)));
            }

            TakeSwitch(loop);
            _flips.Clear();
            _gpuTimes.Clear();
            _fillTimes.Clear();
            var before = ThreadTimes.Read();
            var clock = Stopwatch.StartNew();
            Play(loop);
            _doing = "the end of a pass";
            GuestWaitsAt(BehindPass);
            _ = _gpu.SubmitDone(_guest.Memory);
            ThrowIfFailed();
            var wall = clock.Elapsed.TotalMilliseconds;
            // Writing the images back is not part of the frames.
            var threads = ThreadTimes.Read().Since(before);
            _backend.Settle();
            var pass = Measure(wall, threads);
            Report(loop, loop < warmUp, pass);
            if (loop >= warmUp)
            {
                passes.Add(pass);
                turns.Add((loop, pass));
            }

            if (loop == 0 || loop == loops - 1)
            {
                WriteDumps(loop == 0 ? "first" : "last");
            }

            if (loop == 0 && _options.HashMemory)
            {
                using var pages = _options.PageHashes is { } path ? new BinaryWriter(new BufferedStream(File.Create(path), 1 << 20)) : null;
                hash = _guest.Hash(pages);
                Say($"guest memory after the first pass: {hash:X16}");
            }

            if (_options.Pictures is not null && (loop == 0 || loop == loops - 1))
            {
                TakePicture(loop == 0 ? "first" : "last");
            }
        }

        ReportOrder();
        ReportSwitch(turns);
        return Sum(passes, hash);
    }

    private sealed record Pass(double Wall, double Frame, double[] Gpu, double GpuWhole, int CommandBuffers,
        IReadOnlyList<(string Name, double Milliseconds, double Instructions)> Threads);

    private Pass Measure(double wall, IReadOnlyList<(string Name, double Milliseconds, double Instructions)> threads)
    {
        // What comes before the first flip also uploads the images again that guest memory was put back for, and what comes behind
        // the last is the begin of a frame: the frames between the flips are the measure.
        var flips = _flips.ToArray();
        var times = _gpuTimes.ToArray();
        var gpu = flips.Length > 1
            ? flips.Skip(1).Select((flip, index) => BusyMilliseconds(times.Where(time => time.Work > flips[index].Work && time.Work <= flip.Work))).ToArray()
            : [BusyMilliseconds(times) / _header.Frames];
        var frame = flips.Length > 1 ? Stopwatch.GetElapsedTime(flips[0].At, flips[^1].At).TotalMilliseconds / (flips.Length - 1) : wall / _header.Frames;
        return new Pass(wall, frame, gpu, BusyMilliseconds(times), times.Length,
            [.. threads.Select(thread => (thread.Name, thread.Milliseconds / _header.Frames, thread.Instructions / _header.Frames))]);
    }

    private void Report(int loop, bool warmUp, Pass pass)
    {
        var flips = _flips.ToArray();
        Say(string.Create(CultureInfo.InvariantCulture,
            $"pass {loop + 1}{(warmUp ? " (warm-up)" : "")}: {pass.Wall:F1} ms, per frame: {pass.Frame:F1} ms flip to flip, GPU {pass.Gpu.Average():F1} [{string.Join(' ', pass.Gpu.Select(static ms => ms.ToString("F1", CultureInfo.InvariantCulture)))}] (whole pass {pass.GpuWhole:F0} in {pass.CommandBuffers} command buffers), worker CPU {Of(pass, ThreadTimes.Worker).Milliseconds:F1}, resolvers CPU {Of(pass, ThreadTimes.Resolver).Milliseconds:F1}, command stream CPU {Of(pass, ThreadTimes.CommandStream).Milliseconds:F1}; flips at [{string.Join(' ', flips.Select(flip => Stopwatch.GetElapsedTime(flips[0].At, flip.At).TotalMilliseconds.ToString("F1", CultureInfo.InvariantCulture)))}]; {_changedGates} of {_gates.Count} gates {(loop == 0 ? "found" : "found anew")}"));
        if (_options.KeepsGpuBusy)
        {
            var fill = _fillTimes.ToArray();
            Say(string.Create(CultureInfo.InvariantCulture,
                $"kept busy: {BusyMilliseconds(fill):F0} ms in {fill.Length} pieces, {SharedMilliseconds(_gpuTimes.ToArray(), fill):F2} ms of them beside the recording's own work"));
        }
    }

    private static (double Milliseconds, double Instructions) Of(Pass pass, string part) => ThreadTimes.Sum(pass.Threads, part);

    private void ReportOrder()
    {
        if (_storedEarly.Count != 0)
        {
            Say($"{_storedEarly.Count} guest stores went ahead of the label they were recorded behind: the GPU waited for them");
        }

        if (_passed.Count != 0)
        {
            Say($"WARNING, {_passed.Count} labels never got the value the recording saw, only a later one: the first is {_passed.First()}");
        }

        if (_passedUntold.Count != 0)
        {
            Say($"{_passedUntold.Count} labels that no packet writes held a later value already: whether they had the recorded one cannot be told; the first is {_passedUntold.First()}");
        }

        Say($"guest stores that found their page watched: {_guest.Faults}; made by the system for the guest: {_guest.SystemStores}");
    }

    private FrameReplayResult Sum(List<Pass> passes, ulong hash)
    {
        foreach (var name in passes.SelectMany(static pass => pass.Threads).Select(static thread => thread.Name).Distinct()
            .Select(name => (Name: name, Milliseconds: MedianOf(name, static thread => thread.Milliseconds), Instructions: MedianOf(name, static thread => thread.Instructions)))
            .Where(static thread => thread.Milliseconds >= 0.05).OrderByDescending(static thread => thread.Milliseconds).Take(20))
        {
            Say(string.Create(CultureInfo.InvariantCulture,
                $"THREAD ms={name.Milliseconds:F2} minstr={name.Instructions / 1e6:F1} name={(name.Name.Length == 0 ? "(none)" : name.Name)}"));
        }

        var result = new FrameReplayResult(_header.Frames, passes.Count, Median(passes.Select(static pass => pass.Wall)),
            Median(passes.Select(static pass => pass.Frame)), ByFrame(Median), ByFrame(static of => of.Min()).Average(),
            MedianPart(ThreadTimes.Worker), MedianPart(ThreadTimes.Resolver), MedianPart(ThreadTimes.CommandStream), _videoOut.UnknownAnswers, hash);
        Say(result.Line);
        return result;

        double MedianOf(string name, Func<(string Name, double Milliseconds, double Instructions), double> of) =>
            Median(passes.Select(pass => pass.Threads.Where(thread => thread.Name == name).Select(of).DefaultIfEmpty().First()));

        (double Milliseconds, double Instructions) MedianPart(string part) =>
            (Median(passes.Select(pass => Of(pass, part).Milliseconds)), Median(passes.Select(pass => Of(pass, part).Instructions)));

        // A pass whose frames show nothing has one number for all.
        double[] ByFrame(Func<IEnumerable<double>, double> of) =>
            [.. Enumerable.Range(0, passes.Min(static pass => pass.Gpu.Length)).Select(index => of(passes.Select(pass => pass.Gpu[index])))];
    }

    internal static double Median(IEnumerable<double> values)
    {
        var sorted = values.Order().ToArray();
        return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
    }

    // Command buffers overlap on the GPU: each moment counts once.
    internal static double BusyMilliseconds(IEnumerable<(ulong Work, double Start, double End)> times)
    {
        var (busy, until) = (0.0, double.MinValue);
        foreach (var (_, start, end) in times.OrderBy(static time => time.Start))
        {
            busy += Math.Max(0, end - Math.Max(start, until));
            until = Math.Max(until, end);
        }

        return busy * 1000;
    }

    // The time both had work on the GPU.
    internal static double SharedMilliseconds(IReadOnlyCollection<(ulong Work, double Start, double End)> one, IReadOnlyCollection<(ulong Work, double Start, double End)> other) =>
        BusyMilliseconds(one) + BusyMilliseconds(other) - BusyMilliseconds(one.Concat(other));

    public void Stop()
    {
        _stopping = true;
        FrameRecordHooks.Attach(null, null);
        FrameRecordHooks.AttachReplay(null, null);
        FrameRecordHooks.Interrupt = null;
    }

    // ---- the events ----

    // Damaged or unfinished event files are refused before anything plays.
    private void ReadEvents()
    {
        for (var at = 0; at < _events.Length;)
        {
            if (at + 5 > _events.Length || (MemoryMarshal.Read<int>(_events.AsSpan(at + 1)) is var length && (length < 0 || at + 5 + length > _events.Length)) ||
                !Enum.IsDefined((FrameEventKind)_events[at]))
            {
                throw new InvalidDataException($"The recording's events are damaged at 0x{at:X}.");
            }

            _index.Add(new Event((FrameEventKind)_events[at], at + 5, length));
            at += 5 + length;
        }

        if (_index.Count != _header.Events)
        {
            throw new InvalidDataException($"The recording has {_index.Count} events; its header says {_header.Events}.");
        }

        for (var index = 0; index < _index.Count; index++)
        {
            var (kind, start, bytes) = _index[index];
            if (kind == FrameEventKind.LabelSeen)
            {
                var label = (MemoryMarshal.Read<ulong>(_events.AsSpan(start)), bytes - sizeof(ulong));
                if (!_labelEvents.TryGetValue(label, out var seen))
                {
                    _labelEvents[label] = seen = [];
                }

                seen.Add(index);
            }
            else if (kind == FrameEventKind.Call && (FrameCallKind)MemoryMarshal.Read<uint>(_events.AsSpan(start)) is not (FrameCallKind.SubmitDone or FrameCallKind.WaitFrameBoundary) and var call)
            {
                // Mappings that changed between two processes went through their own calls. No recording at hand has one.
                throw new InvalidDataException($"The recording has a call {(uint)call} between two processes, which one process does not know. Record again.");
            }
        }
    }

    private void Play(int loop)
    {
        Array.Clear(_progress);
        GuestWaitsAt(BeforePass);
        for (var index = 0; index < _index.Count; index++)
        {
            var (kind, at, length) = _index[index];
            var body = _events.AsSpan(at, length);
            ThrowIfFailed();
            switch (kind)
            {
                case FrameEventKind.Record:
                    var type = (FrameRecordKind)MemoryMarshal.Read<uint>(body);
                    _doing = $"{type}, event {index} of {_index.Count}";
                    GiveRecord(type, body[4..], loop);
                    break;
                case FrameEventKind.Call:
                    var call = (FrameCallKind)MemoryMarshal.Read<uint>(body);
                    _doing = $"{call}, event {index} of {_index.Count}";
                    GuestWaitsAt(index);
                    _inCall = true;
                    WaitFor(call, body[8..]);
                    _inCall = false;
                    break;
                case FrameEventKind.Write:
                    if (!_storedEarly.Contains(index))
                    {
                        StoreAll(index);
                    }

                    break;
                case FrameEventKind.View:
                    const uint mapped = 1;
                    _guest.ChangeView(MemoryMarshal.Read<uint>(body) == mapped, new FrameView(
                        MemoryMarshal.Read<ulong>(body[8..]), MemoryMarshal.Read<ulong>(body[16..]), MemoryMarshal.Read<ulong>(body[24..]), MemoryMarshal.Read<uint>(body[4..])));
                    break;
                case FrameEventKind.Span:
                    _guest.ChangeSpan((FrameSpanChange)MemoryMarshal.Read<uint>(body), MemoryMarshal.Read<ulong>(body[8..]), MemoryMarshal.Read<ulong>(body[16..]),
                        MemoryMarshal.Read<uint>(body[4..]));
                    break;
                case FrameEventKind.DisplayTable:
                    _videoOut.TakeDisplayTable(body);
                    break;
                case FrameEventKind.LabelSeen:
                    WaitForLabel(MemoryMarshal.Read<ulong>(body), body[8..].ToArray(), index);
                    break;
                case FrameEventKind.Progress:
                    var step = MemoryMarshal.Read<uint>(body);
                    var count = MemoryMarshal.Read<uint>(body[4..]);
                    var what = $"{(FrameProgress)step} {count} (event {index} of {_index.Count})";
                    GuestWaitsAt(index);
                    // Behind the GPU's last work a flip or an interrupt is still on its way for a moment.
                    WaitUntil(() => Volatile.Read(ref _progress[step]) >= count, what, () => $"{Volatile.Read(ref _progress[step])} came", _backend.StandsStill);
                    break;
            }
        }
    }

    private void StoreAll(int index)
    {
        _doing = $"guest stores, event {index} of {_index.Count}";
        var (_, at, length) = _index[index];
        foreach (var label in _labelStores.GetValueOrDefault(index) ?? [])
        {
            lock (_told[label])
            {
                _told[label].Clear();
            }
        }

        HoldStreams();
        for (var body = _events.AsSpan(at, length); !body.IsEmpty;)
        {
            var end = 12 + MemoryMarshal.Read<int>(body[8..]);
            _guest.Store(MemoryMarshal.Read<ulong>(body), body[12..end]);
            body = body[end..];
        }
    }

    // What the guest's calls into the libraries came to.
    private void GiveRecord(FrameRecordKind kind, ReadOnlySpan<byte> payload, int loop)
    {
        switch (kind)
        {
            case FrameRecordKind.SubmitCommandBytes:
                TakeCommandBytes(payload);
                break;
            case FrameRecordKind.SubmitCommandStream:
                Submit(MemoryMarshal.Read<FrameSubmission>(payload), loop);
                _streamsMoved = true;
                break;
            case FrameRecordKind.FlipRequest:
                var flip = MemoryMarshal.Read<FrameFlipRequest>(payload);
                var id = _videoOut.NewFlip();
                if (!_gpu.TrySubmitGuestImage(flip.Handle, flip.BufferIndex, flip.Address, flip.Width, flip.Height, flip.PitchInPixel, id))
                {
                    Fail($"the GPU side refused flip {id}");
                }

                break;
            case FrameRecordKind.ShaderHeader:
                var snapshot = FrameRecordingMessages.ReadShader(payload, out var code);
                FrameReplayGuest.RegisterShader(code, snapshot);
                break;
            case FrameRecordKind.CreatedShader:
                _createdShaders++;
                break;
            case FrameRecordKind.FusedProgram:
                if (FrameRecordingMessages.ReadFusedProgram(payload, out var entry, out var entryHeader, out var continuation, out var continuationHeader) is { } descriptor)
                {
                    Gen5ShaderTranslator.RegisterFusedProgram(_context, entry, entryHeader, continuation, continuationHeader, descriptor);
                }
                else
                {
                    _ = Gen5ShaderTranslator.UnregisterFusedProgram(_context, entry);
                }

                break;
            case FrameRecordKind.TessellationRings:
                var rings = MemoryMarshal.Read<FrameTessellationRings>(payload);
                TessellationRings.TessFactorRing = rings.FactorRing;
                TessellationRings.TessFactorRingSize = rings.FactorRingSize;
                TessellationRings.SetOffchip(rings.OffchipBuffer, rings.OffchipParameter);
                break;
            case FrameRecordKind.FrameBoundary:
                var outcome = _gpu.BeginSubmitDone(_guest.Memory, out var wait);
                _boundaries[MemoryMarshal.Read<ulong>(payload)] = (outcome, wait);
                break;
            default:
                throw new InvalidDataException($"The recording has a record {(uint)kind} this build does not play.");
        }
    }

    private void TakeCommandBytes(ReadOnlySpan<byte> payload)
    {
        var piece = MemoryMarshal.Read<FrameSubmissionBytes>(payload);
        var bytes = payload[sizeof(FrameSubmissionBytes)..];
        if (piece.Offset == 0)
        {
            DropCommands();
            _commands = ArrayPool<byte>.Shared.Rent((int)piece.TotalBytes);
        }

        if (_commands is null || piece.Offset != (uint)_commandBytes || _commandBytes + bytes.Length > (int)piece.TotalBytes)
        {
            throw new InvalidDataException($"The buffer of submission {piece.SubmissionId} is not whole in the recording.");
        }

        bytes.CopyTo(_commands.AsSpan(_commandBytes));
        _commandBytes += bytes.Length;
    }

    private void DropCommands()
    {
        if (_commands is not null)
        {
            ArrayPool<byte>.Shared.Return(_commands);
        }

        (_commands, _commandBytes) = (null, 0);
    }

    private void Submit(in FrameSubmission submission, int loop)
    {
        object? copy = null;
        if (submission.CopiedBytes != 0)
        {
            if (_commands is null || _commandBytes != submission.CopiedBytes || submission.CopiedBytes != submission.DwordCount * sizeof(uint))
            {
                throw new InvalidDataException($"The buffer of submission {submission.SubmissionId} has {_commandBytes} bytes in the recording, not {submission.CopiedBytes}.");
            }

            // As the submit call does (AgcExports.Submissions.cs): a compute buffer is walked from its copy only where that is wanted.
            if (submission.Queue == 0 ? SubmitCapture.Enabled : SubmitCapture.CopiesCompute)
            {
                copy = SubmitCapture.PacketsCopy(_commands, _commandBytes);
                (_commands, _commandBytes) = (null, 0);
            }
        }
        else if (submission.Queue != 0 && SubmitCapture.CopiesCompute)
        {
            var bytes = (int)submission.DwordCount * sizeof(uint);
            var commands = ArrayPool<byte>.Shared.Rent(bytes);
            if (!_guest.Memory.TryRead(submission.Address, commands.AsSpan(0, bytes)))
            {
                throw new InvalidDataException($"The commands of submission {submission.SubmissionId} at 0x{submission.Address:X} are not in the recording.");
            }

            copy = SubmitCapture.PacketsCopy(commands, bytes);
        }

        DropCommands();
        _gpu.SubmitCommandStream(_guest.Memory, submission.Queue, submission.Address, submission.DwordCount, submission.SubmissionId + ((ulong)loop << 32), copy);
    }

    private void WaitFor(FrameCallKind call, ReadOnlySpan<byte> request)
    {
        if (call == FrameCallKind.SubmitDone)
        {
            _ = _gpu.SubmitDone(_guest.Memory);
            return;
        }

        // Without one: of a boundary before the recording.
        if (_boundaries.Remove(MemoryMarshal.Read<FrameBoundaryWait>(request).Ticket, out var boundary) &&
            boundary is { Outcome: IdleOutcome.Completed, Wait: { } wait })
        {
            _ = wait();
        }
    }

    private void LoadState()
    {
        _doing = "loading the queues' state";
        using var reader = new BinaryReader(new MemoryStream(_state.Backend));
        foreach (var note in _backend.LoadFrameState(reader, images: true))
        {
            if (_notes.Add(note))
            {
                Say($"WARNING, {note}");
            }
        }
    }

    private readonly HashSet<string> _notes = [];

    // On a thread of the GPU side.
    private void NoteFlip(ulong _)
    {
        _flips.Enqueue((Stopwatch.GetTimestamp(), _backend.FinishedWork));
        Interlocked.Increment(ref _progress[(int)FrameProgress.FlipOnGpu]);
    }

    private void WriteDumps(string name)
    {
        foreach (var (address, bytes) in _options.Dumps)
        {
            Directory.CreateDirectory(_options.Pictures!);
            var path = Path.Combine(_options.Pictures!, $"replay-{name}-0x{address:X}.bin");
            using var file = File.Create(path);
            for (var at = address; at < address + bytes;)
            {
                var host = _guest.Host(at, out var contiguous);
                var length = Math.Min(Math.Min(contiguous, address + bytes - at), 1UL << 30);
                file.Write(new ReadOnlySpan<byte>(host, (int)length));
                at += length;
            }

            Say($"0x{address:X}+0x{bytes:X} {path}");
        }
    }

    // The frame on display, which the presenter shows once more for a capture: once the last flip of the pass got there.
    private void TakePicture(string name)
    {
        // Not the last one the GPU is known to be through with: word of that comes a little behind the GPU, and the picture was one too old.
        var last = _videoOut.LastFlip;
        if (last == 0)
        {
            Say("no picture: the frames show none");
            return;
        }

        _doing = "taking the picture";
        WaitUntil(() => _videoOut.IsPresented(last), $"flip {last} on the display");
        CapturedFrame? frame = null;
        var came = 0;
        PresenterFrameCapture.RequestFrameCapture(taken =>
        {
            frame = taken;
            Volatile.Write(ref came, 1);
        });
        WaitUntil(() => Volatile.Read(ref came) != 0, "the picture");
        if (frame is null)
        {
            throw new InvalidOperationException("The picture could not be taken.");
        }

        Directory.CreateDirectory(_options.Pictures!);
        var path = Path.Combine(_options.Pictures!, $"replay-{name}.png");
        PngFile.WriteBgra(path, frame.Pixels, frame.Width);
        Say($"picture {path} {frame.Width}x{frame.Height} {FramePages.Hash(frame.Pixels):X16}");
    }

    // A call that hangs inside the GPU side.
    private void Watch()
    {
        var last = _doing;
        var since = Stopwatch.StartNew();
        while (!_stopping)
        {
            Thread.Sleep(100);
            if (!ReferenceEquals(last, _doing))
            {
                last = _doing;
                since.Restart();
            }
            else if (since.Elapsed > _options.Patience * 4)
            {
                Fail($"nothing moved for {since.Elapsed.TotalSeconds:F0} s at {last}");
                Console.Error.WriteLine($"[FRAME-REPLAY][ERROR] the queues: {_backend.DescribeQueues()}");
                Program.EndNow();
            }
        }
    }

    private void Fail(string why)
    {
        if (_failure is null)
        {
            _failure = why;
            Console.Error.WriteLine($"[FRAME-REPLAY][ERROR] {why}");
        }
    }

    private void ThrowIfFailed()
    {
        if (_failure is { } failure)
        {
            throw new InvalidOperationException(failure);
        }
    }

    private void StartThread(string name, Action body) => new Thread(() =>
    {
        try
        {
            body();
        }
        catch (Exception exception) when (!_stopping)
        {
            Fail(exception.ToString());
        }
    }) { IsBackground = true, Name = name }.Start();

    internal static void Say(string text) => Console.Error.WriteLine($"[FRAME-REPLAY] {text}");
}

internal sealed record FrameReplayResult(int Frames, int Passes, double PassMilliseconds, double FrameMilliseconds, double[] GpuMilliseconds, double LeastGpuMilliseconds,
    (double Milliseconds, double Instructions) Worker, (double Milliseconds, double Instructions) Resolver, (double Milliseconds, double Instructions) CommandStream,
    long UnknownAnswers, ulong MemoryHash)
{
    /// <summary>What scripts/macos/replay-frames.sh reads: names ending in _ms or _minstr are averaged.</summary>
    public string Line => string.Create(CultureInfo.InvariantCulture,
        $"RESULT passes={Passes} frames={Frames} frame_ms={FrameMilliseconds:F2} pass_ms={PassMilliseconds:F2} gpu_ms={GpuMilliseconds.Average():F2} gpu_least_ms={LeastGpuMilliseconds:F2} {string.Join(' ', GpuMilliseconds.Select(static (ms, index) => string.Create(CultureInfo.InvariantCulture, $"gpu{index + 2}_ms={ms:F2}")))} worker_cpu_ms={Worker.Milliseconds:F2} resolver_cpu_ms={Resolver.Milliseconds:F2} stream_cpu_ms={CommandStream.Milliseconds:F2} worker_minstr={Worker.Instructions / 1e6:F1} resolver_minstr={Resolver.Instructions / 1e6:F1} stream_minstr={CommandStream.Instructions / 1e6:F1} unknown_answers={UnknownAnswers} memory={MemoryHash:X16}");
}
