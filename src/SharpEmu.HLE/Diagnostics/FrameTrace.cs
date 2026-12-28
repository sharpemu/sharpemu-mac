// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using SharpEmu.Logging;

namespace SharpEmu.HLE.Diagnostics;

/// <summary>What a record of the frame trace tells. The names go into the file, so the reader needs no copy of the numbers.</summary>
public enum FrameTraceKind : byte
{
    None = 0,
    /// <summary>A guest flip request. A: requests so far, B: this process's GC pause since its start, ns.</summary>
    GuestFlip,
    /// <summary>The GPU worker published a flip. A: flips so far, B: this process's GC pause since its start, ns.</summary>
    WorkerFlip,
    /// <summary>The presenter took a new guest frame. A: its sequence.</summary>
    Shown,
    /// <summary>A guest thread ran on this host thread. A: guest thread, D: its name.</summary>
    GuestRun,
    /// <summary>This host thread made a blocked guest thread ready. Start: blocked since, A: guest thread, B: what it waited for (string), D: name.</summary>
    GuestReady,
    /// <summary>A guest thread's submission call. A: submission, C: queue.</summary>
    GuestSubmit,
    /// <summary>A record written to the other process. A: its number in this direction, Sub: message type (0: not noted). It can be taken
    /// any time after Start.</summary>
    Send,
    /// <summary>The same record taken by the other process, until it was dealt with.</summary>
    Receive,
    /// <summary>A synchronous call to the other process. A: opcode.</summary>
    Call,
    /// <summary>Its answer in the other process. A: opcode.</summary>
    Serve,
    /// <summary>The command stream interpreted a piece of a submission. A: submission, B: address waited for, C: queue, Sub: SliceResult.</summary>
    Slice,
    /// <summary>The command stream queued items for the worker. A: first position, B: last, C: resolver jobs submitted by then, D: items.</summary>
    Queued,
    /// <summary>A program resolution. A: job, B: its gate, C: when it was submitted, D: how it was answered, Sub: 1 dispatch, 2 draw, Flags: 1 on the worker.</summary>
    Job,
    /// <summary>Consecutive items of one kind on the worker. A: first position, B: first and last job taken, plus one (low and high half; 0: none), C: gated items
    /// run at its end, D: items, Sub: 1 dispatch, 2 draw, 3 other.</summary>
    Work,
    /// <summary>A command buffer was committed. A: serial, B: reason (string), D: last work recorded into it (string).</summary>
    Commit,
    /// <summary>The GPU ran a command buffer (Metal's GPUStartTime to GPUEndTime). A: serial.</summary>
    Gpu,
    /// <summary>The driver scheduled it (kernelStartTime to kernelEndTime). A: serial.</summary>
    Kernel,
    /// <summary>Its completion handler. A: serial.</summary>
    Handler,
    /// <summary>End-of-pipe work of a serial on the completion thread. A: serial.</summary>
    Completion,
    /// <summary>An end-of-pipe label was recorded. A: address, B: value, C: the serial that publishes it, Sub: 1 when the GPU writes it.</summary>
    Label,
    /// <summary>The thread waited. Sub: <see cref="FrameTraceWait"/>, A: what for, the rest by reason.</summary>
    Wait,
    /// <summary>The thread let a wait of reason Sub go on. A: up to what (0: unknown).</summary>
    Signal,
}

/// <summary>Why a thread waited (<see cref="FrameTraceKind.Wait"/>).</summary>
public enum FrameTraceWait : byte
{
    None = 0,
    /// <summary>The worker, for the resolution of job A.</summary>
    Job,
    /// <summary>The worker, for the first A jobs.</summary>
    JobsBefore,
    /// <summary>The worker, for the resolvers to hold still.</summary>
    ResolverPause,
    /// <summary>The worker, for serial A. B: ticks until the signal, C: address read, D: MetalWaitReason.</summary>
    GpuSerial,
    /// <summary>The worker, with nothing queued. A: the position it runs next.</summary>
    WorkerIdle,
    /// <summary>The worker, for another thread's pipeline build.</summary>
    Pipeline,
    /// <summary>The worker, for the threads that compare the heap with it.</summary>
    CompareCrew,
    /// <summary>The command stream, with no submission.</summary>
    StreamNoWork,
    /// <summary>The command stream, with every queue at a wait packet. A: address of the last.</summary>
    StreamBlocked,
    /// <summary>The command stream, for room in the worker's queue. A: the position that makes it.</summary>
    StreamSpace,
    /// <summary>The command stream, for the worker to have run position A.</summary>
    StreamPosition,
    /// <summary>A resolver, for the worker to have run A gated items.</summary>
    ResolverGate,
    /// <summary>A resolver, with no job. A: the job that ended it.</summary>
    ResolverIdle,
    /// <summary>The lock the resolutions share.</summary>
    ResolveLock,
    /// <summary>A resolver shard's own lock.</summary>
    ShardLock,
    /// <summary>A guest thread that keeps its host thread, for an event queue.</summary>
    EventQueue,
    /// <summary>A guest thread, for the GPU to be done with its frame boundary A.</summary>
    SubmitDone,
    /// <summary>A guest thread that keeps its host thread, for the time it asked to sleep. A: microseconds.</summary>
    GuestSleep,
}

/// <summary>One record: 48 bytes, the machine's byte order, times in Stopwatch ticks (CLOCK_UPTIME_RAW, the base of mach_absolute_time).</summary>
[StructLayout(LayoutKind.Sequential, Size = Size)]
public struct FrameTraceRecord
{
    public const int Size = 48;

    public long Start;
    public long End;
    public ulong A;
    public ulong B;
    public ulong C;
    public FrameTraceKind Kind;
    public byte Sub;
    public ushort Flags;
    public uint D;
}

/// <summary>
/// The frame trace (docs/macos/configuration.md, "Frame trace"): the live switch SHARPEMU_FRAME_TRACE=&lt;frames&gt; records which
/// thread did or waited for what over that many frames, in both processes of the split, and writes it to the logs folder
/// afterwards. scripts/macos/frametrace.py reads the critical path of each frame out of it. A site that is off costs the load in
/// <see cref="On"/>. Records go into chunks of one block of native memory, one chunk to a thread at a time, without a lock; what
/// does not fit is counted.
/// </summary>
public static unsafe class FrameTrace
{
    public const string Variable = "SHARPEMU_FRAME_TRACE";

    /// <summary>The first bytes of a file; then a 32-bit length, that much JSON, and the records.</summary>
    public const string Magic = "SEFRTRC1";

    /// <summary>Most a capture may record: 256 MB for both processes, of which the GPU process records nearly all.</summary>
    public const long GpuHostBytes = 192L << 20;
    public const long GuestBytes = 64L << 20;

    /// <summary>A capture with no flips ends by itself.</summary>
    internal const int TimeoutSeconds = 60;

    internal const int ChunkBytes = 64 << 10;
    internal const int ChunkRecords = ChunkBytes / FrameTraceRecord.Size;
    private const int MostStrings = 1 << 16;

    // The number of the running capture; 0 while none runs.
    private static int s_capture;

    private static readonly object Gate = new();
    private static readonly ConcurrentDictionary<string, uint> Strings = new(StringComparer.Ordinal);
    private static int _strings;
    private static int _captures;
    private static bool _busy;
    private static int _lastRequest;
    private static int _framesWanted;
    private static long _guestFlips;
    private static long _workerFlips;
    private static byte* _block;
    private static long _blockBytes;
    private static ThreadBuffer?[] _owners = [];
    private static int _nextChunk;
    private static long _dropped;
    private static long _started;
    private static long _stopped;
    private static ManualResetEventSlim? _ended;
    private static Thread? _writer;
    private static string _process = "test";

    /// <summary>Where the switch's captures go.</summary>
    internal static string Folder { get; set; } = SharpEmuPaths.LogsPath("frame-trace");

    [ThreadStatic]
    private static ThreadBuffer? t_buffer;

    /// <summary>The worker's items, and the positions the command stream queued: each has one thread.</summary>
    public static readonly FrameTraceStretch Worker = new(FrameTraceKind.Work);
    public static readonly FrameTraceStretch Stream = new(FrameTraceKind.Queued);

    private sealed class ThreadBuffer(int thread, string name)
    {
        public readonly int Thread = thread;
        public readonly string Name = name;
        public int Capture;
        public int Chunk;
        public FrameTraceRecord* Next;
        public FrameTraceRecord* End;
    }

    /// <summary>Whether a capture runs: one load.</summary>
    public static bool On
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Volatile.Read(ref s_capture) != 0;
    }

    /// <summary>The number of the running capture, or 0.</summary>
    internal static int Capture => Volatile.Read(ref s_capture);

    /// <summary>Records that found no room in the last capture.</summary>
    public static long Dropped => Interlocked.Read(ref _dropped);

    /// <summary>The start of a span for <see cref="Span"/> or <see cref="Wait"/>: the time, or 0 while no capture runs.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long Begin() => On ? Stopwatch.GetTimestamp() : 0;

    /// <summary>What the thread did from <paramref name="start"/> (<see cref="Begin"/>; 0 records nothing) until now.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Span(FrameTraceKind kind, long start, ulong a = 0, ulong b = 0, ulong c = 0, uint d = 0, byte sub = 0, ushort flags = 0)
    {
        if (start != 0)
        {
            Record(kind, start, Stopwatch.GetTimestamp(), a, b, c, d, sub, flags);
        }
    }

    /// <summary>The thread waited from <paramref name="start"/> (<see cref="Begin"/>; 0 records nothing) until now.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Wait(FrameTraceWait reason, long start, ulong a = 0, ulong b = 0, ulong c = 0, uint d = 0)
    {
        if (start != 0)
        {
            Record(FrameTraceKind.Wait, start, Stopwatch.GetTimestamp(), a, b, c, d, (byte)reason);
        }
    }

    /// <summary>The thread lets a wait go on.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Signal(FrameTraceWait reason, ulong a = 0)
    {
        if (On)
        {
            var now = Stopwatch.GetTimestamp();
            Record(FrameTraceKind.Signal, now, now, a, sub: (byte)reason);
        }
    }

    /// <summary>
    /// What began at <paramref name="start"/>, as far as the running capture saw it: a start noted in an earlier one, or none (0),
    /// is before this one began.
    /// </summary>
    public static long Since(long start) => Math.Max(start, Interlocked.Read(ref _started));

    /// <summary>One record, when a capture runs.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void Record(FrameTraceKind kind, long start, long end, ulong a = 0, ulong b = 0, ulong c = 0, uint d = 0, byte sub = 0,
        ushort flags = 0)
    {
        var capture = Volatile.Read(ref s_capture);
        if (capture == 0)
        {
            return;
        }

        var buffer = t_buffer ??= new ThreadBuffer(Environment.CurrentManagedThreadId, Thread.CurrentThread.Name ?? string.Empty);
        if ((buffer.Capture != capture || buffer.Next == buffer.End) && !TakeChunk(buffer, capture))
        {
            Interlocked.Increment(ref _dropped);
            return;
        }

        var next = buffer.Next;
        next->Start = start;
        next->End = end;
        next->A = a;
        next->B = b;
        next->C = c;
        next->Kind = kind;
        next->Sub = sub;
        next->Flags = flags;
        next->D = d;
        buffer.Next = next + 1;
    }

    private static bool TakeChunk(ThreadBuffer buffer, int capture)
    {
        // Past the end the count stays: a dropped record does not move it on.
        if (Volatile.Read(ref _nextChunk) >= _owners.Length)
        {
            return false;
        }

        var chunk = Interlocked.Increment(ref _nextChunk) - 1;
        if (chunk >= _owners.Length)
        {
            return false;
        }

        buffer.Capture = capture;
        buffer.Chunk = chunk;
        buffer.Next = (FrameTraceRecord*)(_block + ((long)chunk * ChunkBytes));
        buffer.End = buffer.Next + ChunkRecords;
        Volatile.Write(ref _owners[chunk], buffer);
        return true;
    }

    /// <summary>A number for <paramref name="text"/> in the file's string table: 0 for none, or when the table is full.</summary>
    public static uint Text(string? text)
    {
        if (string.IsNullOrEmpty(text) || !On)
        {
            return 0;
        }

        if (Strings.TryGetValue(text, out var known))
        {
            return known;
        }

        return Volatile.Read(ref _strings) >= MostStrings ? 0 : Strings.GetOrAdd(text, static _ => (uint)Interlocked.Increment(ref _strings));
    }

    // ---- frames ----

    /// <summary>A guest flip request (<see cref="LiveAb.GuestFrame"/>).</summary>
    internal static void GuestFrame()
    {
        if (On)
        {
            NoteFlip(FrameTraceKind.GuestFlip, ref _guestFlips);
            // Where no worker counts (the guest process of the split): past the GPU process's last frame, which starts later.
            if (Interlocked.Read(ref _guestFlips) > _framesWanted + 3)
            {
                Stop();
            }
        }
    }

    /// <summary>The worker published a flip (<see cref="LiveAb.WorkerFrame"/>).</summary>
    internal static void WorkerFrame()
    {
        if (On)
        {
            NoteFlip(FrameTraceKind.WorkerFlip, ref _workerFlips);
            // The first flip only starts the first frame.
            if (Interlocked.Read(ref _workerFlips) > _framesWanted)
            {
                // The item that published the flip is still running: what it did until here belongs to the last frame.
                Worker.Cut();
                Stop();
            }
        }
    }

    private static void NoteFlip(FrameTraceKind kind, ref long count)
    {
        var now = Stopwatch.GetTimestamp();
        Record(kind, now, now, (ulong)Interlocked.Increment(ref count), (ulong)GC.GetTotalPauseDuration().Ticks * 100);
    }

    // ---- a capture ----

    /// <summary>Ties the live switch to this process (<see cref="LiveAb.Start"/>).</summary>
    internal static void Arm(string process)
    {
        _process = process;
        LiveSwitches.FrameTraceFrames.Subscribe(static frames => Request(frames));
    }

    /// <summary>The switch changed: a higher value starts a capture of that many frames, 0 ends the running one.</summary>
    internal static void Request(int frames)
    {
        var previous = Interlocked.Exchange(ref _lastRequest, frames);
        if (frames == 0)
        {
            Stop();
        }
        else if (frames > previous)
        {
            _ = Start(frames, _process, _process == "gpuhost" ? GpuHostBytes : GuestBytes, Folder, Console.Error);
        }
        else
        {
            Console.Error.WriteLine($"[FRAME-TRACE][WARN] proc={_process} {Variable}={frames} is not above {previous}: no new capture.");
        }
    }

    /// <summary>Starts a capture; false (and a line) when the last one is still being recorded or written.</summary>
    public static bool Start(int frames, string process, long capBytes, string directory, TextWriter log)
    {
        lock (Gate)
        {
            if (_busy)
            {
                log.WriteLine($"[FRAME-TRACE][WARN] proc={process} the last capture is not written yet: {Variable}={frames} is refused.");
                return false;
            }

            _busy = true;
            var chunks = (int)Math.Max(capBytes / ChunkBytes, 1);
            var bytes = (long)chunks * ChunkBytes;
            if (_blockBytes < bytes)
            {
                // Kept for good: a thread stopped between its look at s_capture and its store may still write into it. Its pages are
                // given back after each capture (GiveBack), so what stays is address space.
                _block = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 16 << 10);
                _blockBytes = bytes;
            }
            else
            {
                TakeBack(_block, _blockBytes);
            }

            _owners = new ThreadBuffer?[chunks];
            _nextChunk = 0;
            _dropped = 0;
            _guestFlips = _workerFlips = 0;
            _framesWanted = frames;
            Strings.Clear();
            _strings = 0;
            _stopped = 0;
            var ended = _ended = new ManualResetEventSlim(false);
            var capture = ++_captures;
            _started = Stopwatch.GetTimestamp();
            Volatile.Write(ref s_capture, capture);
            log.WriteLine($"[FRAME-TRACE] start proc={process} capture={capture} frames={frames} cap_mb={bytes >> 20}");
            _writer = new Thread(() => Finish(ended, capture, process, frames, directory, log))
            {
                IsBackground = true,
                Name = "SharpEmu frame trace",
            };
            _writer.Start();
            return true;
        }
    }

    // Number 1 first. A number two threads fought over may have no text, and a thread that was recording when the capture
    // ended may have added one after they were counted.
    internal static string?[] InOrder(IEnumerable<KeyValuePair<string, uint>> numbered, int count)
    {
        var strings = new string?[count];
        foreach (var (text, number) in numbered)
        {
            if (number > strings.Length)
            {
                Array.Resize(ref strings, (int)number);
            }

            strings[number - 1] = text;
        }

        return strings;
    }

    /// <summary>Ends the running capture: its thread writes the file.</summary>
    public static void Stop()
    {
        if (Interlocked.Exchange(ref s_capture, 0) != 0)
        {
            Interlocked.Exchange(ref _stopped, Stopwatch.GetTimestamp());
            _ended?.Set();
        }
    }

    /// <summary>Waits until the last capture is written (tests).</summary>
    public static bool WaitWritten(TimeSpan timeout) => _writer is not { } writer || writer.Join(timeout);

    private static void Finish(ManualResetEventSlim ended, int capture, string process, int frames, string directory, TextWriter log)
    {
        if (!ended.Wait(TimeSpan.FromSeconds(TimeoutSeconds)))
        {
            log.WriteLine($"[FRAME-TRACE][WARN] proc={process} capture={capture} saw no {frames} frames in {TimeoutSeconds} s: it ends here.");
            Stop();
            ended.Wait();
        }

        // A thread that saw the capture run writes its last record meanwhile.
        Thread.Sleep(50);
        try
        {
            Directory.CreateDirectory(directory);
            var epoch = Environment.GetEnvironmentVariable(LiveAb.EpochVariable);
            var path = Path.Combine(directory, $"frametrace-{(string.IsNullOrWhiteSpace(epoch) ? "0" : epoch)}-{capture}-{process}.bin");
            var records = Write(path, capture, process, frames);
            log.WriteLine($"[FRAME-TRACE] wrote proc={process} capture={capture} records={records} dropped={Dropped} " +
                $"ms={((_stopped - _started) * 1000.0 / Stopwatch.Frequency).ToString("F0", CultureInfo.InvariantCulture)} path={path}");
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            log.WriteLine($"[FRAME-TRACE][ERROR] proc={process} capture={capture} was not written: {exception.Message}");
        }
        finally
        {
            GiveBack(_block, _blockBytes);
            lock (Gate)
            {
                _busy = false;
            }

            // The same value again starts the next capture.
            if (Interlocked.CompareExchange(ref _lastRequest, 0, frames) == frames && LiveSwitches.FrameTraceFrames.Value == frames)
            {
                LiveSwitches.FrameTraceFrames.SetNow(0);
            }
        }
    }

    private static long Write(string path, int capture, string process, int frames)
    {
        var chunks = Math.Min(Volatile.Read(ref _nextChunk), _owners.Length);
        var threads = new List<(ThreadBuffer Buffer, List<int> Chunks, long Records)>();
        for (var chunk = 0; chunk < chunks; chunk++)
        {
            if (Volatile.Read(ref _owners[chunk]) is not { } owner)
            {
                continue;
            }

            var index = threads.FindIndex(entry => ReferenceEquals(entry.Buffer, owner));
            if (index < 0)
            {
                index = threads.Count;
                threads.Add((owner, [], 0));
            }

            threads[index].Chunks.Add(chunk);
            threads[index] = threads[index] with { Records = threads[index].Records + RecordsIn(owner, chunk) };
        }

        using var json = new MemoryStream();
        using (var writer = new Utf8JsonWriter(json))
        {
            var (stopwatch, mach) = ClockPair();
            writer.WriteStartObject();
            writer.WriteString("process", process);
            writer.WriteNumber("pid", Environment.ProcessId);
            writer.WriteNumber("capture", capture);
            writer.WriteNumber("frames", frames);
            writer.WriteNumber("frequency", Stopwatch.Frequency);
            writer.WriteNumber("start", _started);
            writer.WriteNumber("end", _stopped);
            writer.WriteNumber("dropped", Dropped);
            writer.WriteNumber("record_bytes", FrameTraceRecord.Size);
            // This process's Stopwatch and mach_absolute_time (in ns), read together.
            writer.WriteNumber("clock_stopwatch", stopwatch);
            writer.WriteNumber("clock_mach_ns", mach);
            WriteNames<FrameTraceKind>(writer, "kinds");
            WriteNames<FrameTraceWait>(writer, "waits");
            writer.WriteStartArray("strings");
            foreach (var text in InOrder(Strings, Volatile.Read(ref _strings)))
            {
                writer.WriteStringValue(text ?? string.Empty);
            }

            writer.WriteEndArray();
            writer.WriteStartArray("threads");
            foreach (var (buffer, _, count) in threads)
            {
                writer.WriteStartObject();
                writer.WriteNumber("id", buffer.Thread);
                writer.WriteString("name", buffer.Name);
                writer.WriteNumber("records", count);
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
            writer.WriteEndObject();
        }

        using var file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read);
        file.Write(Encoding.ASCII.GetBytes(Magic));
        file.Write(BitConverter.GetBytes((int)json.Length));
        json.WriteTo(file);
        var total = 0L;
        foreach (var (buffer, owned, count) in threads)
        {
            foreach (var chunk in owned)
            {
                file.Write(new ReadOnlySpan<byte>(_block + ((long)chunk * ChunkBytes), RecordsIn(buffer, chunk) * FrameTraceRecord.Size));
            }

            total += count;
        }

        return total;
    }

    // Only a thread's last chunk is not full.
    private static int RecordsIn(ThreadBuffer owner, int chunk) =>
        owner.Chunk == chunk ? (int)(owner.Next - (FrameTraceRecord*)(_block + ((long)chunk * ChunkBytes))) : ChunkRecords;

    private static void WriteNames<T>(Utf8JsonWriter writer, string name)
        where T : struct, Enum
    {
        writer.WriteStartArray(name);
        foreach (var value in Enum.GetNames<T>())
        {
            writer.WriteStringValue(value);
        }

        writer.WriteEndArray();
    }

    /// <summary>Stopwatch and mach_absolute_time in nanoseconds, the second between two reads of the first.</summary>
    internal static (long Stopwatch, long MachNanoseconds) ClockPair()
    {
        var before = Stopwatch.GetTimestamp();
        var mach = before;
        if (OperatingSystem.IsMacOS())
        {
            _ = mach_timebase_info(out var timebase);
            // The first call binds the import; it must not lie between the reads.
            _ = mach_absolute_time();
            before = Stopwatch.GetTimestamp();
            mach = (long)((UInt128)mach_absolute_time() * timebase.Numerator / timebase.Denominator);
        }

        return (before + (Stopwatch.GetTimestamp() - before) / 2, mach);
    }

    // MADV_FREE_REUSABLE takes the pages out of the process's footprint; MADV_FREE_REUSE counts them again before the next capture.
    private const int MadvFreeReusable = 7;
    private const int MadvFreeReuse = 8;

    private static void GiveBack(byte* block, long bytes)
    {
        if (OperatingSystem.IsMacOS())
        {
            _ = madvise(block, (nuint)bytes, MadvFreeReusable);
        }
    }

    private static void TakeBack(byte* block, long bytes)
    {
        if (OperatingSystem.IsMacOS())
        {
            _ = madvise(block, (nuint)bytes, MadvFreeReuse);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Timebase
    {
        public uint Numerator;
        public uint Denominator;
    }

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern ulong mach_absolute_time();

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int mach_timebase_info(out Timebase info);

    [DllImport("/usr/lib/libSystem.B.dylib")]
    private static extern int madvise(void* address, nuint length, int advice);
}

/// <summary>
/// Joins what one thread does item by item into records of a few items of one kind (<see cref="FrameTraceKind.Work"/>,
/// <see cref="FrameTraceKind.Queued"/>). A wait in between is a record of its own inside it. One thread; callers test
/// <see cref="FrameTrace.On"/> first.
/// </summary>
public sealed class FrameTraceStretch(FrameTraceKind kind)
{
    // So that a dependency on an item in the middle is off by little.
    internal const int MostItems = 16;

    private int _capture;
    private long _start;
    private long _last;
    private long _first;
    private uint _items;
    private byte _sub;
    private uint _firstJob;
    private uint _lastJob;
    private long _gate;

    /// <summary>The worker begins the item at <paramref name="position"/>, after <paramref name="gate"/> gated ones.</summary>
    public void Begin(byte sub, long position, long gate)
    {
        _gate = gate;
        var continues = _items != 0 && _capture == FrameTrace.Capture;
        if (continues && _sub == sub && _items < MostItems)
        {
            _items++;
            return;
        }

        var now = Stopwatch.GetTimestamp();
        if (continues)
        {
            Emit(now, gate);
        }

        Open(sub, position, now);
    }

    /// <summary>The item being run took this job.</summary>
    public void TookJob(long job)
    {
        // Jobs count from 0; 0 here is none.
        var number = (uint)(job + 1);
        _firstJob = _firstJob == 0 ? number : _firstJob;
        _lastJob = number;
    }

    /// <summary>The worker leaves its items.</summary>
    public void End(long gate)
    {
        if (_items != 0 && _capture == FrameTrace.Capture)
        {
            Emit(Stopwatch.GetTimestamp(), gate);
        }

        _items = 0;
    }

    /// <summary>Ends the stretch inside an item (the capture stops there).</summary>
    internal void Cut() => End(_gate);

    /// <summary>The command stream queued the item at <paramref name="position"/>, with <paramref name="jobs"/> resolutions submitted.</summary>
    public void Queue(long position, long jobs)
    {
        var now = Stopwatch.GetTimestamp();
        if (_items == 0 || _capture != FrameTrace.Capture || position != _first + _items)
        {
            Flush();
            Open(0, position, now);
            _items = 0;
        }

        _items++;
        _last = now;
        _lastJob = (uint)jobs;
        if (_items >= MostItems)
        {
            Flush();
        }
    }

    /// <summary>What was queued so far goes out (the command stream's slice ends or it waits).</summary>
    public void Flush()
    {
        if (_items != 0 && _capture == FrameTrace.Capture)
        {
            FrameTrace.Record(kind, _start, _last, (ulong)_first, (ulong)(_first + _items - 1), _lastJob, _items);
        }

        _items = 0;
    }

    private void Open(byte sub, long position, long now)
    {
        _capture = FrameTrace.Capture;
        _start = now;
        _first = position;
        _items = 1;
        _sub = sub;
        _firstJob = _lastJob = 0;
    }

    private void Emit(long now, long gate) =>
        FrameTrace.Record(kind, _start, now, (ulong)_first, _firstJob | ((ulong)_lastJob << 32), (ulong)gate, _items, _sub);
}
