// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>Why the recorded work had to be played before the caller could go on.</summary>
internal enum MetalDrainCause
{
    /// <summary>A thread is about to wait for the GPU.</summary>
    Wait,

    /// <summary>The ring had no room for the next record.</summary>
    Room,

    /// <summary>The switch changed.</summary>
    Switch,

    /// <summary>Metal's own object was needed at once: a MetalFX scaler, a raw encoder.</summary>
    Object,

    /// <summary>The worker is about to park (playback on the worker only).</summary>
    Idle,

    /// <summary>The host is being disposed.</summary>
    Stop,
}

/// <summary>
/// The calls the GPU worker makes on command buffers and encoders, written down as records and played into Metal later: by
/// the worker itself at each commit, or by a thread of its own (SHARPEMU_METAL_V2_ENCODE_THREAD).
/// </summary>
/// <remarks>
/// It sits below every decision: what is bound, ordered, committed and when is settled before a record is written, and
/// playing one makes exactly the call the worker would have made. One thread writes at a time. Records are published with a
/// release store, a few at a time, and read behind an acquire; whoever plays holds <see cref="_gate"/>, so a drain never waits for a parked
/// thread, it plays what is left itself.
///
/// Metal keeps an object alive from the call that names it. Here that call comes later, so a release made while records are
/// waiting is itself put behind them (<see cref="TryDefer"/>, asked by every release of the backend).
/// </remarks>
internal sealed unsafe partial class MetalEncodeRing
{
    internal const string ThreadName = "SharpEmu Metal v2 encoder";

    /// <summary>Playback by the thread that wrote the records.</summary>
    public const int OnWorker = 1;

    /// <summary>Playback by a thread of its own.</summary>
    public const int OnThread = 2;

    // About half a frame of a heavy scene, and small enough to stay in the cores' shared cache.
    internal const int DefaultCapacity = 2 << 20;

    private const int HeaderBytes = 8;

    // The backlog that is worth waking the player for, and the most it plays before it lets another thread have the gate.
    private const int BatchBytes = 32 << 10;
    private const int Slots = 16;

    // What the writer keeps to itself at most. Published record by record, the line the two sides share went back and forth
    // with each, and the write cost four times as much.
    private const int PublishBytes = 2 << 10;

    // Enough to bridge the gaps between two draws without a wake, which costs the worker more than this costs the player.
    private const int SpinMicroseconds = 30;

    private static readonly TimeSpan StopWait = TimeSpan.FromSeconds(2);

    // One write in this many is timed.
    private const int TimedEvery = 64;

    // Written by one side and read by the other: a line each.
    [StructLayout(LayoutKind.Explicit, Size = 640)]
    private struct Cursors
    {
        [FieldOffset(128)] public long Published;
        [FieldOffset(256)] public long Played;
        [FieldOffset(384)] public int Parked;
        [FieldOffset(512)] public long Written;
    }

    private static readonly object RingsGate = new();
    private static MetalEncodeRing[] _rings = [];
    private static int _nextId;

    // The thread is inside a playback: what it releases there is not named by a record behind it.
    [ThreadStatic] private static bool _playing;

    private readonly int _id;
    private readonly int _capacity;
    private readonly byte* _memory;
    private readonly object _gate = new();
    private Cursors _cursors;

    // The writing side.
    private int _mode;
    private Thread? _writer;
    private long _written;
    private long _published;
    private int _offset;
    private int _room;
    private long _woken;
    private int _bufferSlots;
    private int _encoderSlots;
    private nint _encoderSerial;
    private readonly nint[] _tokens = new nint[Slots];
    private int _untilTimed = TimedEvery;
    private bool _stopped;
    private bool _ended;

    // The playing side.
    private readonly MetalCommandBuffer[] _buffers = new MetalCommandBuffer[Slots];
    private readonly MetalEncoder[] _encoders = new MetalEncoder[Slots];
    private MetalRingOp _playingOp;
    private int _playingSlot;
    private readonly ulong[] _programs = new ulong[Slots];
    private Exception? _failure;
    private readonly Action _reportPlaying;

    // Releases of threads that do not write, each with the position it has to wait for.
    private readonly object _releasesGate = new();
    private readonly List<(nint Handle, long Behind)> _releases = [];
    private int _releaseCount;

    private readonly SemaphoreSlim _wake = new(0);
    private HostHelperThread? _thread;
    private volatile bool _stopping;

    public MetalEncodeRing(int capacity = DefaultCapacity)
    {
        if (!int.IsPow2(capacity) || capacity < 4 * BatchBytes)
        {
            throw new ArgumentOutOfRangeException(nameof(capacity));
        }

        _capacity = capacity;
        _memory = (byte*)NativeMemory.AlignedAlloc((nuint)capacity, 16384);
        _room = capacity;
        _timerTicks = MeasureTimer();
        _reportPlaying = () => Console.Error.WriteLine($"[METAL-V2][ERROR] {DescribePlaying()}");
        lock (RingsGate)
        {
            _id = _nextId++;
            Volatile.Write(ref _rings, [.. _rings, this]);
        }
    }

    /// <summary>Records published and not played yet.</summary>
    internal bool HasUnplayed => Volatile.Read(ref _cursors.Published) != Volatile.Read(ref _cursors.Played);

    /// <summary>For tests: the bytes the writer may still write before it has to look for more.</summary>
    internal int Room => _room;

    /// <summary>For tests: whether the player's thread sleeps.</summary>
    internal bool IsParked => Volatile.Read(ref _cursors.Parked) != 0;

    /// <summary>For tests: held by them, it keeps every thread from playing.</summary>
    internal object PlayGate => _gate;

    /// <summary>For tests: Metal's encoder in a slot, as far as the work has been played.</summary>
    internal nint PlayedEncoder(int slot) => _encoders[slot].Handle;

    /// <summary>For tests: keeps the player from being woken, as if the wake were late for ever.</summary>
    internal bool HoldsWakes { get; set; }

    /// <summary>
    /// Who plays from now on. What was recorded so far is played first, so a caller that then stops recording may encode by
    /// itself. With no recorded command buffer open.
    /// </summary>
    public void SetMode(int mode)
    {
        PublishAll();
        PlayAll(MetalDrainCause.Switch);
        _mode = mode;
        if (mode == OnThread && _thread is null)
        {
            _thread = HostHelperThread.Start(ThreadName, 1024 * 1024, Run);
        }
    }

    // ---- writing ----

    /// <summary>Whether a recorded command buffer was neither committed nor dropped yet.</summary>
    public bool HasOpenBuffers => _bufferSlots != 0;

    /// <summary>A command buffer whose calls are recorded here. It is the caller's to retain, as the real one is.</summary>
    public MetalCommandBuffer Record(MetalCommandBuffer real)
    {
        if (_stopped)
        {
            throw GpuFatal.Fatal("A command buffer was recorded into an encoder ring that has stopped.");
        }

        ThrowIfFailed();
        _writer = Thread.CurrentThread;
        var slot = TakeSlot(ref _bufferSlots, "command buffers");
        var modern = real.Modern is { } managed ? GCHandle.ToIntPtr(GCHandle.Alloc(managed)) : 0;
        // The one it came with is an autorelease pool's, which may be drained before the commit is played.
        _ = real.Retain();
        Write(MetalRingOp.Buffer, slot, 0, new RingBuffer(real.NativeHandle, modern));
        return new MetalCommandBuffer(real, new MetalRecordedBuffer(this, slot, real.IsMetal4));
    }

    private static int TakeSlot(ref int slots, string what)
    {
        var slot = BitOperationsTrailingOnes(slots);
        if (slot >= Slots)
        {
            throw GpuFatal.Fatal($"More than {Slots} {what} are being recorded at once.");
        }

        slots |= 1 << slot;
        return slot;

        static int BitOperationsTrailingOnes(int value) => System.Numerics.BitOperations.TrailingZeroCount(~value);
    }

    /// <summary>The recorded command buffer <paramref name="slot"/> is committed, and played soon.</summary>
    public void Commit(int slot)
    {
        Write(MetalRingOp.Commit, slot, 0, default(RingNone));
        _bufferSlots &= ~(1 << slot);
        PublishAll();
        _woken = _written;
        if (_mode == OnThread)
        {
            Wake();
        }
        else
        {
            PlayTo(_written);
        }
    }

    /// <summary>The recorded command buffer <paramref name="slot"/> will not be committed.</summary>
    public void Drop(int slot)
    {
        if (_stopped)
        {
            return;
        }

        Write(MetalRingOp.Drop, slot, 0, default(RingNone));
        _bufferSlots &= ~(1 << slot);
    }

    /// <summary>Opens an encoder of the command buffer <paramref name="buffer"/>. The value names it in every record of it.</summary>
    public MetalEncoder Open(MetalRingOp op, int buffer, bool modern, nint argument = 0, MetalTimestamps times = default)
    {
        var slot = TakeSlot(ref _encoderSlots, "encoders");
        var token = (++_encoderSerial << 8) | ((nint)slot << 4) | (modern ? (nint)3 : 1);
        _tokens[slot] = token;
        Write(op, slot, 0, new RingOpen(argument, times.Buffer, times.First, buffer));
        return new MetalEncoder(this, token);
    }

    /// <summary>Whether the encoder behind <paramref name="token"/> is one of Metal 4.</summary>
    public static bool IsModern(nint token) => (token & 2) != 0;

    /// <summary>A call on the command buffer in <paramref name="slot"/>.</summary>
    public void OnBuffer<T>(int slot, MetalRingOp op, in T arguments) where T : unmanaged => Write(op, slot, 0, in arguments);

    /// <summary>A call on the encoder <paramref name="token"/> names.</summary>
    public void OnEncoder<T>(nint token, MetalRingOp op, int stage, in T arguments) where T : unmanaged =>
        Write(op, SlotOf(token), stage, in arguments);

    /// <summary>The same, with <paramref name="data"/> copied behind the arguments.</summary>
    public void OnEncoder<T>(nint token, MetalRingOp op, int stage, in T arguments, ReadOnlySpan<byte> data) where T : unmanaged =>
        WriteWith(op, SlotOf(token), stage, in arguments, data);

    private void WriteWith<T>(MetalRingOp op, int slot, int stage, in T arguments, ReadOnlySpan<byte> data) where T : unmanaged
    {
        var fixedBytes = HeaderBytes + Aligned(sizeof(T));
        var size = fixedBytes + Aligned(data.Length);
        var at = Reserve(size);
        *(ulong*)at = Header(op, slot, stage, size);
        Unsafe.WriteUnaligned(at + HeaderBytes, arguments);
        data.CopyTo(new Span<byte>(at + fixedBytes, data.Length));
        Publish(size);
    }

    /// <summary>Resources the encoder is told of, as many records as they take.</summary>
    public void UseResources(nint token, MetalRingOp op, nint* resources, nuint count, nuint usage, nuint stages = 0)
    {
        var most = (nuint)(_capacity / 4 / sizeof(nint));
        for (nuint first = 0; first < count; first += most)
        {
            var part = Math.Min(most, count - first);
            OnEncoder(token, op, 0, new RingUseResources(part, usage, stages), new ReadOnlySpan<byte>(resources + first, (int)part * sizeof(nint)));
        }
    }

    /// <summary>Tiles a sparse texture gains or loses, as many records as they take.</summary>
    public void UpdateTextureMappings(int slot, nint texture, nint heap, ReadOnlySpan<MetalSparseMapping> operations)
    {
        var most = _capacity / 4 / sizeof(MetalSparseMapping);
        while (!operations.IsEmpty)
        {
            var part = operations[..Math.Min(most, operations.Length)];
            WriteWith(MetalRingOp.UpdateTextureMappings, slot, 0, new RingMappings(texture, heap, part.Length), MemoryMarshal.AsBytes(part));
            operations = operations[part.Length..];
        }
    }

    /// <summary>
    /// Sends a residency set one of its own methods in its place among the records, so that the worker never waits for a
    /// commit that is being played, which holds <see cref="MetalResidencySets.Gate"/>. False on a thread that does not
    /// write here, whose caller sends it itself: that is in order only for a set no unplayed record names.
    /// </summary>
    public bool TryChangeSet(nint set, nint selector)
    {
        if (!Writes)
        {
            return false;
        }

        Write(MetalRingOp.ChangeResidencySet, 0, 0, new RingSetChange(set, selector));
        return true;
    }

    /// <summary>The same for a method that takes allocations, as many records as they take.</summary>
    public bool TryAddToSet(nint set, nint selector, ReadOnlySpan<nint> allocations)
    {
        if (!Writes)
        {
            return false;
        }

        var most = _capacity / 4 / sizeof(nint);
        while (!allocations.IsEmpty)
        {
            var part = allocations[..Math.Min(most, allocations.Length)];
            WriteWith(MetalRingOp.AddToResidencySet, 0, 0, new RingSetAdd(set, selector, part.Length), MemoryMarshal.AsBytes(part));
            allocations = allocations[part.Length..];
        }

        return true;
    }

    private bool Writes => _writer == Thread.CurrentThread && !_stopped && !_playing;

    /// <summary>The encoder <paramref name="token"/> names ends; the value names nothing any more.</summary>
    public void End(nint token)
    {
        var slot = SlotOf(token);
        Write(MetalRingOp.EndEncoding, slot, 0, default(RingNone));
        _tokens[slot] = 0;
        _encoderSlots &= ~(1 << slot);
    }

    /// <summary>The program the encoder's records behind this one belong to, for a report of what failed.</summary>
    public void NameProgram(nint token, ulong hash) => Write(MetalRingOp.Program, SlotOf(token), 0, new RingValue((nuint)hash));

    /// <summary>Has everything recorded so far encoded, for a writer about to do something else to the same objects.</summary>
    public void Settle()
    {
        PublishAll();
        PlayAll(MetalDrainCause.Object);
    }

    /// <summary>
    /// Metal's own encoder behind <paramref name="token"/>, with everything recorded so far encoded into it. What the caller
    /// then does with it is in order with the records before and after.
    /// </summary>
    public nint Settled(nint token)
    {
        var slot = SlotOf(token);
        Settle();
        return _encoders[slot].Handle;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int SlotOf(nint token)
    {
        var slot = (int)(token >> 4) & (Slots - 1);
        return _tokens[slot] == token ? slot : throw Ended();
    }

    private static Exception Ended() => GpuFatal.Fatal("An encoder was used after it ended.");

    private static int Aligned(int bytes) => (bytes + 7) & ~7;

    private static ulong Header(MetalRingOp op, int slot, int stage, int size) =>
        (ulong)op | ((ulong)(uint)slot << 8) | ((ulong)(uint)stage << 16) | ((ulong)(uint)size << 32);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Write<T>(MetalRingOp op, int slot, int stage, in T arguments) where T : unmanaged
    {
        if (--_untilTimed == 0)
        {
            WriteTimed(op, slot, stage, in arguments);
            return;
        }

        WriteNow(op, slot, stage, in arguments);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void WriteNow<T>(MetalRingOp op, int slot, int stage, in T arguments) where T : unmanaged
    {
        var size = HeaderBytes + Aligned(sizeof(T));
        var at = Reserve(size);
        *(ulong*)at = Header(op, slot, stage, size);
        Unsafe.WriteUnaligned(at + HeaderBytes, arguments);
        Publish(size);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void WriteTimed<T>(MetalRingOp op, int slot, int stage, in T arguments) where T : unmanaged
    {
        _untilTimed = TimedEvery;
        // One that played records or woke the player says nothing about a write: those have counters of their own.
        var besides = _playedByWriter + Volatile.Read(ref _wakes);
        var started = Stopwatch.GetTimestamp();
        WriteNow(op, slot, stage, in arguments);
        var ticks = Stopwatch.GetTimestamp() - started;
        if (_playedByWriter + Volatile.Read(ref _wakes) == besides)
        {
            _timedTicks += ticks;
            _timedWrites++;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private byte* Reserve(int size)
    {
        if (size > _room)
        {
            MakeRoom(size);
        }

        return _memory + _offset;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Account(int size)
    {
        _written += size;
        _offset += size;
        _room -= size;
        _records++;
        Volatile.Write(ref _cursors.Written, _written);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Publish(int size)
    {
        Account(size);
        if (_written - _published >= PublishBytes)
        {
            Hand();
        }
    }

    // The writer's: everything it wrote may be played.
    private void PublishAll()
    {
        if (_published != _written)
        {
            _published = _written;
            Volatile.Write(ref _cursors.Published, _written);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void Hand()
    {
        PublishAll();
        if (_written - _woken < BatchBytes)
        {
            return;
        }

        // Enough is waiting to be worth playing.
        _woken = _written;
        if (_mode == OnThread)
        {
            Wake();
        }
        else
        {
            PlayTo(_written);
        }
    }

    // Finds size bytes in one piece at the write position, skipping the ring's end where they do not fit before it.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void MakeRoom(int size)
    {
        if (_stopped)
        {
            throw GpuFatal.Fatal("GPU work was recorded into an encoder ring that has stopped.");
        }

        if (size > _capacity / 2)
        {
            throw GpuFatal.Fatal($"A record of {size} bytes does not fit the encoder ring of {_capacity}.");
        }

        PublishAll();
        var tail = _capacity - _offset;
        var needed = tail < size ? tail + size : size;
        if (_written + needed - Volatile.Read(ref _cursors.Played) > _capacity)
        {
            CountDrain(MetalDrainCause.Room);
            PlayTo(_written + needed - _capacity);
        }

        if (tail < size)
        {
            if (tail != 0)
            {
                *(ulong*)(_memory + _offset) = Header(MetalRingOp.Skip, 0, 0, tail);
                _written += tail;
                Volatile.Write(ref _cursors.Written, _written);
                PublishAll();
            }

            _offset = 0;
        }

        _room = (int)Math.Min(_capacity - _offset, _capacity - (_written - Volatile.Read(ref _cursors.Played)));
    }

    // ---- releases ----

    /// <summary>
    /// Whether a release of <paramref name="handle"/>, made on any thread, was taken over because records that may name it
    /// have not been played: it is made once they have.
    /// </summary>
    public static bool TryDefer(nint handle)
    {
        var rings = Volatile.Read(ref _rings);
        return rings.Length != 0 && handle != 0 && !_playing && TryDefer(handle, rings, after: -1);
    }

    private static bool TryDefer(nint handle, MetalEncodeRing[] rings, int after)
    {
        foreach (var ring in rings)
        {
            if (ring._id > after && ring.Defer(handle, own: after < 0))
            {
                return true;
            }
        }

        return false;
    }

    private bool Defer(nint handle, bool own)
    {
        if (Volatile.Read(ref _failure) is not null)
        {
            // Nothing plays any more.
            return false;
        }

        if (own && _writer == Thread.CurrentThread && !_stopped)
        {
            if (_written == Volatile.Read(ref _cursors.Played))
            {
                return false;
            }

            if (TryWriteRelease(handle))
            {
                _releasesInOrder++;
                return true;
            }
        }

        // The record that names the object was written before the object came to this thread.
        var behind = Volatile.Read(ref _cursors.Written);
        if (behind == Volatile.Read(ref _cursors.Played))
        {
            return false;
        }

        lock (_releasesGate)
        {
            _releases.Add((handle, behind));
            Volatile.Write(ref _releaseCount, _releases.Count);
        }

        Interlocked.Increment(ref _releasesElsewhere);
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _cursors.Played) >= behind)
        {
            // Played meanwhile, and the player may have looked at the list before this was in it.
            ReleasePlayed();
        }
        else if (_mode == OnThread)
        {
            Wake();
        }

        return true;
    }

    // A release may be made under any lock, and whoever plays takes locks of its own: this one never plays to make room, and
    // leaves handing the backlog over to the next call that is no release. False without room.
    private bool TryWriteRelease(nint handle)
    {
        var size = HeaderBytes + sizeof(RingObject);
        if (size > _room)
        {
            return false;
        }

        var at = _memory + _offset;
        *(ulong*)at = Header(MetalRingOp.Release, 0, 0, size);
        Unsafe.WriteUnaligned(at + HeaderBytes, new RingObject(handle));
        Account(size);
        return true;
    }

    private void ReleasePlayed()
    {
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _releaseCount) == 0)
        {
            return;
        }

        List<nint>? due = null;
        lock (_releasesGate)
        {
            var played = Volatile.Read(ref _cursors.Played);
            var kept = 0;
            for (var index = 0; index < _releases.Count; index++)
            {
                if (_releases[index].Behind <= played)
                {
                    (due ??= []).Add(_releases[index].Handle);
                }
                else
                {
                    _releases[kept++] = _releases[index];
                }
            }

            _releases.RemoveRange(kept, _releases.Count - kept);
            Volatile.Write(ref _releaseCount, kept);
        }

        foreach (var handle in due ?? [])
        {
            ReleaseBehind(handle);
        }
    }

    // This ring is done with the object. Another host's may still name it.
    private void ReleaseBehind(nint handle)
    {
        if (!TryDefer(handle, Volatile.Read(ref _rings), _id))
        {
            MetalNative.ReleaseNow(handle);
        }
    }

    // ---- playing ----

    /// <summary>Plays everything recorded before the call, on the calling thread as far as the player has not.</summary>
    public void PlayAll(MetalDrainCause cause)
    {
        // A completion reported from inside a commit runs on the thread that plays it.
        if (_playing)
        {
            return;
        }

        // Another thread waits for what was committed, and that is published.
        if (_writer == Thread.CurrentThread)
        {
            PublishAll();
        }

        var target = Volatile.Read(ref _cursors.Published);
        ThrowIfFailed();
        if (Volatile.Read(ref _cursors.Played) < target)
        {
            CountDrain(cause);
            PlayTo(target);
        }
    }

    /// <summary>The worker is about to park: nothing recorded stays behind until it has more.</summary>
    public void BeforePark()
    {
        PublishAll();
        if (!HasUnplayed)
        {
            return;
        }

        if (_mode == OnThread)
        {
            Wake();
        }
        else
        {
            PlayAll(MetalDrainCause.Idle);
        }
    }

    private void PlayTo(long target)
    {
        if (_writer == Thread.CurrentThread)
        {
            _playedByWriter++;
        }

        while (Volatile.Read(ref _cursors.Played) < target)
        {
            lock (_gate)
            {
                Play(target);
            }
        }

        ReleasePlayed();
    }

    // With the gate held.
    private void Play(long target)
    {
        ThrowIfFailed();
        var at = _cursors.Played;
        if (at >= target)
        {
            return;
        }

        var started = Stopwatch.GetTimestamp();
        using var work = GpuFatal.EnterWork(_reportPlaying);
        _playing = true;
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var told = at;
            while (at < target)
            {
                var record = _memory + (int)(at & (_capacity - 1));
                var header = *(ulong*)record;
                PlayRecord(record + HeaderBytes, header);
                at += (long)(header >> 32);
                if (at - told >= BatchBytes / 8)
                {
                    told = at;
                    Volatile.Write(ref _cursors.Played, at);
                }
            }

            Volatile.Write(ref _cursors.Played, at);
        }
        catch (Exception exception)
        {
            // GpuFatal ends the process. Where it does not (tests), whoever uses the ring next fails with this.
            var message = $"{DescribePlaying()} {exception.Message}";
            _failure = new GpuFatalException(message, exception);
            if (exception is not GpuFatalException)
            {
                throw GpuFatal.Fatal(message, exception);
            }

            throw;
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
            _playing = false;
            var ticks = Stopwatch.GetTimestamp() - started;
            if (_thread is { IsCurrentThread: true })
            {
                Interlocked.Add(ref _playTicks, ticks);
            }
            else
            {
                Interlocked.Add(ref _playTicksElsewhere, ticks);
            }
        }
    }

    private string DescribePlaying() => string.Create(CultureInfo.InvariantCulture,
        $"Recorded GPU work failed as it was played into Metal: call={_playingOp} program=0x{(_playingOp >= MetalRingOp.SetBuffer ? _programs[_playingSlot] : 0):X16} thread={Thread.CurrentThread.Name}.");

    private void ThrowIfFailed()
    {
        if (Volatile.Read(ref _failure) is { } failure)
        {
            throw new GpuFatalException(failure.Message, failure);
        }
    }

    private void Wake()
    {
        if (!HoldsWakes && Interlocked.CompareExchange(ref _cursors.Parked, 0, 1) == 1)
        {
            var started = Stopwatch.GetTimestamp();
            _wake.Release();
            Interlocked.Add(ref _wakeTicks, Stopwatch.GetTimestamp() - started);
            Interlocked.Increment(ref _wakes);
        }
    }

    private void Run()
    {
        using var frameThread = HostFrameThreads.Enter(ThreadName);
        while (true)
        {
            if (Volatile.Read(ref _failure) is null)
            {
                PlayAhead();
                if (SpinForWork())
                {
                    continue;
                }
            }

            // Parked before the last look, so that whoever publishes behind it sees it.
            Interlocked.Exchange(ref _cursors.Parked, 1);
            var workLeft = HasUnplayed && !HoldsWakes && Volatile.Read(ref _failure) is null;
            if (!workLeft && !_stopping)
            {
                _wake.Wait();
            }
            else if (Interlocked.Exchange(ref _cursors.Parked, 0) == 0)
            {
                // Woken in between: the wake is taken here.
                _wake.Wait();
            }

            if (_stopping && (!HasUnplayed || Volatile.Read(ref _failure) is not null))
            {
                return;
            }
        }
    }

    // Plays what there is, a batch at a time: a thread that drains gets the gate between two.
    private void PlayAhead()
    {
        try
        {
            while (true)
            {
                var played = Volatile.Read(ref _cursors.Played);
                var published = Volatile.Read(ref _cursors.Published);
                if (played == published)
                {
                    break;
                }

                // Up to a record's start: the published position is one, a batch's end need not be.
                lock (_gate)
                {
                    Play(Math.Min(published, _cursors.Played + BatchBytes));
                }
            }

            ReleasePlayed();
        }
        catch (Exception)
        {
            // Kept in _failure for the thread that records, which has to end with it.
        }
    }

    private bool SpinForWork()
    {
        var until = Stopwatch.GetTimestamp() + (Stopwatch.Frequency * SpinMicroseconds / 1_000_000);
        do
        {
            // Far enough apart that the writer keeps the line it publishes in.
            Thread.SpinWait(64);
            if (HasUnplayed && !HoldsWakes)
            {
                return true;
            }
        }
        while (Stopwatch.GetTimestamp() < until && !_stopping);

        return false;
    }

    /// <summary>
    /// Plays what is left and ends the thread; whether it ended. Nothing may be recorded afterwards, and releases are made
    /// at once again. Every wait in it is bounded, then reported: a player stuck inside Metal keeps the ring's memory and
    /// whatever its records name, and the caller goes on.
    /// </summary>
    public bool Stop()
    {
        if (_stopped)
        {
            return _ended;
        }

        PublishAll();
        var played = false;
        var locked = false;
        try
        {
            Monitor.TryEnter(_gate, StopWait, ref locked);
            if (locked)
            {
                if (HasUnplayed)
                {
                    CountDrain(MetalDrainCause.Stop);
                    Play(Volatile.Read(ref _cursors.Published));
                }

                played = true;
            }
            else
            {
                Console.Error.WriteLine($"[METAL-V2][WARN] The encoder ring stops with a playback that does not return. {DescribePlaying()}");
            }
        }
        catch (GpuFatalException exception)
        {
            // Nothing plays any more.
            played = true;
            Console.Error.WriteLine($"[METAL-V2][ERROR] The encoder ring stopped with work it could not play: {exception.Message}");
        }
        finally
        {
            if (locked)
            {
                Monitor.Exit(_gate);
            }
        }

        _stopped = true;
        _room = 0;
        HoldsWakes = false;
        _stopping = true;
        Wake();

        _ended = (_thread?.JoinOrReport(StopWait) ?? true) && played;
        ReleasePlayed();
        if (played)
        {
            lock (RingsGate)
            {
                Volatile.Write(ref _rings, _rings.Where(ring => ring != this).ToArray());
            }
        }

        if (_ended)
        {
            NativeMemory.AlignedFree(_memory);
            _wake.Dispose();
        }

        return _ended;
    }

    // ---- counters ----

    private readonly double _timerTicks;
    private long _records;
    private long _timedTicks;
    private long _timedWrites;
    private long _releasesInOrder;
    private long _releasesElsewhere;
    private long _wakes;
    private long _wakeTicks;
    private long _playedByWriter;
    private long _playTicks;
    private long _playTicksElsewhere;
    private readonly long[] _drains = new long[Enum.GetValues<MetalDrainCause>().Length];
    private static readonly string[] DrainNames =
        Enum.GetNames<MetalDrainCause>().Select(static name => name.ToLowerInvariant()).ToArray();

    private void CountDrain(MetalDrainCause cause) => Interlocked.Increment(ref _drains[(int)cause]);

    internal long Drains(MetalDrainCause cause) => Interlocked.Read(ref _drains[(int)cause]);

    // What two looks at the clock cost by themselves.
    private static double MeasureTimer()
    {
        const int Rounds = 2000;
        var total = 0L;
        for (var round = 0; round < Rounds; round++)
        {
            var started = Stopwatch.GetTimestamp();
            total += Stopwatch.GetTimestamp() - started;
        }

        return total / (double)Rounds;
    }

    /// <summary>What was recorded and played since the start, times in milliseconds. <c>WriteMs</c> is scaled up from timed samples.</summary>
    internal readonly record struct Totals(
        long Records, long Bytes, double WriteMs, double PlayMs, double PlayElsewhereMs, double WakeMs, long Wakes, long ReleasesInOrder, long ReleasesElsewhere);

    internal Totals Counters
    {
        get
        {
            var ms = 1000.0 / Stopwatch.Frequency;
            var perWrite = _timedWrites == 0 ? 0 : Math.Max(0, (_timedTicks / (double)_timedWrites) - _timerTicks);
            return new Totals(
                _records, _written, perWrite * _records * ms, Interlocked.Read(ref _playTicks) * ms,
                Interlocked.Read(ref _playTicksElsewhere) * ms, Interlocked.Read(ref _wakeTicks) * ms, Interlocked.Read(ref _wakes), _releasesInOrder,
                Interlocked.Read(ref _releasesElsewhere));
        }
    }

    private Totals _reported;
    private readonly long[] _reportedDrains = new long[Enum.GetValues<MetalDrainCause>().Length];

    /// <summary>
    /// The PERF line's view of the window, a frame where it says so. play_ms is the player thread's, worker_play_ms what the
    /// other threads played themselves (all of it with playback on the worker).
    /// </summary>
    public string DescribeWindow(int mode, long frames)
    {
        var now = Counters;
        var per = 1.0 / Math.Max(frames, 1);
        var drains = string.Join(',', DrainNames.Select((name, index) =>
        {
            var total = Interlocked.Read(ref _drains[index]);
            var text = $"{name}:{total - _reportedDrains[index]}";
            _reportedDrains[index] = total;
            return text;
        }));
        var line = string.Create(CultureInfo.InvariantCulture,
            $"encode_ring=[mode={mode} frames={frames} records_frame={(now.Records - _reported.Records) * per:F0} " +
            $"kb_frame={(now.Bytes - _reported.Bytes) * per / 1024:F0} write_ms_frame={(now.WriteMs - _reported.WriteMs) * per:F2} " +
            $"play_ms_frame={(now.PlayMs - _reported.PlayMs) * per:F2} " +
            $"worker_play_ms_frame={(now.PlayElsewhereMs - _reported.PlayElsewhereMs) * per:F2} " +
            $"wake_ms_frame={(now.WakeMs - _reported.WakeMs) * per:F2} wakes={now.Wakes - _reported.Wakes} " +
            $"{MetalResidencySets.TakeWaits()} " +
            $"releases={now.ReleasesInOrder - _reported.ReleasesInOrder}+{now.ReleasesElsewhere - _reported.ReleasesElsewhere} drains={drains}]");
        _reported = now;
        return line;
    }
}

/// <summary>What a recorded <see cref="MetalCommandBuffer"/> carries beside the real one.</summary>
internal sealed class MetalRecordedBuffer(MetalEncodeRing ring, int slot, bool modern)
{
    private bool _done;
    private int _references;

    public MetalEncodeRing Ring => ring;

    public bool IsMetal4 => modern;

    /// <summary>The slot its records name.</summary>
    public int Slot => !_done
        ? slot
        : throw GpuFatal.Fatal("A command buffer was recorded into after its commit.");

    public void Commit()
    {
        ring.Commit(Slot);
        _done = true;
    }

    public void Retained() => Interlocked.Increment(ref _references);

    /// <summary>An owner lets go of the buffer: one that was never committed will not be once the last one has.</summary>
    public void Released()
    {
        if (Interlocked.Decrement(ref _references) <= 0 && !_done)
        {
            _done = true;
            ring.Drop(slot);
        }
    }
}
