// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
using SharpEmu.HLE.Host;

namespace SharpEmu.HLE.FileSystem.Pkg;

// Byte ranges of package files, kept in one folder across sessions, up to a size limit.
//
// The folder holds a lock file (one process at a time) and numbered segments. A segment is a data file, to which ranges are
// appended one after another, and an index file of fixed-size entries, one appended after the data of each range. Nothing is
// rewritten, but for one byte of a range that turned out to be wrong: when the limit is reached the segment unused for the
// longest goes as a whole.
//
// Nothing is synced to the drive, so a crash can leave an entry whose bytes never arrived, or half an entry. That is found,
// not prevented: every index entry carries a checksum of itself, checked when the folder is opened, and one of its bytes,
// checked at every read. The latter also covers the package and the offset, so bytes can never answer for others. What fails
// is dropped and read from the package again.
//
// Reads run on the caller's thread. Writes are copied to a bounded queue for one background thread, and dropped when it is
// full: the cache never makes a game's read wait for the cache's drive.
internal sealed class PackageBlockStore : IDisposable
{
    internal sealed record Options
    {
        public required string Directory { get; init; }

        // Of all data and index files together.
        public required long CapBytes { get; init; }

        // Both files of a segment together: the next range past this starts another one. At most half of the cap.
        public required long SegmentBytes { get; init; }

        public long QueueBytes { get; init; } = 32L << 20;

        // With less than this free on the folder's volume nothing more is stored.
        public long MinimumFreeBytes { get; init; } = DefaultMinimumFreeBytes;

        public Func<string, long> FreeBytes { get; init; } = HostVolumes.FreeBytes;

        public TimeSpan ReportInterval { get; init; } = TimeSpan.FromSeconds(10);

        public Action<string> Log { get; init; } = Console.Error.WriteLine;
    }

    internal readonly record struct Counters(
        long Hits, long Misses, long HitBytes, long StoredBytes, long DroppedWrites, long EvictedBytes, long BadChecksums,
        long WrongRanges)
    {
        public static Counters operator -(Counters left, Counters right) => new(
            left.Hits - right.Hits, left.Misses - right.Misses, left.HitBytes - right.HitBytes, left.StoredBytes - right.StoredBytes,
            left.DroppedWrites - right.DroppedWrites, left.EvictedBytes - right.EvictedBytes, left.BadChecksums - right.BadChecksums,
            left.WrongRanges - right.WrongRanges);
    }

    public const long DefaultMinimumFreeBytes = 40L << 30;

    // The longest range of one entry, and so how far back an entry that covers an offset can begin.
    public const int MaxLength = 1 << BucketBits;

    // Package id (16 bytes), offset (8), checksum of the bytes (8), position in the data file (4), length (4), and the checksum
    // of all that with the segment's number (8).
    public const int IndexEntryBytes = 48;

    private const int BucketBits = 18;
    private const int ChunkBits = 14;
    private const int None = -1;
    private const long FreeCheckBytes = 64L << 20;
    private const int LongRead = 1 << 20;
    // Part of every index checksum: another number makes the entries of an older format invalid, which removes their files.
    private const long FormatSeed = 1;
    private const string LockName = "lock";
    private const string DataExtension = ".seg";
    private const string IndexExtension = ".idx";
    private const string Prefix = "[PKG][CACHE]";
    private static readonly TimeSpan CloseLimit = TimeSpan.FromSeconds(2);

    // A stored range. Next links the entries of one bucket, or the free ones.
    private struct Entry
    {
        public long Offset;
        public ulong Checksum;
        public int Segment;
        public int Position;
        public int Length;
        public int Package;
        public int Next;
    }

    private sealed class Segment(int number, SafeFileHandle data)
    {
        public int Number { get; } = number;

        public SafeFileHandle Data { get; } = data;

        // Written by the writer under the store's lock.
        public long DataBytes { get; set; }

        public long IndexBytes { get; set; }

        public List<int> Entries { get; } = [];

        public bool HasRoom(int length, long limit) => DataBytes + IndexBytes + length + IndexEntryBytes <= limit;

        // Under the store's lock: when it was last read or written, on the store's clock, and whether its files know.
        public long LastUse { get; set; }

        public bool Touched { get; set; }
    }

    // Without a buffer: the range is to be dropped.
    private readonly record struct Pending(int Package, long Offset, byte[]? Buffer, int Length);

    private readonly Options _options;
    private readonly FileStream _lock;
    private readonly HostHelperThread _writer;

    // Guards everything down to _total. Held for a few memory accesses by readers, never over a file access.
    private readonly object _gate = new();
    private readonly List<UInt128> _packages = [];
    private readonly Dictionary<int, Segment> _segments = [];
    // First entry of each 256 KiB of each package's offsets, by the start of the entry.
    private readonly Dictionary<long, int> _buckets = [];
    private readonly List<Entry[]> _entries = [];
    private int _entryCount;
    private int _freeEntry = None;
    private long _clock;
    private long _total;

    private readonly object _queueGate = new();
    private readonly Queue<Pending> _queue = new();
    private long _queuedBytes;
    private bool _writing;
    private bool _closing;
    private long _closeDeadline;

    // The writer's own.
    private Segment? _active;
    private SafeFileHandle? _activeIndex;
    private int _lastNumber;
    private long _bytesSinceFreeCheck = FreeCheckBytes;
    private Counters _reported;
    private readonly byte[] _indexEntry = new byte[IndexEntryBytes];

    private volatile bool _stopped;
    private bool _disposed;
    private int _badReported;
    private long _hits, _misses, _hitBytes, _storedBytes, _dropped, _evictedBytes, _bad, _wrong;

    private PackageBlockStore(Options options, FileStream lockFile)
    {
        _options = options;
        _lock = lockFile;
        try
        {
            Load();
        }
        catch
        {
            CloseFiles();
            throw;
        }

        _writer = HostHelperThread.Start("SharpEmu package cache", 256 << 10, Write, qos: null);
    }

    // Opens or creates the folder. Null, with a line in the log, when another process (or another store of this one) has it or
    // the folder cannot be used.
    public static PackageBlockStore? TryOpen(Options options)
    {
        if (options.SegmentBytes < MaxLength + IndexEntryBytes || options.SegmentBytes > int.MaxValue || options.CapBytes < 2 * options.SegmentBytes)
        {
            throw new ArgumentException($"Segments of {options.SegmentBytes} bytes do not fit a cache of {options.CapBytes}.", nameof(options));
        }

        FileStream? lockFile = null;
        try
        {
            Directory.CreateDirectory(options.Directory);
            var lockPath = Path.Combine(options.Directory, LockName);
            try
            {
                lockFile = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
            }
            catch (IOException exception) when (File.Exists(lockPath))
            {
                options.Log($"{Prefix}[WARN] {options.Directory} is in use by another process: this session runs without the package cache ({exception.Message})");
                return null;
            }

            return new PackageBlockStore(options, lockFile);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            lockFile?.Dispose();
            options.Log($"{Prefix}[WARN] {options.Directory} cannot be used: this session runs without the package cache ({exception.Message})");
            return null;
        }
    }

    public Counters Totals => new(
        Interlocked.Read(ref _hits), Interlocked.Read(ref _misses), Interlocked.Read(ref _hitBytes), Interlocked.Read(ref _storedBytes),
        Interlocked.Read(ref _dropped), Interlocked.Read(ref _evictedBytes), Interlocked.Read(ref _bad),
        Interlocked.Read(ref _wrong));

    // Bytes of all data and index files.
    public long TotalBytes
    {
        get
        {
            lock (_gate)
            {
                return _total;
            }
        }
    }

    // The number Read and Store know the package by.
    public int Package(UInt128 identity)
    {
        lock (_gate)
        {
            return Intern(identity);
        }
    }

    // Copies stored bytes of the package from offset on into destination, and returns how many: less than asked for, or 0,
    // where the next byte is not stored.
    public int Read(int package, long offset, Span<byte> destination)
    {
        var done = 0;
        while (done < destination.Length)
        {
            Entry entry;
            Segment segment;
            UInt128 identity;
            int id;
            lock (_gate)
            {
                id = Find(package, offset + done, destination.Length - done);
                if (id == None)
                {
                    break;
                }

                entry = At(id);
                segment = _segments[entry.Segment];
                segment.LastUse = ++_clock;
                segment.Touched = true;
                identity = _packages[package];
            }

            var read = ReadEntry(entry, segment, identity, offset + done, destination[done..]);
            if (read == 0)
            {
                // The next round finds another entry of these bytes, or none.
                DropBad(id, entry, segment);
                continue;
            }

            done += read;
        }

        if (done == destination.Length)
        {
            Interlocked.Increment(ref _hits);
        }
        else
        {
            Interlocked.Increment(ref _misses);
        }

        Interlocked.Add(ref _hitBytes, done);
        return done;
    }

    // Queues bytes just read from the package. They are copied; the call never waits for a file, but for a long read: that is a
    // table read while the package is opened, longer than the queue, and it took the package's drive longer than it waits here.
    public void Store(int package, long offset, ReadOnlySpan<byte> bytes)
    {
        var waits = bytes.Length >= LongRead;
        for (var done = 0; done < bytes.Length; done += MaxLength)
        {
            var part = bytes.Slice(done, Math.Min(MaxLength, bytes.Length - done));
            var taken = false;
            if (!_stopped)
            {
                // The room is taken before the copy, so the copy runs outside the lock.
                lock (_queueGate)
                {
                    while (waits && !_closing && !_stopped && _queuedBytes + part.Length > _options.QueueBytes && _queuedBytes > 0)
                    {
                        Monitor.Wait(_queueGate);
                    }

                    taken = !_closing && _queuedBytes + part.Length <= _options.QueueBytes;
                    _queuedBytes += taken ? part.Length : 0;
                }
            }

            if (!taken)
            {
                Interlocked.Increment(ref _dropped);
                continue;
            }

            var buffer = ArrayPool<byte>.Shared.Rent(part.Length);
            part.CopyTo(buffer);
            lock (_queueGate)
            {
                _queue.Enqueue(new Pending(package, offset + done, buffer, part.Length));
                Monitor.PulseAll(_queueGate);
            }
        }
    }

    // Queues the removal of every range that holds one of the bytes, in turn with the writes: what was stored of them before the
    // call goes, what is stored after it stays.
    public void Drop(int package, long offset, int length)
    {
        lock (_queueGate)
        {
            if (!_closing)
            {
                _queue.Enqueue(new Pending(package, offset, null, length));
                Monitor.PulseAll(_queueGate);
            }
        }
    }

    // For tests: returns once everything queued has been stored or dropped.
    internal void Flush()
    {
        lock (_queueGate)
        {
            while (_queue.Count > 0 || _queuedBytes > 0 || _writing)
            {
                Monitor.Wait(_queueGate);
            }
        }
    }

    public void Dispose()
    {
        lock (_queueGate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _closing = true;
            _closeDeadline = Stopwatch.GetTimestamp() + (long)(CloseLimit.TotalSeconds * Stopwatch.Frequency);
            Monitor.PulseAll(_queueGate);
        }

        if (_writer.JoinOrReport(CloseLimit * 5))
        {
            CloseFiles();
        }
    }

    private void CloseFiles()
    {
        lock (_gate)
        {
            foreach (var segment in _segments.Values)
            {
                segment.Data.Dispose();
            }

            // A reader that is still on its way finds nothing, rather than a file it cannot read.
            _segments.Clear();
            _buckets.Clear();
        }

        _activeIndex?.Dispose();
        _lock.Dispose();
    }

    // --- Reading ---

    // The bytes of the entry from offset on, as many as fit, or 0 when they cannot be read or are not what was stored.
    private static int ReadEntry(in Entry entry, Segment segment, UInt128 identity, long offset, Span<byte> destination)
    {
        var skip = (int)(offset - entry.Offset);
        var count = Math.Min(entry.Length - skip, destination.Length);
        if (count == entry.Length)
        {
            return Load(entry, segment, identity, destination[..count]) ? count : 0;
        }

        // The checksum is of the whole entry.
        var buffer = ArrayPool<byte>.Shared.Rent(entry.Length);
        try
        {
            var bytes = buffer.AsSpan(0, entry.Length);
            if (!Load(entry, segment, identity, bytes))
            {
                return 0;
            }

            bytes.Slice(skip, count).CopyTo(destination);
            return count;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static bool Load(in Entry entry, Segment segment, UInt128 identity, Span<byte> bytes)
    {
        try
        {
            for (var done = 0; done < bytes.Length;)
            {
                var read = RandomAccess.Read(segment.Data, bytes[done..], entry.Position + done);
                if (read == 0)
                {
                    return false;
                }

                done += read;
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
            return false;
        }

        return DataChecksum(identity, entry.Offset, bytes) == entry.Checksum;
    }

    private void DropBad(int id, in Entry entry, Segment segment)
    {
        lock (_gate)
        {
            // Not when the segment was removed meanwhile, or another reader dropped the entry: its number may be another's now.
            if (!_segments.TryGetValue(entry.Segment, out var current) || current != segment ||
                At(id).Segment != entry.Segment || At(id).Position != entry.Position || At(id).Length != entry.Length)
            {
                return;
            }

            Unlink(id);
            segment.Entries.Remove(id);
        }

        Interlocked.Increment(ref _bad);
        if (Interlocked.Exchange(ref _badReported, 1) == 0)
        {
            _options.Log(string.Create(CultureInfo.InvariantCulture,
                $"{Prefix}[WARN] {entry.Length} bytes at {entry.Position} of {DataPath(entry.Segment)} are damaged: dropped, and read from the package again. Later ones are only counted (bad_checksums)."));
        }
    }

    // --- The index in memory, under _gate ---

    private int Intern(UInt128 identity)
    {
        var index = _packages.IndexOf(identity);
        if (index < 0)
        {
            index = _packages.Count;
            _packages.Add(identity);
        }

        return index;
    }

    private ref Entry At(int id) => ref _entries[id >> ChunkBits][id & ((1 << ChunkBits) - 1)];

    private static long BucketKey(int package, long bucket) => ((long)package << 46) | bucket;

    // The entry that holds the byte at offset and the most of the length after it; of several, the shortest.
    private int Find(int package, long offset, int length)
    {
        var best = None;
        var bestCount = 0L;
        var bestLength = 0;
        var bucket = offset >> BucketBits;
        for (var key = bucket; key >= Math.Max(bucket - 1, 0); key--)
        {
            if (!_buckets.TryGetValue(BucketKey(package, key), out var id))
            {
                continue;
            }

            for (; id != None; id = At(id).Next)
            {
                ref var entry = ref At(id);
                if (entry.Offset > offset || entry.Offset + entry.Length <= offset)
                {
                    continue;
                }

                var count = Math.Min(entry.Offset + entry.Length - offset, length);
                if (count > bestCount || (count == bestCount && entry.Length < bestLength))
                {
                    (best, bestCount, bestLength) = (id, count, entry.Length);
                }
            }
        }

        return best;
    }

    private void Link(Entry entry)
    {
        int id;
        if (_freeEntry != None)
        {
            id = _freeEntry;
            _freeEntry = At(id).Next;
        }
        else
        {
            id = _entryCount++;
            if (id >> ChunkBits == _entries.Count)
            {
                _entries.Add(new Entry[1 << ChunkBits]);
            }
        }

        ref var first = ref CollectionsMarshal.GetValueRefOrAddDefault(
            _buckets, BucketKey(entry.Package, entry.Offset >> BucketBits), out var exists);
        entry.Next = exists ? first : None;
        first = id;
        At(id) = entry;
        _segments[entry.Segment].Entries.Add(id);
    }

    // Takes the entry out of its bucket and frees it. The caller takes it out of its segment.
    private void Unlink(int id)
    {
        ref var entry = ref At(id);
        var key = BucketKey(entry.Package, entry.Offset >> BucketBits);
        ref var link = ref CollectionsMarshal.GetValueRefOrNullRef(_buckets, key);
        while (link != id)
        {
            link = ref At(link).Next;
        }

        link = entry.Next;
        if (_buckets[key] == None)
        {
            _buckets.Remove(key);
        }

        entry = new Entry { Segment = None, Next = _freeEntry };
        _freeEntry = id;
    }

    // --- Writing: the background thread ---

    private void Write()
    {
        var interval = (long)(_options.ReportInterval.TotalSeconds * Stopwatch.Frequency);
        var nextReport = Stopwatch.GetTimestamp() + interval;
        while (true)
        {
            Pending pending = default;
            bool closed;
            lock (_queueGate)
            {
                while (_queue.Count == 0 && !_closing)
                {
                    var wait = Stopwatch.GetElapsedTime(Stopwatch.GetTimestamp(), nextReport);
                    if (wait <= TimeSpan.Zero)
                    {
                        break;
                    }

                    Monitor.Wait(_queueGate, wait + TimeSpan.FromMilliseconds(1));
                }

                _writing = _queue.TryDequeue(out pending);
                closed = _closing && !_writing;
            }

            if (_writing)
            {
                var late = _closing && Stopwatch.GetTimestamp() > _closeDeadline;
                if (pending.Buffer is null)
                {
                    // Also when the cache no longer grows.
                    Guarded(() => Remove(pending));
                }
                else if (_stopped || late)
                {
                    Interlocked.Increment(ref _dropped);
                }
                else
                {
                    Guarded(() => Append(pending, pending.Buffer));
                }

                if (pending.Buffer is not null)
                {
                    ArrayPool<byte>.Shared.Return(pending.Buffer);
                }

                lock (_queueGate)
                {
                    _writing = false;
                    _queuedBytes -= pending.Buffer is null ? 0 : pending.Length;
                    Monitor.PulseAll(_queueGate);
                }
            }

            if (closed || Stopwatch.GetTimestamp() >= nextReport)
            {
                nextReport = Stopwatch.GetTimestamp() + interval;
                Report("", Totals - _reported);
                _reported = Totals;
                Guarded(SaveUse);
            }

            if (closed)
            {
                Report(" total", Totals);
                return;
            }
        }
    }

    // A cache that cannot write goes on as one that only reads.
    private void Guarded(Action action)
    {
        try
        {
            action();
        }
        catch (Exception exception)
        {
            Stop($"it cannot be written ({exception.GetType().Name}: {exception.Message})");
        }
    }

    private void Stop(string reason)
    {
        if (!_stopped)
        {
            _stopped = true;
            _options.Log($"{Prefix}[WARN] The package cache in {_options.Directory} stops growing: {reason}. What it holds is still used.");
        }
    }

    // Takes every range that holds one of the bytes out, here and in the files: their checksum is right, so the next session
    // would take them for good. One changed byte ends that, and must not be changed back when the range, whose index entry stays,
    // is dropped again in a later session.
    private void Remove(Pending pending)
    {
        while (true)
        {
            Entry entry;
            Segment segment;
            UInt128 identity;
            lock (_gate)
            {
                var id = FindOverlapping(pending.Package, pending.Offset, pending.Length);
                if (id == None)
                {
                    return;
                }

                entry = At(id);
                segment = _segments[entry.Segment];
                identity = _packages[entry.Package];
                Unlink(id);
                segment.Entries.Remove(id);
            }

            Interlocked.Increment(ref _wrong);
            var buffer = ArrayPool<byte>.Shared.Rent(entry.Length);
            try
            {
                // Only this thread closes the file.
                if (Load(entry, segment, identity, buffer.AsSpan(0, entry.Length)))
                {
                    buffer[0] ^= 0xFF;
                    RandomAccess.Write(segment.Data, buffer.AsSpan(0, 1), entry.Position);
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }
        }
    }

    // Under the lock.
    private int FindOverlapping(int package, long offset, int length)
    {
        for (var bucket = Math.Max((offset >> BucketBits) - 1, 0); bucket <= (offset + length - 1) >> BucketBits; bucket++)
        {
            for (var id = _buckets.GetValueOrDefault(BucketKey(package, bucket), None); id != None; id = At(id).Next)
            {
                if (At(id).Offset < offset + length && At(id).Offset + At(id).Length > offset)
                {
                    return id;
                }
            }
        }

        return None;
    }

    private void Append(Pending pending, byte[] buffer)
    {
        lock (_gate)
        {
            // Two reads of the same bytes may both have missed.
            var known = Find(pending.Package, pending.Offset, pending.Length);
            if (known != None && At(known).Offset + At(known).Length >= pending.Offset + pending.Length)
            {
                return;
            }
        }

        if (_bytesSinceFreeCheck >= FreeCheckBytes)
        {
            _bytesSinceFreeCheck = 0;
            var free = _options.FreeBytes(_options.Directory);
            if (free < _options.MinimumFreeBytes)
            {
                Stop(string.Create(CultureInfo.InvariantCulture,
                    $"only {free / 1073741824.0:F1} GB are free on its volume, and it leaves {_options.MinimumFreeBytes / 1073741824.0:F0} GB"));
                Interlocked.Increment(ref _dropped);
                return;
            }
        }

        if (_active is not null && !_active.HasRoom(pending.Length, _options.SegmentBytes))
        {
            _active = null;
            _activeIndex!.Dispose();
            _activeIndex = null;
        }

        MakeRoom(pending.Length + IndexEntryBytes);
        var segment = _active ??= NewSegment();
        var bytes = buffer.AsSpan(0, pending.Length);
        UInt128 identity;
        lock (_gate)
        {
            identity = _packages[pending.Package];
        }

        var entry = new Entry
        {
            Offset = pending.Offset,
            Checksum = DataChecksum(identity, pending.Offset, bytes),
            Segment = segment.Number,
            Position = (int)segment.DataBytes,
            Length = pending.Length,
            Package = pending.Package,
        };
        RandomAccess.Write(segment.Data, bytes, segment.DataBytes);
        BinaryPrimitives.WriteUInt128LittleEndian(_indexEntry, identity);
        BinaryPrimitives.WriteInt64LittleEndian(_indexEntry.AsSpan(16), entry.Offset);
        BinaryPrimitives.WriteUInt64LittleEndian(_indexEntry.AsSpan(24), entry.Checksum);
        BinaryPrimitives.WriteInt32LittleEndian(_indexEntry.AsSpan(32), entry.Position);
        BinaryPrimitives.WriteInt32LittleEndian(_indexEntry.AsSpan(36), entry.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(_indexEntry.AsSpan(40), IndexChecksum(segment.Number, _indexEntry));
        RandomAccess.Write(_activeIndex!, _indexEntry, segment.IndexBytes);

        lock (_gate)
        {
            segment.DataBytes += pending.Length;
            segment.IndexBytes += IndexEntryBytes;
            segment.LastUse = ++_clock;
            _total += pending.Length + IndexEntryBytes;
            Link(entry);
        }

        _bytesSinceFreeCheck += pending.Length;
        Interlocked.Add(ref _storedBytes, pending.Length);
    }

    private Segment NewSegment()
    {
        var number = checked(++_lastNumber);
        _activeIndex = Open(IndexPath(number), FileMode.Create);
        var segment = new Segment(number, Open(DataPath(number), FileMode.Create));
        lock (_gate)
        {
            _segments.Add(number, segment);
        }

        return segment;
    }

    // Removes the segments unused for the longest, never the one being written, until `bytes` more fit the cap.
    private void MakeRoom(long bytes)
    {
        while (true)
        {
            Segment? oldest = null;
            lock (_gate)
            {
                if (_total + bytes <= _options.CapBytes)
                {
                    return;
                }

                foreach (var segment in _segments.Values)
                {
                    if (segment != _active && (oldest is null || segment.LastUse < oldest.LastUse))
                    {
                        oldest = segment;
                    }
                }

                if (oldest is null)
                {
                    throw new InvalidOperationException("The segment being written fills the cache alone.");
                }

                Forget(oldest);
            }

            Interlocked.Add(ref _evictedBytes, oldest.DataBytes);
            oldest.Data.Dispose();
            Delete(oldest.Number);
        }
    }

    // Under the lock.
    private void Forget(Segment segment)
    {
        foreach (var id in segment.Entries)
        {
            Unlink(id);
        }

        _segments.Remove(segment.Number);
        _total -= segment.DataBytes + segment.IndexBytes;
    }

    // The index first: a data file without one is removed when the folder is opened.
    private void Delete(int number)
    {
        File.Delete(IndexPath(number));
        File.Delete(DataPath(number));
    }

    // The write time of an index file says when its segment was last used, for the order of removal in the next session.
    private void SaveUse()
    {
        List<Segment> touched;
        lock (_gate)
        {
            touched = _segments.Values.Where(static segment => segment.Touched).OrderBy(static segment => segment.LastUse).ToList();
            foreach (var segment in touched)
            {
                segment.Touched = false;
            }
        }

        foreach (var segment in touched)
        {
            File.SetLastWriteTimeUtc(IndexPath(segment.Number), DateTime.UtcNow);
        }
    }

    private void Report(string kind, Counters counters)
    {
        if (counters == default)
        {
            return;
        }

        static double Mb(long bytes) => bytes / 1048576.0;
        _options.Log(string.Create(CultureInfo.InvariantCulture,
            $"{Prefix}{kind} hits={counters.Hits} misses={counters.Misses} hit_mb={Mb(counters.HitBytes):F1} stored_mb={Mb(counters.StoredBytes):F1} " +
            $"dropped_writes={counters.DroppedWrites} evicted_mb={Mb(counters.EvictedBytes):F1} bad_checksums={counters.BadChecksums} wrong={counters.WrongRanges} " +
            $"size_mb={Mb(TotalBytes):F0}"));
    }

    // --- Opening the folder: before the other threads ---

    private void Load()
    {
        var started = Stopwatch.GetTimestamp();
        var numbers = new HashSet<int>();
        foreach (var path in Directory.EnumerateFiles(_options.Directory))
        {
            if (NumberOf(path) is { } number)
            {
                numbers.Add(number);
            }
        }

        var bad = 0;
        var loaded = new List<(Segment Segment, DateTime Used)>();
        // In the order they were written: a later copy of the same bytes is found first.
        foreach (var number in numbers.Order())
        {
            _lastNumber = number;
            if (File.Exists(IndexPath(number)) && File.Exists(DataPath(number)))
            {
                var used = File.GetLastWriteTimeUtc(IndexPath(number));
                if (LoadSegment(number, ref bad) is { } segment)
                {
                    loaded.Add((segment, used));
                    continue;
                }
            }

            // Half of a segment that was being made or removed, or one without a single valid entry.
            Delete(number);
        }

        foreach (var (segment, _) in loaded.OrderBy(static item => item.Used).ThenBy(static item => item.Segment.Number))
        {
            segment.LastUse = ++_clock;
        }

        Interlocked.Add(ref _bad, bad);
        if (loaded.Count > 0 && loaded[^1].Segment is { } last && last.HasRoom(MaxLength, _options.SegmentBytes))
        {
            _active = last;
            _activeIndex = Open(IndexPath(last.Number), FileMode.Open);
            // A torn entry at the end would put every later one out of step.
            RandomAccess.SetLength(_activeIndex, last.IndexBytes);
        }

        // The cap may be smaller than last time.
        MakeRoom(0);
        _options.Log(string.Create(CultureInfo.InvariantCulture,
            $"{Prefix} {_options.Directory}: {_segments.Values.Sum(static segment => segment.Entries.Count)} ranges, {_total / 1048576.0:F0} of {_options.CapBytes / 1048576.0:F0} MB, " +
            $"{bad} damaged index entries dropped, opened in {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} ms"));
    }

    private Segment? LoadSegment(int number, ref int bad)
    {
        var index = File.ReadAllBytes(IndexPath(number));
        var segment = new Segment(number, Open(DataPath(number), FileMode.Open));
        segment.DataBytes = RandomAccess.GetLength(segment.Data);
        segment.IndexBytes = index.Length - index.Length % IndexEntryBytes;
        bad += index.Length != segment.IndexBytes ? 1 : 0;
        _segments.Add(number, segment);
        _total += segment.DataBytes + segment.IndexBytes;
        for (var at = 0; at < segment.IndexBytes; at += IndexEntryBytes)
        {
            var bytes = index.AsSpan(at, IndexEntryBytes);
            var entry = new Entry
            {
                Offset = BinaryPrimitives.ReadInt64LittleEndian(bytes[16..]),
                Checksum = BinaryPrimitives.ReadUInt64LittleEndian(bytes[24..]),
                Segment = number,
                Position = BinaryPrimitives.ReadInt32LittleEndian(bytes[32..]),
                Length = BinaryPrimitives.ReadInt32LittleEndian(bytes[36..]),
            };
            // The bounds are checked whatever the checksum says: the rest of the code relies on them.
            if (BinaryPrimitives.ReadUInt64LittleEndian(bytes[40..]) != IndexChecksum(number, bytes) ||
                entry.Offset < 0 || entry.Length is <= 0 or > MaxLength || entry.Position < 0 || entry.Position + (long)entry.Length > segment.DataBytes)
            {
                bad++;
                continue;
            }

            entry.Package = Intern(BinaryPrimitives.ReadUInt128LittleEndian(bytes));
            Link(entry);
        }

        if (segment.Entries.Count > 0)
        {
            return segment;
        }

        Forget(segment);
        segment.Data.Dispose();
        return null;
    }

    // --- Names and checksums ---

    private static SafeFileHandle Open(string path, FileMode mode) =>
        File.OpenHandle(path, mode, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete, FileOptions.RandomAccess);

    private string DataPath(int number) => PathOf(number, DataExtension);

    private string IndexPath(int number) => PathOf(number, IndexExtension);

    private string PathOf(int number, string extension) =>
        Path.Combine(_options.Directory, number.ToString("D8", CultureInfo.InvariantCulture) + extension);

    // The number in the name of a segment's file, null for any other file.
    private static int? NumberOf(string path)
    {
        var name = Path.GetFileNameWithoutExtension(path);
        return Path.GetExtension(path) is DataExtension or IndexExtension && name.Length >= 8 &&
            int.TryParse(name, NumberStyles.None, CultureInfo.InvariantCulture, out var number) &&
            number.ToString("D8", CultureInfo.InvariantCulture) == name
            ? number
            : null;
    }

    // Seeded with the package and the offset: the right bytes in the wrong place do not pass.
    internal static ulong DataChecksum(UInt128 identity, long offset, ReadOnlySpan<byte> bytes)
    {
        Span<byte> key = stackalloc byte[28];
        BinaryPrimitives.WriteUInt128LittleEndian(key, identity);
        BinaryPrimitives.WriteInt64LittleEndian(key[16..], offset);
        BinaryPrimitives.WriteInt32LittleEndian(key[24..], bytes.Length);
        return XxHash3.HashToUInt64(bytes, (long)XxHash3.HashToUInt64(key));
    }

    // Of the entry without its last eight bytes, which hold it.
    private static ulong IndexChecksum(int segment, ReadOnlySpan<byte> entry) =>
        XxHash3.HashToUInt64(entry[..(IndexEntryBytes - 8)], (FormatSeed << 32) | (uint)segment);
}
