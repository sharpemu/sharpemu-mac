// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.ExceptionServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using BlockPart = SharpEmu.HLE.FileSystem.Pkg.Ps5InnerImage.BlockPart;

namespace SharpEmu.HLE.FileSystem.Pkg;

// A PS5 package served as /app0 without installing it. The tree is what Extract would write: the
// container's sce_sys files first, then the inner image's files, which win on a name clash. File
// bytes are decoded from the inner image on demand, one block at a time, into a bounded LRU cache.
// The cache lock is never held while decoding; threads that want a block somebody is already
// decoding wait for that decode. An evicted block's buffer is used again for the next one: a
// streaming game decodes hundreds of blocks a second, and as garbage each of them is a large
// object, which only a full collection of the whole process frees. A file read forward in sequence
// also decodes the next few blocks on the thread pool, because one thread decodes about 800 MB/s
// under Rosetta and a game streams faster. A read that ends in the first half of a block loads and
// decodes only that half: a streaming game reads tens of kilobytes at a time, and the other half
// would come off the drive for nothing. The second half goes on from the first, in the same
// buffer, once a read needs it.
public sealed class Ps5PackageSource : IApp0Source
{
    // Decoded blocks kept at once (a block is up to 256 KiB).
    private const long DefaultCacheBytes = 256L << 20;
    // Blocks decoded ahead of a sequential reader, and the cap on such decodes running at once.
    private const int DefaultReadAhead = 8;
    // Buffers of evicted blocks kept for the next decodes, in bytes: what the decodes running at once put out of step.
    private const long FreeBufferBytesLimit = 16L << 20;
    private const string StatsVariable = "SHARPEMU_PKG_STATS";

    // Blocks asked for ahead of their reads (Prefetch) decode here, in the order they were asked for: few enough threads to
    // leave the game its cores, and none that a long shader translation can hold.
    private static readonly HostWorkScheduler Prefetchers = new("SharpEmu package", Math.Clamp(Environment.ProcessorCount / 2, 2, 8));

    private readonly Ps5Package _package;
    private readonly Ps5InnerImage _image;
    private readonly List<Node> _nodes = [];
    private readonly long _cacheBytesLimit;
    private readonly int _readAhead;
    private readonly ThreadLocal<Ps5InnerImage.BlockReader> _readers;

    private readonly object _gate = new();
    private readonly Dictionary<int, CacheEntry> _entries = [];
    private readonly LinkedList<CacheEntry> _lru = new();
    private long _cacheBytes;
    // By the power of two of their size. Under the cache lock.
    private readonly Stack<byte[]>[] _freeBuffers = Array.ConvertAll(new int[32], static _ => new Stack<byte[]>());
    private long _freeBufferBytes;

    // End offset of the last read of each file, to tell a sequential reader from a random one.
    private readonly ConcurrentDictionary<int, ulong> _cursors = new();
    private int _readAheadInFlight;
    private int _prefetchInFlight;
    private volatile bool _disposed;

    private long _decodedBytes;
    private long _storedBytes;
    private long _decodeTicks;
    private long _hits;
    private long _misses;
    private long _readAheadStarted;
    private long _buffersMade;
    private readonly PackageStatistics? _statistics = Environment.GetEnvironmentVariable(StatsVariable) == "1" ? new() : null;

    private sealed class Node
    {
        public required string Name { get; init; }

        public bool IsFile { get; set; }

        public long Size { get; set; }

        // Inner files: logical offset in the inner image. Metadata files: Data holds the bytes.
        public long Logical { get; set; }

        public byte[]? Data { get; set; }

        public List<int> Children { get; } = [];

        public Dictionary<string, int> ByName { get; } = new(StringComparer.OrdinalIgnoreCase);
    }

    private sealed class CacheEntry(int index)
    {
        public int Index { get; } = index;

        // The block at the front of a buffer of at least its size, as far as Decoded says; null before the first decode and
        // once the buffer was given back.
        public byte[]? Data { get; set; }

        public LinkedListNode<CacheEntry>? LruNode { get; set; }

        // Readers and queued decodes between Acquire and Release, which use Data, and whether the block has left the cache.
        // Its buffer is given back when the block is out and the last user has gone. Both under the cache lock.
        public int Users { get; set; }

        public bool Evicted { get; set; }

        // The largest part anybody has asked for. Under the cache lock.
        public BlockPart Asked { get; set; }

        // The part Data holds, whether a thread is decoding more of it, and what made a decode fail, for good. Under the
        // entry's own lock, which is pulsed at every change and never held while decoding or while taking the cache lock.
        public BlockPart Decoded { get; set; }

        public bool Decoding { get; set; }

        public Exception? Failure { get; set; }
    }

    private Ps5PackageSource(string path, Ps5Package package, long cacheBytes, int readAhead)
    {
        Path = path;
        _package = package;
        _cacheBytesLimit = Math.Max(cacheBytes, 1);
        _readAhead = Math.Max(readAhead, 0);
        var (image, files) = package.LoadTree();
        _image = image;
        _readers = new ThreadLocal<Ps5InnerImage.BlockReader>(image.CreateReader);

        _nodes.Add(new Node { Name = string.Empty });
        foreach (var file in package.MetadataFiles)
        {
            // The same name check and sce_sys root as Extract.
            var components = file.Name.Split('/');
            PkgPackage.ResolveSafe(string.Empty, components);
            AddFile(["sce_sys", .. components], file.Bytes.Length, 0, file.Bytes);
        }

        foreach (var file in files)
        {
            PkgPackage.ResolveSafe(string.Empty, file.Components);
            AddFile(file.Components, file.Size, file.Logical, null);
        }
    }

    // Test hook: builds a source with extra inner files, as a hostile or odd package might list.
    internal Ps5PackageSource(string path, Ps5Package package, IEnumerable<Ps5InnerFile> extraFiles, long cacheBytes, int readAhead)
        : this(path, package, cacheBytes, readAhead)
    {
        foreach (var file in extraFiles)
        {
            PkgPackage.ResolveSafe(string.Empty, file.Components);
            AddFile(file.Components, file.Size, file.Logical, null);
        }
    }

    public string Path { get; }

    // For tests: how much has been decoded so far.
    internal long DecodedBytes => Interlocked.Read(ref _decodedBytes);

    // For tests: the package bytes read for it.
    internal long StoredBytes => Interlocked.Read(ref _storedBytes);

    // For tests: block buffers allocated so far.
    internal long BuffersMade => Interlocked.Read(ref _buffersMade);

    // Keeps the package bytes read from now on in the cache, and takes them from there. Before other threads read.
    internal void UseCache(PackageBlockCache cache) => _package.UseCache(cache, Path);

    // True for a readable .pkg file with the PS5 ("\x7FFIH") magic.
    public static bool IsPackagePath(string? path)
    {
        if (path is null || !string.Equals(System.IO.Path.GetExtension(path), ".pkg", StringComparison.OrdinalIgnoreCase) || !InheritedFiles.Exists(path))
        {
            return false;
        }

        try
        {
            Span<byte> magic = stackalloc byte[4];
            using var handle = InheritedFiles.OpenReadHandle(path);
            return RandomAccess.Read(handle, magic, 0) == 4 && magic.SequenceEqual<byte>([0x7F, 0x46, 0x49, 0x48]);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    // Opens a PS5 base game package for mounting. PS4 packages, patches and DLC are refused with a
    // message that says what to do instead.
    public static Ps5PackageSource Open(string path) => Open(path, DefaultCacheBytes, DefaultReadAhead);

    // Opens a PS5 DLC package for mounting as add-on content. Base games are refused.
    public static Ps5PackageSource OpenAddon(string path) => Open(path, DefaultCacheBytes, DefaultReadAhead, addon: true);

    internal static Ps5PackageSource Open(string path, long cacheBytes, int readAhead, bool addon = false)
    {
        // The category is checked before the files are read, so a DLC that cannot be read (retail) is still
        // reported as a DLC.
        using (var info = GamePackage.OpenInfo(path))
        {
            if (info is Ps5Package && (addon ? !GamePackage.IsAddon(info) : !info.IsGameApplication))
            {
                throw new InvalidDataException(addon ? $"'{path}' is not a DLC package." : GamePackage.NotBaseGameMessage(path, info));
            }
        }

        var package = GamePackage.Open(path);
        if (package is not Ps5Package ps5)
        {
            package.Dispose();
            throw new InvalidDataException($"'{path}' is a PS4 package: only PS5 packages can run without installing. Install it instead.");
        }

        try
        {
            if (addon ? !GamePackage.IsAddon(ps5) : !ps5.IsGameApplication)
            {
                throw new InvalidDataException(addon
                    ? $"'{path}' is not a DLC package."
                    : GamePackage.NotBaseGameMessage(path, ps5));
            }

            return new Ps5PackageSource(path, ps5, cacheBytes, readAhead);
        }
        catch
        {
            ps5.Dispose();
            throw;
        }
    }

    // Adds a file below the root, creating its directories. A later file replaces an earlier one
    // at the same path (names compare without case), as Extract overwrites it.
    private void AddFile(string[] components, long size, long logical, byte[]? data)
    {
        var current = 0;
        for (var i = 0; i < components.Length; i++)
        {
            var name = components[i];
            var directory = _nodes[current];
            var last = i == components.Length - 1;
            if (directory.ByName.TryGetValue(name, out var existing))
            {
                var node = _nodes[existing];
                if (last)
                {
                    if (!node.IsFile)
                    {
                        throw new InvalidDataException($"'{string.Join('/', components)}' is both a file and a directory in the package.");
                    }

                    node.Size = size;
                    node.Logical = logical;
                    node.Data = data;
                    return;
                }

                if (node.IsFile)
                {
                    throw new InvalidDataException($"'{string.Join('/', components)}' is below a file in the package.");
                }

                current = existing;
                continue;
            }

            var child = new Node { Name = name, IsFile = last, Size = last ? size : 0, Logical = last ? logical : 0, Data = last ? data : null };
            _nodes.Add(child);
            var childIndex = _nodes.Count - 1;
            directory.Children.Add(childIndex);
            directory.ByName[name] = childIndex;
            current = childIndex;
        }
    }

    public int LookUp(string path)
    {
        var current = 0;
        foreach (var part in path.Split(['/', '\\'], StringSplitOptions.RemoveEmptyEntries))
        {
            var directory = _nodes[current];
            if (directory.IsFile || !directory.ByName.TryGetValue(part, out current))
            {
                return IApp0Source.InvalidNode;
            }
        }

        return current;
    }

    public bool IsFile(int node) => (uint)node < (uint)_nodes.Count && _nodes[node].IsFile;

    public bool IsDirectory(int node) => (uint)node < (uint)_nodes.Count && !_nodes[node].IsFile;

    public ulong GetFileSize(int node) => IsFile(node) ? (ulong)_nodes[node].Size : 0;

    public IReadOnlyList<ZArchive.Entry> GetEntries(int directory)
    {
        if (!IsDirectory(directory))
        {
            return [];
        }

        var children = _nodes[directory].Children;
        var entries = new List<ZArchive.Entry>(children.Count);
        foreach (var index in children)
        {
            var child = _nodes[index];
            entries.Add(new ZArchive.Entry(child.Name, !child.IsFile, child.IsFile ? (ulong)child.Size : 0));
        }

        return entries;
    }

    public int Read(int file, ulong offset, Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!IsFile(file))
        {
            return 0;
        }

        var node = _nodes[file];
        if (offset >= (ulong)node.Size || destination.IsEmpty)
        {
            return 0;
        }

        var count = (int)Math.Min((ulong)destination.Length, (ulong)node.Size - offset);
        if (node.Data is { } data)
        {
            data.AsSpan((int)offset, count).CopyTo(destination);
            return count;
        }

        var sequential = _cursors.TryGetValue(file, out var cursor) && cursor == offset;
        _cursors[file] = offset + (ulong)count;
        _statistics?.Read(count);

        var position = node.Logical + (long)offset;
        var fileEnd = node.Logical + node.Size;
        var readEnd = position + count;
        var scheduled = -1;
        var done = 0;
        while (done < count)
        {
            var index = _image.FindBlock(position);
            var block = _image.GetBlock(index);
            var within = (int)(position - block.Logical);
            var length = (int)Math.Min(block.Uncompressed - (long)within, count - done);
            if (_readAhead > 0)
            {
                // A forward reader gets blocks past this read too; a one-off read only the blocks
                // it needs itself, in parallel.
                scheduled = ReadAhead(index, scheduled, sequential ? fileEnd : readEnd);
            }

            if (block.Compressed == 0)
            {
                destination.Slice(done, length).Clear();
            }
            else
            {
                CopyBlock(index, Part(block, within + length), within, destination.Slice(done, length));
            }

            done += length;
            position += length;
        }

        return count;
    }

    // Starts decoding every block of the range nobody has asked for yet. The caller bounds how much it asks for ahead of its
    // reads: the blocks wait in the cache, and one that is evicted before its read is decoded twice.
    public void Prefetch(int file, ulong offset, ulong length)
    {
        if (_disposed || length == 0 || !IsFile(file))
        {
            return;
        }

        var node = _nodes[file];
        if (node.Data is not null || offset >= (ulong)node.Size)
        {
            return;
        }

        var position = node.Logical + (long)offset;
        var end = position + (long)Math.Min(length, (ulong)node.Size - offset);
        for (var index = _image.FindBlock(position); index < _image.BlockCount; index++)
        {
            var block = _image.GetBlock(index);
            if (block.Logical >= end)
            {
                break;
            }

            if (block.Compressed == 0)
            {
                continue;
            }

            var part = Part(block, end - block.Logical);
            if (AskAhead(index, part) is { } entry)
            {
                Interlocked.Increment(ref _prefetchInFlight);
                DecodeAhead(entry, part, Prefetchers, static source => Interlocked.Decrement(ref source._prefetchInFlight));
            }
        }
    }

    // Starts decoding the blocks after `index` (up to _readAhead of them, none past the logical
    // `limit`) that nobody has asked for yet. Returns the highest block index handled so far.
    private int ReadAhead(int index, int scheduled, long limit)
    {
        var first = Math.Max(index + 1, scheduled + 1);
        var last = Math.Min(index + _readAhead, _image.BlockCount - 1);
        for (var next = first; next <= last; next++)
        {
            var block = _image.GetBlock(next);
            if (block.Logical >= limit)
            {
                break;
            }

            if (block.Compressed != 0 && !StartReadAhead(next, Part(block, limit - block.Logical)))
            {
                // Over the in-flight cap: try again from here on the next block.
                return next - 1;
            }

            scheduled = next;
        }

        return Math.Max(scheduled, index);
    }

    // The part of the block a read up to `end`, counted from the block's start, needs.
    private static BlockPart Part(in Ps5InnerImage.UBlock block, long end) =>
        LiveSwitches.PackageHalfBlocks.Value != 0 ? Ps5InnerImage.PartFor(block, end) : BlockPart.Whole;

    private bool StartReadAhead(int index, BlockPart part)
    {
        if (Interlocked.Increment(ref _readAheadInFlight) > _readAhead)
        {
            Interlocked.Decrement(ref _readAheadInFlight);
            return false;
        }

        if (AskAhead(index, part) is not { } entry)
        {
            Interlocked.Decrement(ref _readAheadInFlight);
            return true;
        }

        Interlocked.Increment(ref _readAheadStarted);
        DecodeAhead(entry, part, HostWorkScheduler.Shared, static source => Interlocked.Decrement(ref source._readAheadInFlight));
        return true;
    }

    // Runs one decode of an entry AskAhead gave out, and releases it.
    private void DecodeAhead(CacheEntry entry, BlockPart part, HostWorkScheduler scheduler, Action<Ps5PackageSource> done)
    {
        _ = scheduler.Run(
            () =>
            {
                try
                {
                    bool wanted;
                    lock (_gate)
                    {
                        // A later read may have asked for more of the block meanwhile: one load of all of it is cheaper.
                        part = entry.Asked;
                        wanted = !entry.Evicted && !_disposed;
                    }

                    if (wanted)
                    {
                        Need(entry, part);
                    }
                }
                catch (Exception)
                {
                    // The entry is gone from the cache; a reader that needs the block decodes it
                    // again and reports the failure itself.
                }
                finally
                {
                    Release(entry);
                    done(this);
                }
            });
    }

    // Copies part of a decoded block: from the cache, from a decode another thread is running, or decoded here.
    private void CopyBlock(int index, BlockPart part, int within, Span<byte> destination)
    {
        var entry = Acquire(index, part);
        try
        {
            Need(entry, part);
            entry.Data.AsSpan(within, destination.Length).CopyTo(destination);
        }
        finally
        {
            Release(entry);
        }
    }

    // Returns once the entry holds the part. Whoever comes first decodes it, a reader included: a queued read-ahead decode has
    // no deadline (long shader translations run on the same threads), so a reader that finds it not started yet does it
    // itself instead of blocking on queued work. The caller is between Acquire and Release.
    private void Need(CacheEntry entry, BlockPart part)
    {
        BlockPart from;
        lock (entry)
        {
            while (entry.Decoding && entry.Decoded < part)
            {
                Monitor.Wait(entry);
            }

            if (entry.Decoded >= part)
            {
                return;
            }

            if (entry.Failure is { } failure)
            {
                ExceptionDispatchInfo.Throw(failure);
            }

            entry.Decoding = true;
            from = entry.Decoded;
        }

        try
        {
            Decode(entry, from, part);
        }
        catch (Exception exception)
        {
            Drop(entry);
            lock (entry)
            {
                entry.Failure = exception;
                entry.Decoding = false;
                Monitor.PulseAll(entry);
            }

            throw;
        }

        lock (entry)
        {
            entry.Decoded = part;
            entry.Decoding = false;
            Monitor.PulseAll(entry);
        }
    }

    // Finds or creates the cache entry of a block for a read, which keeps its buffer until it calls Release.
    private CacheEntry Acquire(int index, BlockPart part)
    {
        lock (_gate)
        {
            var entry = Entry(index);
            if (entry.Asked >= part)
            {
                _hits++;
            }
            else
            {
                _misses++;
                entry.Asked = part;
            }

            entry.Users++;
            return entry;
        }
    }

    // The entry to decode ahead up to the part, acquired for that decode; null when somebody has asked for it already.
    private CacheEntry? AskAhead(int index, BlockPart part)
    {
        lock (_gate)
        {
            var entry = Entry(index);
            if (entry.Asked >= part)
            {
                return null;
            }

            entry.Asked = part;
            entry.Users++;
            return entry;
        }
    }

    // Finds or creates a block's entry and makes it the most recently used. Under the cache lock.
    private CacheEntry Entry(int index)
    {
        if (!_entries.TryGetValue(index, out var entry))
        {
            entry = new CacheEntry(index);
            _entries.Add(index, entry);
        }
        else if (entry.LruNode is { } node)
        {
            _lru.Remove(node);
            _lru.AddFirst(node);
        }

        return entry;
    }

    private void Release(CacheEntry entry)
    {
        lock (_gate)
        {
            entry.Users--;
            GiveBackIfUnused(entry);
        }
    }

    // Under the cache lock.
    private void GiveBackIfUnused(CacheEntry entry)
    {
        if (entry is { Evicted: true, Users: 0, Data: { } buffer })
        {
            entry.Data = null;
            GiveBack(buffer);
        }
    }

    // Under the cache lock.
    private void GiveBack(byte[] buffer)
    {
        if (_freeBufferBytes + buffer.Length <= FreeBufferBytesLimit)
        {
            _freeBuffers[BitOperations.Log2((uint)buffer.Length)].Push(buffer);
            _freeBufferBytes += buffer.Length;
        }
    }

    private byte[] TakeBuffer(int length)
    {
        var size = BitOperations.RoundUpToPowerOf2((uint)Math.Max(length, 1));
        lock (_gate)
        {
            if (_freeBuffers[BitOperations.Log2(size)].TryPop(out var free))
            {
                _freeBufferBytes -= free.Length;
                return free;
            }
        }

        Interlocked.Increment(ref _buffersMade);
        // The decode writes every byte of the block, and nothing reads past it.
        return GC.AllocateUninitializedArray<byte>(checked((int)size));
    }

    // Takes the entry's block from one part to a larger one. Only the thread that set Decoding gets here.
    private void Decode(CacheEntry entry, BlockPart from, BlockPart to)
    {
        var length = checked((int)_image.GetBlock(entry.Index).Uncompressed);
        var buffer = entry.Data ?? TakeBuffer(length);
        try
        {
            var started = Stopwatch.GetTimestamp();
            var stored = _readers.Value!.DecodeBlock(entry.Index, buffer.AsSpan(0, length), from, to);
            var ticks = Stopwatch.GetTimestamp() - started;
            var decoded = (to == BlockPart.Whole ? length : Kraken.ChunkMax) - (from == BlockPart.None ? 0 : Kraken.ChunkMax);
            Interlocked.Add(ref _decodeTicks, ticks);
            Interlocked.Add(ref _decodedBytes, decoded);
            Interlocked.Add(ref _storedBytes, stored);
            _statistics?.Decoded(from, to, stored, decoded, ticks);
        }
        catch when (from == BlockPart.None)
        {
            lock (_gate)
            {
                GiveBack(buffer);
            }

            throw;
        }

        if (from != BlockPart.None)
        {
            return;
        }

        lock (_gate)
        {
            entry.Data = buffer;
            entry.LruNode = _lru.AddFirst(entry);
            _cacheBytes += buffer.Length;
            // Keep at least the block just decoded, whatever the limit.
            while (_cacheBytes > _cacheBytesLimit && _lru.Last is { } oldest && oldest != entry.LruNode)
            {
                Evict(oldest.Value);
            }
        }
    }

    // Takes a decoded block out of the cache. Under the cache lock.
    private void Evict(CacheEntry entry)
    {
        _lru.Remove(entry.LruNode!);
        entry.LruNode = null;
        _entries.Remove(entry.Index);
        _cacheBytes -= entry.Data!.Length;
        entry.Evicted = true;
        GiveBackIfUnused(entry);
    }

    // Takes an entry whose decode failed out of the cache, so the next reader tries again.
    private void Drop(CacheEntry entry)
    {
        lock (_gate)
        {
            if (entry.LruNode is not null)
            {
                Evict(entry);
            }
            else if (!entry.Evicted)
            {
                _entries.Remove(entry.Index);
                entry.Evicted = true;
            }
        }
    }

    // SHARPEMU_PKG_STATS=1: every five seconds with work, the blocks decoded and how many of them only up to their first
    // half, the bytes loaded and decoded, the bytes the game's reads took, and the time of the loads with their decodes
    // (added up over the threads).
    private sealed class PackageStatistics
    {
        private readonly object _gate = new();
        private long _start = Stopwatch.GetTimestamp();
        private long _blocks, _halves, _seconds, _stored, _decoded, _taken, _reads, _ticks, _longest;

        public void Read(int bytes)
        {
            lock (_gate)
            {
                _reads++;
                _taken += bytes;
            }
        }

        public void Decoded(BlockPart from, BlockPart to, long stored, long decoded, long ticks)
        {
            string? report = null;
            lock (_gate)
            {
                _blocks += from == BlockPart.None ? 1 : 0;
                _halves += to == BlockPart.FirstChunk ? 1 : 0;
                _seconds += from != BlockPart.None ? 1 : 0;
                _stored += stored;
                _decoded += decoded;
                _ticks += ticks;
                _longest = Math.Max(_longest, ticks);
                var now = Stopwatch.GetTimestamp();
                if (now - _start >= 5 * Stopwatch.Frequency)
                {
                    static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
                    report = string.Create(CultureInfo.InvariantCulture,
                        $"[PKG][STATS] ms={Ms(now - _start):F0} reads={_reads} read_mb={_taken / 1048576.0:F1} blocks={_blocks} first_half={_halves} " +
                        $"second_half_later={_seconds} stored_mb={_stored / 1048576.0:F1} decoded_mb={_decoded / 1048576.0:F1} " +
                        $"block_ms={Ms(_ticks):F0} block_max_ms={Ms(_longest):F1}");
                    _start = now;
                    _blocks = _halves = _seconds = _stored = _decoded = _taken = _reads = _ticks = _longest = 0;
                }
            }

            if (report is not null)
            {
                Console.Error.WriteLine(report);
            }
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        // Read-ahead workers use the package file; wait for them (bounded) before closing it.
        var deadline = Stopwatch.GetTimestamp() + Stopwatch.Frequency * 5;
        while (Volatile.Read(ref _readAheadInFlight) + Volatile.Read(ref _prefetchInFlight) > 0 && Stopwatch.GetTimestamp() < deadline)
        {
            Thread.Sleep(1);
        }

        if (_statistics is not null)
        {
            var decodeMs = _decodeTicks * 1000.0 / Stopwatch.Frequency;
            var mib = _decodedBytes / (1024.0 * 1024);
            Console.Error.WriteLine(string.Create(
                CultureInfo.InvariantCulture,
                $"[PKG] decoded {mib:0.0} MiB in {decodeMs:0} ms of decode time ({(decodeMs > 0 ? mib * 1000 / decodeMs : 0):0} MiB/s per thread); cache hits {_hits}, misses {_misses}, read-ahead decodes {_readAheadStarted}, block buffers made {_buffersMade}"));
        }

        _readers.Dispose();
        _package.Dispose();
    }
}
