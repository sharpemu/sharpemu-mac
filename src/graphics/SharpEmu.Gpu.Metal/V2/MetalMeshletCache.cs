// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.IO.Hashing;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Buffers;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Splits an indexed triangle list into meshlets the way the geometry engine packs NGG
/// subgroups: each holds a bounded number of unique vertices and triangles, so a mesh
/// threadgroup runs one without reading the index stream.
///
/// A built buffer is [meshlet count x uint4 {vertexOffset, primOffset, firstTriangle,
/// vertexCount | primCount &lt;&lt; 16}] [vertex list: the raw index values] [prim list:
/// one dword per triangle, local i0 | i1 &lt;&lt; 8 | i2 &lt;&lt; 16]. The offsets are
/// relative to the start of their list; the draw-info block carries the lists' bases.
/// </summary>
public static class MeshletBuilder
{
    /// <summary>Local indices are 8-bit, so a meshlet holds at most this many vertices.</summary>
    public const uint MaxLocalVertices = 255;

    public readonly record struct Result(uint[] Words, uint MeshletCount, uint VertexBase, uint PrimitiveBase);

    /// <summary>
    /// The lists one build fills, kept by a caller that builds repeatedly so a rebuild
    /// allocates nothing: an index range can be hundreds of thousands of indices, and
    /// fresh lists of that size landed on the large object heap on every rebuild.
    /// </summary>
    public sealed class Scratch
    {
        internal readonly List<uint> Headers = [];
        internal readonly List<uint> VertexList = [];
        internal readonly List<uint> PrimitiveList = [];
        internal readonly uint[] Current = new uint[MaxLocalVertices];

        // The current meshlet's vertices by index value: open addressing over a table four times the
        // most a meshlet holds, its entries current only under this meshlet's generation (a flush
        // starts the next one instead of clearing the table).
        internal const int TableBits = 10;
        internal readonly uint[] TableKeys = new uint[1 << TableBits];
        internal readonly uint[] TableLocals = new uint[1 << TableBits];
        internal readonly uint[] TableGenerations = new uint[1 << TableBits];
        internal uint Generation;

        public uint MeshletCount => (uint)(Headers.Count / 4);

        public uint VertexBase => MeshletCount * 4;

        public uint PrimitiveBase => VertexBase + (uint)VertexList.Count;

        /// <summary>The counts word of the only meshlet's header, or 0 with none or several.</summary>
        public uint SoleCounts => Headers.Count == 4 ? Headers[3] : 0;

        /// <summary>The number of words <see cref="CopyTo"/> writes.</summary>
        public int WordCount => Headers.Count + VertexList.Count + PrimitiveList.Count;

        /// <summary>Writes the built buffer: headers, then the vertex list, then the prim list.</summary>
        public void CopyTo(Span<uint> words)
        {
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(Headers).CopyTo(words);
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(VertexList).CopyTo(words[(int)VertexBase..]);
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(PrimitiveList).CopyTo(words[(int)PrimitiveBase..]);
        }

        internal void Reset(int indexCount, int triangles)
        {
            Headers.Clear();
            VertexList.Clear();
            PrimitiveList.Clear();
            VertexList.EnsureCapacity(indexCount);
            PrimitiveList.EnsureCapacity(triangles);
        }
    }

    public static Result Build(ReadOnlySpan<uint> indices, uint maxVertices, uint maxPrimitives)
    {
        var scratch = new Scratch();
        BuildInto(indices, maxVertices, maxPrimitives, scratch);
        var words = new uint[scratch.WordCount];
        scratch.CopyTo(words);
        return new Result(words, scratch.MeshletCount, scratch.VertexBase, scratch.PrimitiveBase);
    }

    /// <summary>Builds the meshlets into <paramref name="scratch"/>, replacing what it held.</summary>
    public static void BuildInto(ReadOnlySpan<uint> indices, uint maxVertices, uint maxPrimitives, Scratch scratch)
    {
        maxVertices = Math.Clamp(maxVertices, 3, MaxLocalVertices);
        maxPrimitives = Math.Clamp(maxPrimitives, 1, MaxLocalVertices);
        var triangles = indices.Length / 3;
        scratch.Reset(indices.Length, triangles);
        var headers = scratch.Headers;
        var vertexList = scratch.VertexList;
        var primitiveList = scratch.PrimitiveList;

        var current = scratch.Current;
        var keys = scratch.TableKeys;
        var locals = scratch.TableLocals;
        var generations = scratch.TableGenerations;
        const int tableMask = (1 << Scratch.TableBits) - 1;
        var currentVertices = 0u;
        var currentPrimitives = 0u;
        var meshletVertexStart = 0u;
        var meshletPrimitiveStart = 0u;
        var meshletFirstTriangle = 0u;
        NextGeneration(scratch);
        var generation = scratch.Generation;

        void Flush()
        {
            if (currentPrimitives == 0)
            {
                return;
            }

            headers.Add(meshletVertexStart);
            headers.Add(meshletPrimitiveStart);
            headers.Add(meshletFirstTriangle);
            headers.Add(currentVertices | (currentPrimitives << 16));
            for (var i = 0u; i < currentVertices; i++)
            {
                vertexList.Add(current[i]);
            }

            meshletVertexStart += currentVertices;
            meshletPrimitiveStart += currentPrimitives;
            currentVertices = 0;
            currentPrimitives = 0;
            NextGeneration(scratch);
            generation = scratch.Generation;
        }

        // The local index of a vertex value in the current meshlet, or uint.MaxValue.
        uint Find(uint value)
        {
            var slot = (int)((value * 0x9E3779B1u) >> (32 - Scratch.TableBits));
            while (generations[slot] == generation)
            {
                if (keys[slot] == value)
                {
                    return locals[slot];
                }

                slot = (slot + 1) & tableMask;
            }

            return uint.MaxValue;
        }

        uint Add(uint value)
        {
            var slot = (int)((value * 0x9E3779B1u) >> (32 - Scratch.TableBits));
            while (generations[slot] == generation)
            {
                slot = (slot + 1) & tableMask;
            }

            generations[slot] = generation;
            keys[slot] = value;
            locals[slot] = currentVertices;
            current[currentVertices] = value;
            return currentVertices++;
        }

        for (var triangle = 0; triangle < triangles; triangle++)
        {
            var a = indices[triangle * 3];
            var b = indices[(triangle * 3) + 1];
            var c = indices[(triangle * 3) + 2];

            // New unique vertices this triangle would add to the current meshlet.
            var foundA = Find(a);
            var foundB = b == a ? foundA : Find(b);
            var foundC = c == a ? foundA : c == b ? foundB : Find(c);
            var added = (foundA == uint.MaxValue ? 1u : 0u) + (b != a && foundB == uint.MaxValue ? 1u : 0u) +
                (c != a && c != b && foundC == uint.MaxValue ? 1u : 0u);

            if (currentPrimitives == maxPrimitives || currentVertices + added > maxVertices)
            {
                Flush();
                foundA = foundB = foundC = uint.MaxValue;
            }

            if (currentPrimitives == 0)
            {
                meshletFirstTriangle = (uint)triangle;
            }

            // In order a, b, c, as each would be added: a repeated value takes the slot its first use got.
            var la = foundA != uint.MaxValue ? foundA : Add(a);
            var lb = b == a ? la : foundB != uint.MaxValue ? foundB : Add(b);
            var lc = c == a ? la : c == b ? lb : foundC != uint.MaxValue ? foundC : Add(c);
            primitiveList.Add(la | (lb << 8) | (lc << 16));
            currentPrimitives++;
        }

        Flush();
    }

    // Starts a new generation of the vertex table, clearing it only when the counter wraps.
    private static void NextGeneration(Scratch scratch)
    {
        if (++scratch.Generation == 0)
        {
            Array.Clear(scratch.TableGenerations);
            scratch.Generation = 1;
        }
    }
}

/// <summary>
/// Meshlets of the indexed triangle-list draws a non-GS mesh pipeline runs, built once per
/// index range and validated against the guest bytes on every use: an index buffer the guest
/// rewrites in place hashes differently and is rebuilt, unless one of the few versions the
/// range kept has that full-range hash. Entries live in shared Metal buffers
/// the residency set names, under a byte budget with least-recently-used eviction of entries
/// no in-flight submission can still read.
/// </summary>
internal sealed class MetalMeshletCache
{
    private const ulong BudgetBytes = 128UL * 1024 * 1024;
    private const int HashChunkBytes = 64 * 1024;

    public enum Fallback
    {
        Disabled,
        NotTriangleList,
        NoGuestAddress,
        GpuWrites,
        Unreadable,
        OverBudget,
    }

    /// <summary>Why a build ran: the key was never seen (or its history was cleared), the bytes hash
    /// to a value the key has not had in its last <see cref="HashHistoryDepth"/> builds, or to one it has.</summary>
    public enum BuildReason
    {
        New,
        Changed,
        Recurring,
    }

    /// <param name="SoleCounts">The header word of the vertex and primitive counts (Gen5MslMeshLaunch.InstancesPerMeshlet)
    /// when the range is one meshlet, else 0.</param>
    public readonly record struct Meshlets(nint Buffer, uint Count, uint VertexBase, uint PrimitiveBase, uint SoleCounts);

    private readonly record struct Key(
        ulong Address, uint IndexCount, bool Index32, uint MaxVertices, uint MaxPrimitives);

    // One built version of a key's index range.
    private sealed class Entry
    {
        public required Key Key;
        public required nint Buffer;
        public required nint Contents;
        public required ulong Bytes;
        public required ulong Hash;
        public required uint Count;
        public required uint VertexBase;
        public required uint PrimitiveBase;
        public required uint SoleCounts;
        public ulong ValidatedSerial;
        public ulong AheadSerial;
        // The emulator's own stores (_hostWrites) this version was compared with guest memory behind.
        public long HostWritesSeen;
        public ulong LastUsedSerial;
        public ulong LastUsedTick;

        public Meshlets Meshlets => new(Buffer, Count, VertexBase, PrimitiveBase, SoleCounts);
    }

    // The versions a key holds: content that cycles through a few index patterns at one range
    // (meshes taking turns in a transient slot) finds its earlier meshlets again by full-range
    // hash instead of rebuilding them. Validated is the version the last hash matched or built,
    // the one the same-submission skip hands back.
    private sealed class Slot
    {
        public readonly List<Entry> Versions = new(MaxVersionsPerKey);
        public Entry? Validated;
    }

    private const int MaxVersionsPerKey = 4;

    // The hashes each key was built from, newest last, kept past the entry's removal so a rebuild
    // can tell content the key had before from content it never had. Diagnostic only.
    private sealed class HashRing
    {
        private readonly ulong[] _hashes = new ulong[HashHistoryDepth];
        private int _count;
        private int _next;

        public bool Contains(ulong hash)
        {
            for (var i = 0; i < _count; i++)
            {
                if (_hashes[i] == hash)
                {
                    return true;
                }
            }

            return false;
        }

        public void Add(ulong hash)
        {
            _hashes[_next] = hash;
            _next = (_next + 1) % HashHistoryDepth;
            _count = Math.Min(_count + 1, HashHistoryDepth);
        }
    }

    private const int HashHistoryDepth = 8;
    private const int HashHistoryKeyLimit = 4096;
    private const int TraceLineLimit = 200;

    private static readonly bool Disabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_MESHLETS") == "0";

    // SHARPEMU_METAL_MESHLET_TRACE=1 prints one [METAL-V2][MESHLET] build line per build, the first
    // TraceLineLimit of them: address, index count and width, reason, old and new hash, serial.
    private static readonly bool TraceBuilds =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_MESHLET_TRACE") == "1";

    // SHARPEMU_METAL_MESHLET_VERSIONS=0 keeps one version per key, replaced on every change.
    // SHARPEMU_METAL_MESHLET_POOL=0 creates a buffer per build and releases it when its entry goes,
    // each a change of the resident list, as before.
    private static readonly bool DefaultPool =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_MESHLET_POOL");

    // Pooled buffers come in quarter steps of a power of two, from MinPooledBytes, so a rebuild
    // of about the same size finds a free buffer of its class; free buffers past PoolBudgetBytes
    // are released.
    private const ulong MinPooledBytes = 4 * 1024;
    private const ulong PoolBudgetBytes = 32UL * 1024 * 1024;

    private static readonly int DefaultMaxVersions =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_MESHLET_VERSIONS") ? MaxVersionsPerKey : 1;

    private readonly MetalGuestMemory _guestMemory;
    private readonly ICpuMemory _memory;
    private readonly HostWriteStamps _hostWrites = new();
    private readonly Dictionary<Key, Slot> _slots = [];
    private readonly int _maxVersions;
    private int _versionCount;
    private readonly byte[] _chunk = new byte[HashChunkBytes];
    private readonly MeshletChunkBuilder _builder;
    private readonly System.IO.Hashing.XxHash3 _hasher = new();
    private uint[] _indices = [];
    private readonly List<(nint Buffer, nint Contents, ulong Bytes, ulong Serial)> _retired = [];
    private readonly bool _pool;
    // Free buffers by capacity: their last use completed, they stay resident, nothing reads them.
    private readonly Dictionary<ulong, Stack<(nint Buffer, nint Contents)>> _free = [];
    private ulong _freeBytes;
    private readonly Dictionary<Key, HashRing> _history = [];
    // The keys whose build did not fit under _overBudgetSerial: not hashed, read and built again for it.
    private readonly HashSet<Key> _overBudget = [];
    private ulong _overBudgetSerial;
    private int _traceLines;
    private ulong _bytes;
    private ulong _tick;

    private long _draws;
    private readonly long[] _fallbacks = new long[Enum.GetValues<Fallback>().Length];
    private long _buildTicks;
    private long _hashTicks;
    private long _builds;
    private long _validationsSkipped;
    private readonly long[] _buildsBy = new long[Enum.GetValues<BuildReason>().Length];
    private long _hashBytes;
    private long _buildBytes;
    private long _readTicks;
    private long _builderTicks;
    private long _allocTicks;
    // Builds split into chunks (MeshletChunkBuilder), those no other thread took a chunk of, and what the chunks cost.
    private long _chunkedBuilds;
    private long _unhelpedBuilds;
    private long _chunks;
    private long _helpedChunks;
    private long _helperNanoseconds;
    private long _mergeTicks;
    private long _evictions;
    private long _versionHits;
    private long _poolHits;
    private long _residentChurn;

    /// <param name="crew">The threads that share the build of a large range; the caller's to end.</param>
    /// <param name="maxVersions">Versions kept per key, 1 to 4; the env setting when null.</param>
    /// <param name="pool">Whether buffers are pooled; the env setting when null.</param>
    public MetalMeshletCache(
        MetalGuestMemory guestMemory, ICpuMemory memory, MetalCompareCrew crew, int? maxVersions = null, bool? pool = null)
    {
        _builder = new MeshletChunkBuilder(crew);
        _pool = pool ?? DefaultPool;
        _guestMemory = guestMemory;
        _memory = memory;
        _maxVersions = Math.Clamp(maxVersions ?? DefaultMaxVersions, 1, MaxVersionsPerKey);
    }

    public static bool IsDisabled => Disabled;

    public void NoteFallback(Fallback reason) => _fallbacks[(int)reason]++;

    /// <summary>The emulator stores these guest bytes on the CPU at this point of the stream: a small copy or fill, or a
    /// packet of a queue that writes as it is parsed. No recorded write names them, so a draw behind it has to look at the
    /// range again even under the submission that already did.</summary>
    public void OnHostWrite(ulong address, ulong size) => _hostWrites.Note(address, size);

    /// <summary>Returns the meshlets of the index range, building them when the range is new
    /// or its bytes changed. The caller has already established that the draw is eligible
    /// (indexed triangle list, a guest-backed index buffer no GPU work is writing).</summary>
    /// <param name="ahead">The draw is only expected, so the guest may still write the range before it submits it: the
    /// answer holds for other expected draws of the submission, and the draw itself has to ask again.</param>
    public bool TryGet(
        ulong rangeAddress,
        uint indexCount,
        bool index32,
        uint maxVertices,
        uint maxPrimitives,
        ulong submissionSerial,
        ulong completedSerial,
        out Meshlets meshlets,
        bool ahead = false)
    {
        meshlets = default;
        ReleaseRetired(completedSerial);
        var elementBytes = index32 ? 4UL : 2UL;
        var rangeBytes = indexCount * elementBytes;
        var key = new Key(rangeAddress, indexCount, index32, maxVertices, maxPrimitives);

        // An entry a draw already validated under this submission is not hashed again: the guest
        // does not rewrite an index range before the draw that reads it has run, and
        // hashing the bytes on every use was the cost that mattered (tens of milliseconds a
        // frame on the worker). Ranges the GPU writes never get here; the ones the emulator
        // stored into for the stream since are hashed.
        var hostWrites = _hostWrites.Ordinal;
        _slots.TryGetValue(key, out var slot);
        if (slot?.Validated is { } validated &&
            (validated.ValidatedSerial == submissionSerial || (ahead && validated.AheadSerial == submissionSerial)) &&
            !_hostWrites.WrittenSince(rangeAddress, rangeBytes, validated.HostWritesSeen))
        {
            Touch(validated, submissionSerial);
            meshlets = validated.Meshlets;
            _draws += ahead ? 0 : 1;
            _validationsSkipped++;
            return true;
        }

        if (_overBudgetSerial == submissionSerial && _overBudget.Contains(key))
        {
            NoteFallback(Fallback.OverBudget);
            return false;
        }

        var hashStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        if (!TryHash(rangeAddress, rangeBytes, out var hash))
        {
            NoteFallback(Fallback.Unreadable);
            return false;
        }

        _hashTicks += System.Diagnostics.Stopwatch.GetTimestamp() - hashStarted;
        _hashBytes += (long)rangeBytes;

        // Only a version built from bytes with this full-range hash is handed back.
        var oldHash = 0UL;
        if (slot is not null)
        {
            foreach (var version in slot.Versions)
            {
                if (version.Hash != hash)
                {
                    continue;
                }

                if (version != slot.Validated)
                {
                    // A hit one version per key would have rebuilt.
                    _versionHits++;
                }

                slot.Validated = version;
                Validate(version);
                Touch(version, submissionSerial);
                meshlets = version.Meshlets;
                _draws += ahead ? 0 : 1;
                return true;
            }

            oldHash = slot.Validated?.Hash ?? 0;
            if (slot.Versions.Count >= _maxVersions)
            {
                // The least recently used version makes way; it is released once its last use completes.
                var oldest = slot.Versions[0];
                foreach (var version in slot.Versions)
                {
                    if (version.LastUsedTick < oldest.LastUsedTick)
                    {
                        oldest = version;
                    }
                }

                Remove(oldest);
            }
        }

        var buildStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        // The entry goes by the hash of the bytes it is built from, read here: the guest may have written the range since
        // the hash above when the draw is one it has not submitted yet.
        // The index words and the build lists are scratch reused across rebuilds: a dynamic
        // index range is rebuilt every frame, and arrays of its size went to the LOH each time.
        if (_indices.Length < indexCount)
        {
            _indices = new uint[Math.Max(indexCount, (uint)Math.Min((ulong)_indices.Length * 2, int.MaxValue / sizeof(uint)))];
        }

        var indices = _indices.AsSpan(0, (int)indexCount);
        if (index32)
        {
            if (!_memory.TryRead(rangeAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(indices)))
            {
                NoteFallback(Fallback.Unreadable);
                return false;
            }

            hash = HashOf(System.Runtime.InteropServices.MemoryMarshal.AsBytes(indices));
        }
        else
        {
            // The 16-bit indices are read into the back half of the words and widened in
            // place front to back: word i is written after halfword i, which it never overtakes.
            var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<uint, ushort>(indices)[(int)indexCount..];
            if (!_memory.TryRead(rangeAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(halves)))
            {
                NoteFallback(Fallback.Unreadable);
                return false;
            }

            hash = HashOf(System.Runtime.InteropServices.MemoryMarshal.AsBytes(halves));
            for (var i = 0; i < indices.Length; i++)
            {
                indices[i] = halves[i];
            }
        }

        var readDone = System.Diagnostics.Stopwatch.GetTimestamp();
        var built = _builder;
        built.Build(_indices, (int)indexCount, maxVertices, maxPrimitives, SharpEmu.HLE.Diagnostics.LiveSwitches.MeshletBuildThreads.Value);
        var builderDone = System.Diagnostics.Stopwatch.GetTimestamp();
        // Counted before there is room for it: a build refused below has cost the same.
        NoteBuild(key, hash, oldHash, submissionSerial);
        _builds++;
        _buildBytes += (long)rangeBytes;
        _readTicks += readDone - buildStarted;
        _builderTicks += builderDone - readDone;
        if (built.ChunkCount > 1)
        {
            _chunkedBuilds++;
            _unhelpedBuilds += built.HelpedChunks == 0 ? 1 : 0;
            _chunks += built.ChunkCount;
            _helpedChunks += built.HelpedChunks;
            _helperNanoseconds += built.HelperNanoseconds;
        }

        var wordCount = built.WordCount;
        var size = _pool ? SizeClass((ulong)wordCount * sizeof(uint)) : (ulong)wordCount * sizeof(uint);
        if (!MakeRoom(size, completedSerial))
        {
            if (_overBudgetSerial != submissionSerial)
            {
                _overBudget.Clear();
                _overBudgetSerial = submissionSerial;
            }

            _overBudget.Add(key);
            ReleaseRetired(completedSerial);
            NoteFallback(Fallback.OverBudget);
            NoteBuildEnd();
            return false;
        }

        if (_pool)
        {
            // Entries evicted for room whose last use completed are free for this build.
            ReleaseRetired(completedSerial);
        }

        var buffer = TakeBuffer(size, out var contents);
        var mergeStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        unsafe
        {
            built.CopyTo(new Span<uint>((void*)contents, wordCount));
        }

        if (built.ChunkCount > 1)
        {
            _mergeTicks += System.Diagnostics.Stopwatch.GetTimestamp() - mergeStarted;
        }

        var entry = new Entry
        {
            Key = key,
            Buffer = buffer,
            Contents = contents,
            Bytes = size,
            Hash = hash,
            Count = built.MeshletCount,
            VertexBase = built.VertexBase,
            PrimitiveBase = built.PrimitiveBase,
            SoleCounts = built.SoleCounts,
        };
        Validate(entry);
        // MakeRoom may have evicted the key's last version, so the slot is looked up again.
        if (!_slots.TryGetValue(key, out slot))
        {
            slot = new Slot();
            _slots[key] = slot;
        }

        slot.Versions.Add(entry);
        slot.Validated = entry;
        _versionCount++;
        _bytes += size;
        Touch(entry, submissionSerial);
        NoteBuildEnd();
        _draws += ahead ? 0 : 1;
        meshlets = entry.Meshlets;
        return true;

        void NoteBuildEnd()
        {
            var buildDone = System.Diagnostics.Stopwatch.GetTimestamp();
            _buildTicks += buildDone - buildStarted;
            _allocTicks += buildDone - builderDone;
        }

        void Validate(Entry validatedNow)
        {
            validatedNow.HostWritesSeen = hostWrites;
            if (ahead)
            {
                validatedNow.AheadSerial = submissionSerial;
            }
            else
            {
                validatedNow.ValidatedSerial = submissionSerial;
            }
        }
    }

    // Counts the build by reason (and traces it) against the key's hash history.
    private void NoteBuild(Key key, ulong hash, ulong oldHash, ulong serial)
    {
        BuildReason reason;
        if (!_history.TryGetValue(key, out var ring))
        {
            if (_history.Count >= HashHistoryKeyLimit)
            {
                _history.Clear();
            }

            ring = new HashRing();
            _history[key] = ring;
            reason = BuildReason.New;
        }
        else
        {
            reason = ring.Contains(hash) ? BuildReason.Recurring : BuildReason.Changed;
        }

        if (reason != BuildReason.Recurring)
        {
            ring.Add(hash);
        }

        _buildsBy[(int)reason]++;
        if (TraceBuilds && _traceLines < TraceLineLimit)
        {
            _traceLines++;
            Console.Error.WriteLine(
                $"[METAL-V2][MESHLET] build address=0x{key.Address:X} count={key.IndexCount} bits={(key.Index32 ? 32 : 16)} " +
                $"reason={reason.ToString().ToLowerInvariant()} old_hash=0x{oldHash:X16} new_hash=0x{hash:X16} serial={serial}");
        }
    }

    /// <summary>Builds counted in this window for <paramref name="reason"/>.</summary>
    internal long Builds(BuildReason reason) => _buildsBy[(int)reason];

    /// <summary>Entries evicted for room in this window.</summary>
    internal long Evictions => _evictions;

    /// <summary>Keys with at least one live version.</summary>
    internal int EntryCount => _slots.Count;

    /// <summary>Live versions over all keys.</summary>
    internal int VersionCount => _versionCount;

    /// <summary>Hits in this window on a version other than the key's last validated one.</summary>
    internal long VersionHits => _versionHits;

    /// <summary>Buffers removed from the cache and waiting for their last use to complete.</summary>
    internal int RetiredCount => _retired.Count;

    /// <summary>Bytes of every meshlet buffer held: cached, retired until their last use completes, and pooled free.</summary>
    internal ulong HeldBytes
    {
        get
        {
            var bytes = _bytes + _freeBytes;
            foreach (var retired in _retired)
            {
                bytes += retired.Bytes;
            }

            return bytes;
        }
    }

    /// <summary>Builds in this window that reused a pooled buffer.</summary>
    internal long PoolHits => _poolHits;

    /// <summary>Meshlet buffers created or released in this window: each changes the resident list.</summary>
    internal long ResidentChurn => _residentChurn;

    /// <summary>The capacity a pooled buffer for <paramref name="bytes"/> has: the next quarter step
    /// of the power of two at or below it, at least <see cref="MinPooledBytes"/>.</summary>
    internal static ulong SizeClass(ulong bytes)
    {
        if (bytes <= MinPooledBytes)
        {
            return MinPooledBytes;
        }

        var step = (1UL << (63 - System.Numerics.BitOperations.LeadingZeroCount(bytes))) / 4;
        return (bytes + step - 1) / step * step;
    }

    // A free pooled buffer of exactly this capacity, else a new one.
    private nint TakeBuffer(ulong bytes, out nint contents)
    {
        if (_pool && _free.TryGetValue(bytes, out var free) && free.TryPop(out var pooled))
        {
            _freeBytes -= bytes;
            _poolHits++;
            contents = pooled.Contents;
            return pooled.Buffer;
        }

        _residentChurn++;
        return _guestMemory.CreateMeshletBuffer(bytes, out contents);
    }

    private void Touch(Entry entry, ulong serial)
    {
        entry.LastUsedSerial = serial;
        entry.LastUsedTick = ++_tick;
    }

    private ulong HashOf(ReadOnlySpan<byte> bytes)
    {
        _hasher.Reset();
        _hasher.Append(bytes);
        return _hasher.GetCurrentHashAsUInt64();
    }

    private bool TryHash(ulong address, ulong bytes, out ulong hash)
    {
        var hasher = _hasher;
        hasher.Reset();
        for (ulong offset = 0; offset < bytes;)
        {
            var count = (int)Math.Min((ulong)_chunk.Length, bytes - offset);
            var span = _chunk.AsSpan(0, count);
            if (!_memory.TryRead(address + offset, span))
            {
                hash = 0;
                return false;
            }

            hasher.Append(span);
            offset += (ulong)count;
        }

        hash = hasher.GetCurrentHashAsUInt64();
        return true;
    }

    // Evicts least-recently-used entries no in-flight submission can still read until the
    // new one fits. False when everything left is still in use.
    private bool MakeRoom(ulong size, ulong completedSerial)
    {
        if (size > BudgetBytes)
        {
            return false;
        }

        while (_bytes + size > BudgetBytes)
        {
            Entry? victim = null;
            foreach (var slot in _slots.Values)
            {
                foreach (var entry in slot.Versions)
                {
                    if (entry.LastUsedSerial <= completedSerial && (victim is null || entry.LastUsedTick < victim.LastUsedTick))
                    {
                        victim = entry;
                    }
                }
            }

            if (victim is null)
            {
                return false;
            }

            Remove(victim);
            _evictions++;
        }

        return true;
    }

    // The buffer may still be bound by recorded work, so it is released only once the
    // serial it was last used under has completed.
    private void Remove(Entry entry)
    {
        var slot = _slots[entry.Key];
        slot.Versions.Remove(entry);
        if (slot.Validated == entry)
        {
            slot.Validated = null;
        }

        if (slot.Versions.Count == 0)
        {
            _slots.Remove(entry.Key);
        }

        _versionCount--;
        _bytes -= entry.Bytes;
        _retired.Add((entry.Buffer, entry.Contents, entry.Bytes, entry.LastUsedSerial));
    }

    // With the pool, a buffer whose last use completed goes back to it, still resident, so the
    // resident list does not change; it is released only when the pool is full.
    private void ReleaseRetired(ulong completedSerial)
    {
        for (var i = _retired.Count - 1; i >= 0; i--)
        {
            var retired = _retired[i];
            if (retired.Serial > completedSerial)
            {
                continue;
            }

            _retired.RemoveAt(i);
            if (_pool && _freeBytes + retired.Bytes <= PoolBudgetBytes)
            {
                if (!_free.TryGetValue(retired.Bytes, out var free))
                {
                    free = new Stack<(nint Buffer, nint Contents)>();
                    _free[retired.Bytes] = free;
                }

                free.Push((retired.Buffer, retired.Contents));
                _freeBytes += retired.Bytes;
                continue;
            }

            _guestMemory.ReleaseMeshletBuffer(retired.Buffer);
            _residentChurn++;
        }
    }

    /// <summary>The window's counters as the PERF line's text, then reset.</summary>
    public string TakeCounters()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var frequency = (double)System.Diagnostics.Stopwatch.Frequency;
        var text =
            $"meshlet_draws={_draws} meshlet_validations_skipped={_validationsSkipped} meshlet_builds={_builds} meshlet_mb={_bytes / (1024 * 1024)} " +
            $"meshlet_build_ms={(_buildTicks * 1000.0 / frequency).ToString("F1", culture)} " +
            $"meshlet_hash_ms={(_hashTicks * 1000.0 / frequency).ToString("F1", culture)} " +
            $"meshlet_fallbacks={string.Join('/', _fallbacks)} " +
            $"meshlet_builds_by=[new={_buildsBy[(int)BuildReason.New]} changed={_buildsBy[(int)BuildReason.Changed]} " +
            $"recurring={_buildsBy[(int)BuildReason.Recurring]}] " +
            $"meshlet_hash_kb={_hashBytes / 1024} meshlet_build_kb={_buildBytes / 1024} " +
            $"meshlet_build_split_ms=[read={Ms(_readTicks)} build={Ms(_builderTicks)} alloc={Ms(_allocTicks)}] " +
            $"meshlet_chunked=[builds={_chunkedBuilds} unhelped={_unhelpedBuilds} chunks={_chunks} helped={_helpedChunks} " +
            $"helper_cpu_ms={(_helperNanoseconds / 1e6).ToString("F2", culture)} merge_ms={Ms(_mergeTicks)}] " +
            $"meshlet_entries={_slots.Count} meshlet_evictions={_evictions} " +
            $"meshlet_version_hits={_versionHits} meshlet_versions={_versionCount} " +
            $"meshlet_pool_hits={_poolHits} meshlet_pool_mb={_freeBytes / (1024 * 1024)} meshlet_resident_churn={_residentChurn}";
        _draws = 0;
        _builds = 0;
        _validationsSkipped = 0;
        _buildTicks = 0;
        _hashTicks = 0;
        Array.Clear(_fallbacks);
        Array.Clear(_buildsBy);
        _hashBytes = 0;
        _buildBytes = 0;
        _readTicks = 0;
        _builderTicks = 0;
        _allocTicks = 0;
        _chunkedBuilds = 0;
        _unhelpedBuilds = 0;
        _chunks = 0;
        _helpedChunks = 0;
        _helperNanoseconds = 0;
        _mergeTicks = 0;
        _evictions = 0;
        _versionHits = 0;
        _poolHits = 0;
        _residentChurn = 0;
        return text;

        string Ms(long ticks) => (ticks * 1000.0 / frequency).ToString("F2", culture);
    }
}
