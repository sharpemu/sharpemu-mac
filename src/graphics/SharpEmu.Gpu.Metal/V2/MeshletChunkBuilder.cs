// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Builds the meshlets of an index range that is large and changes every frame on several threads: the triangle list is
/// split into chunks at triangle boundaries, each chunk is built like a range of its own (<see cref="MeshletBuilder"/>),
/// and <see cref="CopyTo"/> joins them in index order. The triangles and their order, and so the pixels, are those of a
/// build by one thread; the words are not: each chunk closes its last meshlet, so there are up to (chunks - 1) more
/// meshlets, and those behind the first chunk may begin at other triangles. Where the chunks lie depends on the
/// length of the range alone, never on which thread was there first or how many there are, so every build in chunks gives
/// the same bytes the same words.
/// </summary>
/// <remarks>One thread builds and copies at a time (the GPU worker). A chunk's scratch is touched by the thread that took the
/// chunk, until the crew has said that all are done.</remarks>
internal sealed class MeshletChunkBuilder
{
    /// <summary>The most triangles of a chunk: some 40 us of work, so a helper that wakes late or runs on a slow core
    /// leaves the others to the rest. A range of up to two such chunks is built whole: split in two, one of
    /// 8,000 triangles still took the caller 36 us instead of 48 (M-series, helpers asleep), for 22 us more CPU in all.</summary>
    internal const int DefaultChunkTriangles = 6 * 1024;

    private readonly MetalCompareCrew _crew;
    private readonly int _chunkTriangles;
    private readonly Action<int> _buildChunk;
    private MeshletBuilder.Scratch[] _chunks = [new()];
    private int _count = 1;

    // The build under way, for the threads that share it (BuildChunk).
    private uint[] _indices = [];
    private int _triangles;
    private uint _maxVertices;
    private uint _maxPrimitives;
    private int _caller;
    private int _helpedChunks;
    private long _helperNanoseconds;

    public MeshletChunkBuilder(MetalCompareCrew crew, int chunkTriangles = DefaultChunkTriangles)
    {
        _crew = crew;
        _chunkTriangles = chunkTriangles;
        _buildChunk = BuildChunk;
    }

    /// <summary>The chunks of the last build; 1 when it was built whole, on the calling thread.</summary>
    public int ChunkCount => _count;

    /// <summary>How many of the last build's chunks other threads built.</summary>
    public int HelpedChunks => _helpedChunks;

    /// <summary>The CPU time other threads spent building the last build's chunks.</summary>
    public long HelperNanoseconds => _helperNanoseconds;

    public uint MeshletCount { get; private set; }

    public uint VertexBase => MeshletCount * 4;

    public uint PrimitiveBase { get; private set; }

    /// <summary>The counts word of the only meshlet's header, or 0 with none or several.</summary>
    public uint SoleCounts { get; private set; }

    /// <summary>The number of words <see cref="CopyTo"/> writes.</summary>
    public int WordCount { get; private set; }

    /// <summary>The chunks a range of this many triangles is built in with more than one thread.</summary>
    internal int ChunksOf(int triangles) =>
        triangles <= 2L * _chunkTriangles ? 1 : (int)(((long)triangles + _chunkTriangles - 1) / _chunkTriangles);

    /// <summary>Builds the meshlets of the first <paramref name="indexCount"/> indices, replacing the build before.</summary>
    /// <param name="threads">How many threads may take part, the calling one included; 1 builds the range whole.</param>
    public void Build(uint[] indices, int indexCount, uint maxVertices, uint maxPrimitives, int threads)
    {
        _triangles = indexCount / 3;
        _count = threads > 1 ? ChunksOf(_triangles) : 1;
        _helpedChunks = 0;
        _helperNanoseconds = 0;
        if (_chunks.Length < _count)
        {
            var held = _chunks.Length;
            Array.Resize(ref _chunks, _count);
            for (var chunk = held; chunk < _count; chunk++)
            {
                _chunks[chunk] = new MeshletBuilder.Scratch();
            }
        }

        if (_count == 1)
        {
            MeshletBuilder.BuildInto(indices.AsSpan(0, indexCount), maxVertices, maxPrimitives, _chunks[0]);
        }
        else
        {
            _indices = indices;
            _maxVertices = maxVertices;
            _maxPrimitives = maxPrimitives;
            _caller = Environment.CurrentManagedThreadId;
            _crew.Run(_count, threads - 1, _buildChunk);
            _indices = [];
        }

        uint meshlets = 0;
        int vertices = 0, words = 0;
        for (var chunk = 0; chunk < _count; chunk++)
        {
            var built = _chunks[chunk];
            meshlets += built.MeshletCount;
            vertices += built.VertexList.Count;
            words += built.WordCount;
        }

        MeshletCount = meshlets;
        PrimitiveBase = (meshlets * 4) + (uint)vertices;
        SoleCounts = _count == 1 ? _chunks[0].SoleCounts : 0;
        WordCount = words;
    }

    private int FirstTriangle(int chunk) => (int)((long)_triangles * chunk / _count);

    private void BuildChunk(int chunk)
    {
        var helps = Environment.CurrentManagedThreadId != _caller;
        var started = helps ? SharpEmu.HLE.DsTrace.DsTrace.SelfCpuNs() : 0;
        var first = FirstTriangle(chunk);
        MeshletBuilder.BuildInto(
            _indices.AsSpan(first * 3, (FirstTriangle(chunk + 1) - first) * 3), _maxVertices, _maxPrimitives, _chunks[chunk]);
        if (helps)
        {
            Interlocked.Increment(ref _helpedChunks);
            Interlocked.Add(ref _helperNanoseconds, (long)(SharpEmu.HLE.DsTrace.DsTrace.SelfCpuNs() - started));
        }
    }

    /// <summary>Writes the built buffer: headers, then the vertex list, then the prim list, each chunk's behind those of the
    /// chunks before it and its headers counted on from theirs.</summary>
    public void CopyTo(Span<uint> words)
    {
        var headers = words[..(int)VertexBase];
        var vertices = words[(int)VertexBase..(int)PrimitiveBase];
        var primitives = words[(int)PrimitiveBase..WordCount];
        uint vertexStart = 0, primitiveStart = 0;
        for (var chunk = 0; chunk < _count; chunk++)
        {
            var built = _chunks[chunk];
            var from = CollectionsMarshal.AsSpan(built.Headers);
            var firstTriangle = (uint)FirstTriangle(chunk);
            for (var header = 0; header < from.Length; header += 4)
            {
                headers[header] = from[header] + vertexStart;
                headers[header + 1] = from[header + 1] + primitiveStart;
                headers[header + 2] = from[header + 2] + firstTriangle;
                headers[header + 3] = from[header + 3];
            }

            headers = headers[from.Length..];
            CollectionsMarshal.AsSpan(built.VertexList).CopyTo(vertices[(int)vertexStart..]);
            CollectionsMarshal.AsSpan(built.PrimitiveList).CopyTo(primitives[(int)primitiveStart..]);
            vertexStart += (uint)built.VertexList.Count;
            primitiveStart += (uint)built.PrimitiveList.Count;
        }
    }
}
