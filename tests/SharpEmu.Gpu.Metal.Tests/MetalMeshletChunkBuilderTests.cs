// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The meshlets of a range built in chunks by several threads (MeshletChunkBuilder) name the triangles of the range, in its
/// order, within the limits, and are the same words whoever built which chunk.
/// </summary>
public sealed class MetalMeshletChunkBuilderTests(ITestOutputHelper output) : IDisposable
{
    private const int ChunkTriangles = 100;

    private readonly MetalCompareCrew _crew = new("meshlet test crew");

    public void Dispose() => _crew.Dispose();

    // The rows of a grid as a mesh tool lists them: neighbouring triangles share vertices, every vertex is used by up to six.
    internal static uint[] MeshLike(int triangles, uint vertexLimit = ushort.MaxValue)
    {
        const uint Width = 61;
        var indices = new uint[triangles * 3];
        for (var triangle = 0; triangle < triangles; triangle++)
        {
            var cell = (uint)(triangle / 2);
            var a = cell % (vertexLimit - Width - 1);
            var (b, c, d) = (a + 1, a + Width, a + Width + 1);
            (indices[triangle * 3], indices[(triangle * 3) + 1], indices[(triangle * 3) + 2]) = (triangle & 1) == 0 ? (a, b, c) : (b, d, c);
        }

        return indices;
    }

    private static uint[] Scattered(int indices, int seed, uint vertices)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, indices).Select(_ => (uint)random.NextInt64(vertices))];
    }

    private static MeshletBuilder.Result Build(MeshletChunkBuilder builder, uint[] indices, uint maxVertices, uint maxPrimitives, int threads)
    {
        builder.Build(indices, indices.Length, maxVertices, maxPrimitives, threads);
        var words = new uint[builder.WordCount];
        // What the buffer held before is written over, all of it.
        Array.Fill(words, 0xDEADBEEF);
        builder.CopyTo(words);
        return new MeshletBuilder.Result(words, builder.MeshletCount, builder.VertexBase, builder.PrimitiveBase);
    }

    // Ranges below a chunk, of up to two (built whole), of whole chunks and ending inside one, with and without a ragged tail.
    [Theory]
    [InlineData(30u, 10u)]
    [InlineData(32u, 32u)]
    [InlineData(64u, 126u)]
    [InlineData(128u, 256u)]
    [InlineData(255u, 255u)]
    [InlineData(3u, 1u)]
    public void AChunkedBuildNamesTheTrianglesOfTheRangeInOrder(uint maxVertices, uint maxPrimitives)
    {
        var builder = new MeshletChunkBuilder(_crew, ChunkTriangles);
        int[] triangleCounts = [0, 1, 99, 100, 101, 199, 200, 201, 1000, 1037, 5000, 250];
        foreach (var triangles in triangleCounts)
        foreach (var ragged in (int[])[0, 1, 2])
        foreach (var indices in (uint[][])[
            [.. MeshLike(triangles), .. Enumerable.Range(0, ragged).Select(value => (uint)value)],
            Scattered((triangles * 3) + ragged, triangles, vertices: 200),
            Scattered((triangles * 3) + ragged, triangles, vertices: uint.MaxValue)])
        {
            var whole = Build(builder, indices, maxVertices, maxPrimitives, threads: 1);
            Assert.Equal(1, builder.ChunkCount);
            Assert.Equal(MeshletBuilder.Build(indices, maxVertices, maxPrimitives).Words, whole.Words);

            var chunked = Build(builder, indices, maxVertices, maxPrimitives, threads: 3);
            Assert.Equal(triangles <= 2 * ChunkTriangles ? 1 : (triangles + ChunkTriangles - 1) / ChunkTriangles, builder.ChunkCount);
            Assert.Equal(indices[..(triangles * 3)], MetalMeshletBuilderTests.Reassemble(chunked, maxVertices, maxPrimitives));
            Assert.InRange(chunked.MeshletCount, whole.MeshletCount, whole.MeshletCount + (uint)builder.ChunkCount - 1);
            if (builder.ChunkCount == 1)
            {
                Assert.Equal(whole.Words, chunked.Words);
            }
        }
    }

    [Fact]
    public void TheSameRangeBuildsTheSameWordsWithAnyNumberOfThreads()
    {
        var indices = Scattered(3 * 5021, seed: 5, vertices: 900);
        var builder = new MeshletChunkBuilder(_crew, ChunkTriangles);
        var expected = Build(builder, indices, 64, 126, threads: 2);
        for (var round = 0; round < 200; round++)
        {
            var built = Build(builder, indices, 64, 126, threads: 2 + (round % MetalCompareCrew.MaxHelpers));
            Assert.Equal(expected.Words, built.Words);
            Assert.Equal((expected.MeshletCount, expected.VertexBase, expected.PrimitiveBase), (built.MeshletCount, built.VertexBase, built.PrimitiveBase));
        }
    }

    // One meshlet's counts let small instances share a threadgroup: a range of several chunks never has only one.
    [Fact]
    public void OnlyARangeOfOneMeshletHasSoleCounts()
    {
        var builder = new MeshletChunkBuilder(_crew, ChunkTriangles);
        _ = Build(builder, MeshLike(4), 64, 126, threads: 3);
        Assert.Equal(1u, builder.MeshletCount);
        Assert.Equal(4u, builder.SoleCounts >> 16);
        _ = Build(builder, MeshLike(250), 255, 255, threads: 3);
        Assert.Equal(3, builder.ChunkCount);
        Assert.Equal(0u, builder.SoleCounts);
    }

    [Fact]
    public void TheHelpersAreCountedAndTheirAbsenceShows()
    {
        var indices = MeshLike(60_000);
        var builder = new MeshletChunkBuilder(_crew, chunkTriangles: 2_000);
        var helped = 0;
        for (var round = 0; round < 200 && helped == 0; round++)
        {
            _ = Build(builder, indices, 64, 126, threads: 3);
            helped = builder.HelpedChunks;
        }

        Assert.True(helped > 0, "no helper ever took a chunk");
        Assert.True(builder.HelperNanoseconds > 0);

        // A crew that has ended leaves every chunk to the caller.
        var ended = new MetalCompareCrew("ended crew");
        ended.Dispose();
        builder = new MeshletChunkBuilder(ended, chunkTriangles: 2_000);
        var alone = Build(builder, indices, 64, 126, threads: 3);
        Assert.Equal((30, 0, 0L), (builder.ChunkCount, builder.HelpedChunks, builder.HelperNanoseconds));
        Assert.Equal(indices, MetalMeshletBuilderTests.Reassemble(alone, 64, 126));
    }

    // The scratches are kept: once warm, a build costs the crew's job object and nothing of the range's size.
    [Fact]
    public void AWarmBuildAllocatesNothingOfTheRangesSize()
    {
        var indices = MeshLike(20_000);
        var builder = new MeshletChunkBuilder(_crew, chunkTriangles: 2_000);
        var words = new uint[indices.Length * 2];
        const int Builds = 100;
        for (var build = 0; build < 5; build++)
        {
            builder.Build(indices, indices.Length, 64, 126, threads: 3);
        }

        var before = GC.GetAllocatedBytesForCurrentThread();
        for (var build = 0; build < Builds; build++)
        {
            builder.Build(indices, indices.Length, 64, 126, threads: 3);
            builder.CopyTo(words);
        }

        var bytes = (GC.GetAllocatedBytesForCurrentThread() - before) / Builds;
        Assert.True(bytes <= 64, $"{bytes} bytes a build");
    }

    /// <summary>
    /// SHARPEMU_MESHLET_BUILD_BENCH=&lt;rounds&gt; times the worker's build and copy of a mesh-like list, whole against in
    /// chunks with 2 to 5 threads, for several range and chunk sizes, the arms in ABBA order. Between two builds the thread
    /// spins as long as SHARPEMU_MESHLET_BUILD_BENCH_GAP_US says (10000), so the helpers are asleep as they are in a game.
    /// </summary>
    [Fact]
    public void TheWorkersTimeOfABuildByThreads()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_MESHLET_BUILD_BENCH"), out var rounds) || rounds <= 0)
        {
            return;
        }

        var gap = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_MESHLET_BUILD_BENCH_GAP_US"), out var asked) ? asked : 10_000;
        int[] arms = [1, 2, 3, 4, 5];
        foreach (var (maxVertices, maxPrimitives) in ((uint, uint)[])[(64, 126), (32, 32)])
        foreach (var chunkTriangles in (int[])[4 * 1024, MeshletChunkBuilder.DefaultChunkTriangles, 12 * 1024])
        foreach (var indexCount in (int[])[39_000, 72_000, 150_000, 450_000])
        {
            if (indexCount < 450_000 && maxVertices != 64)
            {
                continue;
            }

            var indices = MeshLike(indexCount / 3);
            var words = new uint[indexCount * 2];
            var builder = new MeshletChunkBuilder(_crew, chunkTriangles);
            var build = arms.Select(_ => new List<double>()).ToArray();
            var merge = arms.Select(_ => new List<double>()).ToArray();
            var helper = new double[arms.Length];
            var unhelped = new int[arms.Length];
            var chunks = 1;
            for (var round = -4; round < rounds; round++)
            for (var at = 0; at < arms.Length; at++)
            {
                var arm = (round & 1) == 0 ? at : arms.Length - 1 - at;
                var ready = Stopwatch.GetTimestamp() + (gap * Stopwatch.Frequency / 1_000_000);
                while (Stopwatch.GetTimestamp() < ready) Thread.SpinWait(20);
                var started = Stopwatch.GetTimestamp();
                builder.Build(indices, indexCount, maxVertices, maxPrimitives, arms[arm]);
                var built = Stopwatch.GetTimestamp();
                builder.CopyTo(words);
                var merged = Stopwatch.GetTimestamp();
                if (round < 0) continue;
                build[arm].Add((built - started) * 1e6 / Stopwatch.Frequency);
                merge[arm].Add((merged - built) * 1e6 / Stopwatch.Frequency);
                helper[arm] += builder.HelperNanoseconds / 1e3 / rounds;
                unhelped[arm] += builder.ChunkCount > 1 && builder.HelpedChunks == 0 ? 1 : 0;
                chunks = Math.Max(chunks, builder.ChunkCount);
            }

            static double At(List<double> values, double part) => values.Order().ElementAt((int)((values.Count - 1) * part));
            output.WriteLine($"{indexCount} indices, limits {maxVertices}/{maxPrimitives}, {chunks} chunks of up to {chunkTriangles} triangles:");
            for (var arm = 0; arm < arms.Length; arm++)
            {
                output.WriteLine($"  threads {arms[arm]}: build median {At(build[arm], 0.5):F1} us, p25 {At(build[arm], 0.25):F1}, p90 {At(build[arm], 0.9):F1}; " +
                    $"copy median {At(merge[arm], 0.5):F1}; helper cpu {helper[arm]:F1}; unhelped {unhelped[arm]} of {rounds}");
            }
        }
    }
}
