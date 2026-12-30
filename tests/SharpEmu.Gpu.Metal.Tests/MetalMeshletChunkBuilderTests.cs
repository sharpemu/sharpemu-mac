// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The meshlets of a range built in chunks by several threads (MeshletChunkBuilder) name the triangles of the range, in its
/// order, within the limits, and are the same words for the same chunks whoever built which of them.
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

    // One thread builds the words of MeshletBuilder; chunks hold the same triangles in the same order, in up to
    // (chunks - 1) more meshlets, because each closes its last one.
    [Theory]
    [InlineData((2 * MeshletChunkBuilder.DefaultChunkTriangles) + 1, 3)]
    [InlineData(150_000, 25)]
    public void AChunkedBuildHasTheTrianglesOfAWholeBuildInFewMoreMeshlets(int triangles, int chunks)
    {
        var builder = new MeshletChunkBuilder(_crew);
        var indices = MeshLike(triangles);
        var whole = Build(builder, indices, 64, 126, threads: 1);
        Assert.Equal(MeshletBuilder.Build(indices, 64, 126).Words, whole.Words);
        var chunked = Build(builder, indices, 64, 126, threads: 3);
        Assert.Equal(chunks, builder.ChunkCount);
        output.WriteLine($"whole: {whole.MeshletCount} meshlets, {whole.Words.Length} words; {chunks} chunks: {chunked.MeshletCount} meshlets, {chunked.Words.Length} words");
        Assert.InRange(chunked.MeshletCount, whole.MeshletCount, whole.MeshletCount + (uint)chunks - 1);
        Assert.Equal(MetalMeshletBuilderTests.Reassemble(whole, 64, 126), MetalMeshletBuilderTests.Reassemble(chunked, 64, 126));
    }

    private static uint[] RandomRange(Random random, int triangles)
    {
        var indices = new uint[(triangles * 3) + random.Next(3)];
        var pool = random.Next(4) switch { 0 => 3L, 1 => 70L, 2 => 5000L, _ => 1L + uint.MaxValue };
        for (var at = 0; at < indices.Length; at++)
        {
            indices[at] = random.Next(12) switch
            {
                0 => uint.MaxValue,
                1 => 0,
                2 when at > 0 => indices[at - 1],
                _ => (uint)random.NextInt64(pool),
            };
        }

        return indices;
    }

    private static uint[] Words(MeshletChunkBuilder builder)
    {
        var words = new uint[builder.WordCount];
        Array.Fill(words, 0xDEADBEEF);
        builder.CopyTo(words);
        return words;
    }

    // The words by the definition of the join, from builds of the chunks one after the other.
    private static uint[] JoinOneByOne(uint[] indices, int chunks, uint maxVertices, uint maxPrimitives)
    {
        List<uint> headers = [], vertices = [], primitives = [];
        var triangles = indices.Length / 3;
        for (var chunk = 0; chunk < chunks; chunk++)
        {
            var first = (int)((long)triangles * chunk / chunks);
            var end = (int)((long)triangles * (chunk + 1) / chunks);
            var built = MeshletBuilder.Build(indices.AsSpan(first * 3, (end - first) * 3), maxVertices, maxPrimitives);
            for (var at = 0; at < built.MeshletCount * 4; at += 4)
            {
                headers.Add(built.Words[at] + (uint)vertices.Count);
                headers.Add(built.Words[at + 1] + (uint)primitives.Count);
                headers.Add(built.Words[at + 2] + (uint)first);
                headers.Add(built.Words[at + 3]);
            }

            vertices.AddRange(built.Words[(int)built.VertexBase..(int)built.PrimitiveBase]);
            primitives.AddRange(built.Words[(int)built.PrimitiveBase..]);
        }

        return [.. headers, .. vertices, .. primitives];
    }

    [Fact]
    public void RandomRangesAreTheJoinOfTheirChunks()
    {
        var random = new Random(77);
        for (var round = 0; round < 3000; round++)
        {
            var chunk = random.Next(1, 130);
            var builder = new MeshletChunkBuilder(_crew, chunk);
            var triangles = random.Next(3) == 0 ? (chunk * random.Next(1, 8)) + random.Next(-1, 2) : random.Next(1500);
            var indices = RandomRange(random, triangles);
            var (vertices, primitives) = ((uint)random.Next(0, 300), (uint)random.Next(0, 300));
            builder.Build(indices, indices.Length, vertices, primitives, random.Next(2, 6));
            Assert.InRange(builder.ChunkCount, 1, Math.Max(1, (triangles + chunk - 1) / chunk));
            var words = Words(builder);
            Assert.Equal(JoinOneByOne(indices, builder.ChunkCount, vertices, primitives), words);
            var (limitVertices, limitPrimitives) = (Math.Clamp(vertices, 3, 255), Math.Clamp(primitives, 1, 255));
            Assert.Equal(indices[..(triangles * 3)], MetalMeshletBuilderTests.Reassemble(
                new MeshletBuilder.Result(words, builder.MeshletCount, builder.VertexBase, builder.PrimitiveBase), limitVertices, limitPrimitives));
        }
    }

    // One crew for both of its users in turn, the thread count changed between any two builds, busy cores, and the index
    // words overwritten the moment a build returns: a helper that is still at it would show.
    [Fact]
    public void BuildsAndComparesShareACrewWithoutTouchingEachOther()
    {
        var stop = false;
        var hogs = Enumerable.Range(0, Environment.ProcessorCount).Select(_ =>
        {
            var hog = new Thread(() => { while (!Volatile.Read(ref stop)) Thread.SpinWait(100); }) { IsBackground = true };
            hog.Start();
            return hog;
        }).ToArray();
        try
        {
            var random = new Random(5);
            var builder = new MeshletChunkBuilder(_crew, 400);
            var ranges = Enumerable.Range(0, 6).Select(seed => RandomRange(new Random(seed), 900 + (seed * 1711))).ToArray();
            var expected = ranges.Select(range => JoinOneByOne(range, builder.ChunksOf(range.Length / 3), 64, 126)).ToArray();
            var whole = ranges.Select(range => MeshletBuilder.Build(range, 64, 126).Words).ToArray();
            var held = new byte[64 * 4096];
            random.NextBytes(held);
            var live = new uint[ranges.Max(static range => range.Length)];
            var same = new bool[64];
            var started = Stopwatch.GetTimestamp();
            var rounds = 0;
            for (; rounds < 20_000 && Stopwatch.GetElapsedTime(started).TotalSeconds < 40; rounds++)
            {
                if (random.Next(2) == 0)
                {
                    var copy = (byte[])held.Clone();
                    var changed = random.Next(64);
                    copy[(changed * 4096) + 7] ^= 1;
                    _crew.Run(64, random.Next(5), block =>
                        same[block] = held.AsSpan(block * 4096, 4096).SequenceEqual(copy.AsSpan(block * 4096, 4096)));
                    for (var block = 0; block < 64; block++) Assert.Equal(block != changed, same[block]);
                }

                var at = random.Next(ranges.Length);
                var threads = random.Next(1, 6);
                ranges[at].CopyTo(live, 0);
                builder.Build(live, ranges[at].Length, 64, 126, threads);
                Array.Fill(live, 0xCCCCCCCC);
                Assert.True((threads == 1 ? whole : expected)[at].AsSpan().SequenceEqual(Words(builder)), $"round={rounds} range={at} threads={threads}");
            }

            output.WriteLine($"{rounds} rounds");
        }
        finally
        {
            Volatile.Write(ref stop, true);
            foreach (var hog in hogs) hog.Join();
        }
    }

    [Fact]
    public void ACrewThatEndsDuringABuildLeavesTheRestToTheWorker()
    {
        var indices = RandomRange(new Random(3), 60_000);
        var expected = JoinOneByOne(indices, 60, 64, 126);
        for (var round = 0; round < 300; round++)
        {
            var crew = new MetalCompareCrew("ending crew");
            var builder = new MeshletChunkBuilder(crew, 1000);
            builder.Build(indices, indices.Length, 64, 126, 5);
            using var go = new ManualResetEventSlim();
            var ender = new Thread(() => { go.Wait(); Thread.SpinWait(round * 20); crew.Dispose(); });
            ender.Start();
            go.Set();
            builder.Build(indices, indices.Length, 64, 126, 5);
            var words = Words(builder);
            ender.Join();
            Assert.True(expected.AsSpan().SequenceEqual(words), $"round={round}");
        }
    }

    // The crew's other user after a build by more threads than it asks for: those still awake have no place in its job.
    [Fact]
    public void ACompareAfterABuildByMoreThreadsHasNoMoreHelpersThanItAskedFor()
    {
        var builder = new MeshletChunkBuilder(_crew, chunkTriangles: 200);
        var indices = MeshLike(5_000);
        var most = 0;
        for (var round = 0; round < 1000; round++)
        {
            var threads = new System.Collections.Concurrent.ConcurrentDictionary<int, bool>();
            builder.Build(indices, indices.Length, 64, 126, threads: 1 + MetalCompareCrew.MaxHelpers);
            _crew.Run(32, 1, _ =>
            {
                threads.TryAdd(Environment.CurrentManagedThreadId, true);
                Thread.SpinWait(500);
            });
            most = Math.Max(most, threads.Count);
        }

        output.WriteLine($"asked for 1 helper, up to {most} threads took blocks");
        Assert.InRange(most, 1, 2);
    }

    [Fact]
    public void TheSameChunksBuildTheSameWordsWithTwoThreadsOrMore()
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
