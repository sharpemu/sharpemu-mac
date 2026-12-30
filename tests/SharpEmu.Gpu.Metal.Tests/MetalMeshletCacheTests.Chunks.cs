// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Tests.Shared;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The cache with ranges large enough to be built in chunks (MeshletChunkBuilder, SHARPEMU_METAL_MESHLET_BUILD_THREADS).
public sealed unsafe partial class MetalMeshletCacheTests
{
    [Theory]
    [InlineData(true, 3)]
    [InlineData(false, 3)]
    [InlineData(true, 1)]
    [InlineData(false, 1)]
    public void ALargeRangeThatChangesIsBuiltFromItsNewBytes(bool index32, int threads)
    {
        if (!RequireDevice()) return;
        var set = LiveSwitches.MeshletBuildThreads.Value;
        LiveSwitches.MeshletBuildThreads.SetNow(threads);
        try
        {
            using var rig = new Rig(maxVersions: 1, pool: true);
            const int Triangles = (3 * MeshletChunkBuilder.DefaultChunkTriangles) + 517;
            for (var serial = 1UL; serial <= 6; serial++)
            {
                var random = new Random((int)serial);
                var indices = MetalMeshletChunkBuilderTests.MeshLike(Triangles);
                for (var change = 0; change < 5000; change++)
                {
                    indices[random.Next(indices.Length)] = (uint)random.Next(ushort.MaxValue);
                }

                if (index32) rig.Write(indices); else rig.Write16(indices);
                var meshlets = rig.Get((uint)indices.Length, serial, serial - 1, index32: index32);
                var result = new MeshletBuilder.Result(Words(meshlets, Triangles), meshlets.Count, meshlets.VertexBase, meshlets.PrimitiveBase);
                Assert.Equal(indices, MetalMeshletBuilderTests.Reassemble(result, MaxVertices, MaxPrimitives));
            }

            var counters = rig.Cache.TakeCounters();
            Assert.Contains("meshlet_builds=6 ", counters);
            Assert.Contains(threads == 1 ? "meshlet_chunked=[builds=0 unhelped=0 chunks=0 " : "meshlet_chunked=[builds=6 ", counters);
            Assert.Contains(threads == 1 ? " chunks=0 " : " chunks=24 ", counters);
        }
        finally
        {
            LiveSwitches.MeshletBuildThreads.SetNow(set);
        }
    }

    [Theory]
    [InlineData((2 * MeshletChunkBuilder.DefaultChunkTriangles) - 1, 1)]
    [InlineData(2 * MeshletChunkBuilder.DefaultChunkTriangles, 1)]
    [InlineData((2 * MeshletChunkBuilder.DefaultChunkTriangles) + 1, 3)]
    [InlineData(3 * MeshletChunkBuilder.DefaultChunkTriangles, 3)]
    [InlineData((3 * MeshletChunkBuilder.DefaultChunkTriangles) + 1, 4)]
    public void TheLimitsOfAChunkedBuildAndTheSwitchBetweenBuilds(int triangles, int chunks)
    {
        if (!RequireDevice()) return;
        var set = LiveSwitches.MeshletBuildThreads.Value;
        try
        {
            using var rig = new Rig(maxVersions: 1, pool: true);
            var serial = 0UL;
            foreach (var threads in (int[])[3, 1, 5, 2, 1, 4])
            {
                LiveSwitches.MeshletBuildThreads.SetNow(threads);
                serial++;
                var indices = MetalMeshletChunkBuilderTests.MeshLike(triangles);
                indices[0] = (uint)serial;
                rig.Write(indices);
                var meshlets = rig.Get((uint)indices.Length, serial, serial - 1);
                if (threads == 1 || chunks == 1)
                {
                    AssertBuiltFrom(indices, meshlets);
                }

                var result = new MeshletBuilder.Result(Words(meshlets, triangles), meshlets.Count, meshlets.VertexBase, meshlets.PrimitiveBase);
                Assert.Equal(indices, MetalMeshletBuilderTests.Reassemble(result, MaxVertices, MaxPrimitives));
                Assert.Contains(
                    threads == 1 || chunks == 1 ? "meshlet_chunked=[builds=0 unhelped=0 chunks=0 helped=0 " : "meshlet_chunked=[builds=1 ",
                    rig.Cache.TakeCounters());
            }
        }
        finally
        {
            LiveSwitches.MeshletBuildThreads.SetNow(set);
        }
    }

    // The guest rewrites the range all the time: what comes back is one consistent list of indices, each of them old or new.
    [Fact]
    public void AGuestThatWritesDuringTheBuildGetsWholeTriangles()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(maxVersions: 1, pool: true);
        const int Triangles = 5 * MeshletChunkBuilder.DefaultChunkTriangles;
        var before = MetalMeshletChunkBuilderTests.MeshLike(Triangles);
        var after = before.Select(static index => index + 100_000).ToArray();
        rig.Write(before);
        var stop = false;
        var guest = new Thread(() =>
        {
            for (var round = 0; !Volatile.Read(ref stop); round++)
            {
                rig.Write((round & 1) == 0 ? after : before);
                GcSafePoint.Poll();
            }
        });
        guest.Start();
        try
        {
            for (var serial = 1UL; serial <= 200; serial++)
            {
                var meshlets = rig.Get(Triangles * 3, serial, serial - 1);
                var result = new MeshletBuilder.Result(Words(meshlets, Triangles), meshlets.Count, meshlets.VertexBase, meshlets.PrimitiveBase);
                var built = MetalMeshletBuilderTests.Reassemble(result, MaxVertices, MaxPrimitives);
                for (var at = 0; at < built.Length; at++)
                {
                    Assert.True(built[at] == before[at] || built[at] == after[at], $"serial={serial} at={at} index={built[at]}");
                }
            }
        }
        finally
        {
            Volatile.Write(ref stop, true);
            guest.Join();
        }
    }

    private static readonly System.Reflection.FieldInfo BuilderField = typeof(MetalMeshletCache).GetField(
        "_builder", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;

    private static double ChunkedCounter(string counters, string name)
    {
        var chunked = System.Text.RegularExpressions.Regex.Match(counters, @"meshlet_chunked=\[([^\]]*)\]").Groups[1].Value;
        var value = chunked.Split(' ').Single(part => part.StartsWith(name + "=", StringComparison.Ordinal))[(name.Length + 1)..];
        return double.Parse(value, System.Globalization.CultureInfo.InvariantCulture);
    }

    // What the performance line says of a window is the sum of what the builder says of its builds, then zero again.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheChunkedCountersAreTheSumsOfTheBuilds(bool helpers)
    {
        if (!RequireDevice()) return;
        var set = LiveSwitches.MeshletBuildThreads.Value;
        LiveSwitches.MeshletBuildThreads.SetNow(3);
        try
        {
            using var rig = new Rig(maxVersions: 1, pool: true);
            if (!helpers) rig.EndCrew();
            var builder = (MeshletChunkBuilder)BuilderField.GetValue(rig.Cache)!;
            var indices = MetalMeshletChunkBuilderTests.MeshLike(5 * MeshletChunkBuilder.DefaultChunkTriangles);
            var (builds, unhelped, chunks, helped, nanoseconds) = (0, 0, 0, 0, 0L);
            // As many as show both a helper's work and the join in hundredths of a millisecond.
            while (builds < 40 || (helpers && nanoseconds < 1_000_000 && builds < 2000))
            {
                indices[0] = (uint)++builds;
                rig.Write(indices);
                _ = rig.Get((uint)indices.Length, (ulong)builds, (ulong)builds - 1);
                unhelped += builder.HelpedChunks == 0 ? 1 : 0;
                chunks += builder.ChunkCount;
                helped += builder.HelpedChunks;
                nanoseconds += builder.HelperNanoseconds;
            }

            var counters = rig.Cache.TakeCounters();
            output.WriteLine(counters);
            Assert.Equal(builds, Counter(counters, "meshlet_builds"));
            Assert.Equal(builds, ChunkedCounter(counters, "builds"));
            Assert.Equal(unhelped, ChunkedCounter(counters, "unhelped"));
            Assert.Equal(5 * builds, chunks);
            Assert.Equal(chunks, ChunkedCounter(counters, "chunks"));
            Assert.Equal(helped, ChunkedCounter(counters, "helped"));
            Assert.Equal(nanoseconds / 1e6, ChunkedCounter(counters, "helper_cpu_ms"), 0.006);
            Assert.True(ChunkedCounter(counters, "merge_ms") > 0);
            if (helpers)
            {
                Assert.True(helped > 0 && nanoseconds >= 1_000_000, "the helpers never took part");
            }
            else
            {
                Assert.Equal((builds, 0, 0L), (unhelped, helped, nanoseconds));
            }

            counters = rig.Cache.TakeCounters();
            Assert.Contains("meshlet_chunked=[builds=0 unhelped=0 chunks=0 helped=0 helper_cpu_ms=0.00 merge_ms=0.00] ", counters);
        }
        finally
        {
            LiveSwitches.MeshletBuildThreads.SetNow(set);
        }
    }

    // A build there is no room for has cost what any other has: it is counted as one, and as over budget.
    [Fact]
    public void AChunkedBuildRefusedForRoomIsCountedLikeAnyOther()
    {
        if (!RequireDevice()) return;
        var set = LiveSwitches.MeshletBuildThreads.Value;
        LiveSwitches.MeshletBuildThreads.SetNow(3);
        try
        {
            using var rig = new Rig(maxVersions: 4, pool: true);
            rig.Write(Big(0), BudgetRange);
            var fit = Fit();
            for (var key = 0; key < fit; key++)
            {
                GetBig(rig, key, (ulong)key + 1, 0);
            }

            var builder = (MeshletChunkBuilder)BuilderField.GetValue(rig.Cache)!;
            _ = rig.Cache.TakeCounters();
            Assert.False(TryGetBig(rig, fit, (ulong)fit + 1, 0, out _));
            Assert.Equal(1, Builds(rig));
            var counters = rig.Cache.TakeCounters();
            output.WriteLine(counters);
            Assert.Contains("meshlet_fallbacks=0/0/0/0/0/1 ", counters);
            Assert.Equal(1, Counter(counters, "meshlet_builds"));
            Assert.Equal(1, ChunkedCounter(counters, "builds"));
            Assert.Equal(49, ChunkedCounter(counters, "chunks"));
            Assert.Equal(builder.HelpedChunks, ChunkedCounter(counters, "helped"));
            Assert.Equal(builder.HelpedChunks == 0 ? 1 : 0, ChunkedCounter(counters, "unhelped"));
            Assert.Equal(builder.HelperNanoseconds / 1e6, ChunkedCounter(counters, "helper_cpu_ms"), 0.006);
            Assert.Equal(0, ChunkedCounter(counters, "merge_ms"));
            Assert.Contains($"meshlet_build_kb={BigIndices * sizeof(uint) / 1024} ", counters);
            Assert.DoesNotContain("meshlet_build_split_ms=[read=0.00 ", counters);

            // The same submission is refused without another build.
            Assert.False(TryGetBig(rig, fit, (ulong)fit + 1, 0, out _));
            Assert.Equal(0, Counter(rig.Cache.TakeCounters(), "meshlet_builds"));
        }
        finally
        {
            LiveSwitches.MeshletBuildThreads.SetNow(set);
        }
    }
}
