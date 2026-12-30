// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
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
}
