// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A mesh draw whose large index range changes between two frames, its meshlets built by one thread or by several
/// (MeshletChunkBuilder): every pixel holds the index in the draw of the last triangle over it, so a triangle that is
/// missing, moved, numbered wrongly or drawn out of order shows.
/// </summary>
public sealed class MetalMeshletChunkDrawTests
{
    private const uint Size = 256;
    private const uint Vertices = 255;
    private const int Triangles = (8 * MeshletChunkBuilder.DefaultChunkTriangles) + 1234;
    private const ulong Target = MetalPassRig.GuestBase;
    private const ulong Indices = MetalPassRig.GuestBase + 0x100000;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private static readonly Gen5MslMeshInfo Mesh = new(
        ThreadsPerThreadgroup: 32, WavesPerThreadgroup: 1, MaxVertices: 32, MaxPrimitives: 32, VerticesPerPrimitive: 3,
        Topology: Gen5MslMeshTopology.Triangle, ThreadgroupMemoryBytes: 0, DrawInfoBufferIndex: 2, IndexBufferIndex: 3,
        ReadsIndexBuffer: true);

    // Vertex v is a point of a grid of Vertices x Vertices. The lines Gen5MslPrimitiveId edits are the translator's.
    private static readonly string MeshSource = $$"""
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5MeshVertex
        {
            float4 sharpemu_position [[position]];
        };

        using Gen5MeshOutput = mesh<Gen5MeshVertex, void, 32, 32, topology::triangle>;

        static inline uint read_index(device const uint* words, bool wide, uint at)
        {
            return wide ? words[at] : (words[at / 2u] >> (16u * (at & 1u))) & 0xFFFFu;
        }

        [[mesh]] void gen5_ms(
            Gen5MeshOutput sharpemu_mesh,
            uint sharpemu_tg_index [[thread_index_in_threadgroup]],
            uint3 group [[threadgroup_position_in_grid]],
            device const uint* info [[buffer(2)]],
            device const uint* index_words [[buffer(3)]],
            device const uint* meshlets [[buffer(4)]])
        {
            const bool shared = info[16] != 0u;
            const uint4 header = shared ? ((device const uint4*)meshlets)[group.x] : uint4(0u);
            const uint first = shared ? header.z : group.x * info[1];
            const uint primitives = shared ? header.w >> 16 : min(info[1], info[15] / 3u - first);
            const uint vertices = shared ? header.w & 0xFFFFu : primitives * 3u;
            const uint sharpemu_mesh_prim_slot = first + sharpemu_tg_index;
            sharpemu_mesh.set_primitive_count(primitives);
            if (sharpemu_tg_index < vertices)
            {
                const uint at = shared ? meshlets[info[17] + header.x + sharpemu_tg_index]
                    : read_index(index_words, info[3] == 2u, info[4] + first * 3u + sharpemu_tg_index);
                const float2 point = float2(at % {{Vertices}}u, at / {{Vertices}}u) / {{(Vertices - 1) / 2}}.0f - 1.0f;
                sharpemu_mesh.set_vertex(sharpemu_tg_index, { float4(point, 0.5f, 1.0f) });
            }

            if (sharpemu_tg_index < primitives)
            {
                const uint lane = sharpemu_tg_index * 3u;
                const uint packed = shared ? meshlets[info[18] + header.y + sharpemu_tg_index]
                    : lane | ((lane + 1u) << 8) | ((lane + 2u) << 16);
                sharpemu_mesh.set_index(lane, packed & 0xFFu);
                sharpemu_mesh.set_index(lane + 1u, (packed >> 8) & 0xFFu);
                sharpemu_mesh.set_index(lane + 2u, (packed >> 16) & 0xFFu);
            }
        }
        """;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARangeBuiltInChunksDrawsWhatOneBuildDraws(bool index32)
    {
        if (!RequireDevice()) return;
        // Two frames, the indices rewritten in place between them: without meshlets, built whole, and built in chunks.
        var plain = Frames(index32, threads: 1, meshlets: false, out _);
        var whole = Frames(index32, threads: 1, meshlets: true, out var wholeCounters);
        Assert.Contains("meshlet_builds=2 ", wholeCounters);
        Assert.Contains("meshlet_chunked=[builds=0 ", wholeCounters);
        Assert.False(plain[0].AsSpan().SequenceEqual(plain[1]), "both frames look the same");
        Assert.All(plain, frame => Assert.True(frame.Count(static pixel => pixel != 0) > Size * Size / 2, "hardly anything is drawn"));
        Assert.All(plain, frame => Assert.True(frame.Distinct().Count() > 10_000, "the picture shows few triangles"));
        AssertSame(plain, whole, "one thread");
        foreach (var threads in (int[])[2, 3, 1 + MetalCompareCrew.MaxHelpers])
        {
            var chunked = Frames(index32, threads, meshlets: true, out var counters);
            Assert.Contains("meshlet_builds=2 ", counters);
            Assert.Contains("meshlet_chunked=[builds=2 ", counters);
            Assert.Contains(" chunks=18 ", counters);
            AssertSame(plain, chunked, $"{threads} threads");
        }
    }

    private static void AssertSame(uint[][] expected, uint[][] drawn, string arm)
    {
        for (var frame = 0; frame < expected.Length; frame++)
        {
            var differ = expected[frame].Zip(drawn[frame]).Count(static pair => pair.First != pair.Second);
            Assert.True(differ == 0, $"{arm}, frame {frame}: {differ} pixels differ");
        }
    }

    // Small triangles at random places, many over others.
    private static uint[] FrameIndices(int frame)
    {
        var random = new Random(100 + frame);
        var indices = new uint[Triangles * 3];
        for (var triangle = 0; triangle < Triangles; triangle++)
        {
            var (x, y) = (random.Next((int)Vertices - 4), random.Next((int)Vertices - 4));
            for (var corner = 0; corner < 3; corner++)
            {
                indices[(triangle * 3) + corner] = (uint)(((y + random.Next(5)) * (int)Vertices) + x + random.Next(5));
            }
        }

        return indices;
    }

    private static uint[][] Frames(bool index32, int threads, bool meshlets, out string counters)
    {
        var set = LiveSwitches.MeshletBuildThreads.Value;
        LiveSwitches.MeshletBuildThreads.SetNow(threads);
        try
        {
            using var rig = new MetalPassRig(Device.Value, 0x400000);
            var target = rig.MakeTarget(Target, GpuFormat.R32Uint, Size, Size);
            var clear = rig.Pipeline([GpuFormat.R32Uint], ["0u"]);
            var plain = rig.PipelineDescription([GpuFormat.R32Uint], ["1u"], meshProgram: (MeshSource, Mesh));
            var pipeline = rig.Host.CreateGraphicsPipeline(rig.PipelineDescription(
                [GpuFormat.R32Uint], ["sharpemu_primitive_id + 1u"], meshProgram: (MeshSource, Mesh), readsPrimitiveId: true, vertexOf: plain));
            var frames = new uint[2][];
            for (var frame = 0; frame < frames.Length; frame++)
            {
                var indices = FrameIndices(frame);
                var bytes = index32
                    ? MemoryMarshal.AsBytes(indices.AsSpan()).ToArray()
                    : MemoryMarshal.AsBytes(indices.Select(static index => checked((ushort)index)).ToArray().AsSpan()).ToArray();
                rig.WriteRaw(Indices, bytes);
                rig.Draw(clear, [target]);
                rig.Draw(
                    pipeline, [target],
                    bind: host =>
                    {
                        ((IRenderHost)host).BindIndexBuffer(
                            host.ObtainBuffer(Indices, (ulong)bytes.Length, isWritten: false), index32 ? GpuIndexType.Uint32 : GpuIndexType.Uint16);
                        if (meshlets) ((IRenderHost)host).NoteIndexSource(Indices, (ulong)bytes.Length);
                    },
                    draw: static host => host.DrawIndexed(Triangles * 3, 1, 0, 0, 0));
                rig.Host.FlushAndWaitForGpu();
                frames[frame] = MemoryMarshal.Cast<byte, uint>(rig.Read(target.Address, target.Bytes)).ToArray();
            }

            counters = ((MetalMeshletCache)CacheField.GetValue(rig.Host)!).TakeCounters();
            return frames;
        }
        finally
        {
            LiveSwitches.MeshletBuildThreads.SetNow(set);
        }
    }

    private static readonly FieldInfo CacheField =
        typeof(MetalRenderHost).GetField("_meshletCache", BindingFlags.Instance | BindingFlags.NonPublic)!;

    // As MetalIndirectMeshletTests: the paravirtual device of hosted CI runners draws no meshes.
    private static bool RequireDevice()
    {
        var demanded = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        if (Device.Value != 0 && (demanded || !DrawsNoMeshes.Value)) return true;
        Assert.False(demanded, "This test needs a Metal device.");
        return false;
    }

    private static readonly Lazy<bool> DrawsNoMeshes = new(() => Marshal.PtrToStringUTF8(MetalNative.Send(
            MetalNative.Send(Device.Value, MetalNative.Selector("name")), MetalNative.Selector("UTF8String")))
        ?.Contains("Paravirtual", StringComparison.OrdinalIgnoreCase) ?? false);
}
