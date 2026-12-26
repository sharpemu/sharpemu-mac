// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Small instances that share a mesh threadgroup (<see cref="Gen5MslMeshLaunch.InstancesPerSubgroup"/>) draw what they do
/// with threadgroups of their own: the same pixels, instance indices, primitive indices and winding, launched by the CPU
/// or by the kernel, from whole triangles or a cached meshlet, with or without a GS half.
/// </summary>
public sealed class NggMeshPackedInstancesTests(ITestOutputHelper output)
{
    private const uint TargetSize = 32;
    private const uint CellPixels = TargetSize / Gen5NggInstanceFixtures.Columns;
    private const uint FirstInstance = 1;
    private const uint IndexType32 = 2;

    // Cells of rows 0, 1, ... as two triangles, as one strip, and as the corner of a point.
    private static readonly uint[] OneQuad = [0, 1, 2, 2, 1, 3];
    private static readonly uint[] TwoQuads = [0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7];
    private static readonly uint[] ThreeQuads = [.. TwoQuads, 8, 9, 10, 10, 9, 11];
    private static readonly uint[] Strip = [0, 1, 2, 3];
    private static readonly uint[] LongStrip = [0, 1, 2, 3, 4, 5, 6, 7];
    private static readonly uint[] Points = [0, 4];

    public enum Shape
    {
        NarrowWave64,
        NarrowWave64Passthrough,
        Wave32,
        GeometryHalf,
        GeometryHalfPoints,
    }

    public static TheoryData<Shape, Gen5MslMeshInputTopology, string, uint, uint> Draws()
    {
        const Gen5MslMeshInputTopology list = Gen5MslMeshInputTopology.TriangleList;
        const Gen5MslMeshInputTopology strip = Gen5MslMeshInputTopology.TriangleStrip;
        return new()
        {
            // The instances of a subgroup, by its budget over an instance's triangles: 10 triangles in a narrow wave64,
            // 21 in two waves of 32, 10 in a GS half that emits three vertices for each of 32 lanes.
            { Shape.NarrowWave64, list, nameof(OneQuad), 7, 5 },
            { Shape.NarrowWave64, list, nameof(OneQuad), 5, 5 },
            { Shape.NarrowWave64, list, nameof(OneQuad), 2, 5 },
            { Shape.NarrowWave64, list, nameof(TwoQuads), 7, 2 },
            { Shape.NarrowWave64, list, nameof(ThreeQuads), 3, 1 },
            { Shape.NarrowWave64Passthrough, list, nameof(OneQuad), 7, 5 },
            { Shape.Wave32, list, nameof(OneQuad), 7, 10 },
            { Shape.Wave32, list, nameof(ThreeQuads), 7, 3 },
            { Shape.GeometryHalf, list, nameof(OneQuad), 7, 5 },
            { Shape.GeometryHalf, strip, nameof(Strip), 7, 3 },
            { Shape.GeometryHalf, strip, nameof(LongStrip), 7, 1 },
            { Shape.GeometryHalfPoints, Gen5MslMeshInputTopology.PointList, nameof(Points), 7, 5 },
        };
    }

    [Theory]
    [MemberData(nameof(Draws))]
    public void PackedInstancesDrawWhatInstancesOfTheirOwnDo(
        Shape shape, Gen5MslMeshInputTopology input, string indexSet, uint instances, uint expectedPerSubgroup)
    {
        if (SkipWithoutMetalDevice("the packed mesh draw")) return;

        var program = Program.Compile(shape);
        var indices = Indices(indexSet);
        var perSubgroup = Gen5MslMeshLaunch.InstancesPerSubgroup(program.Mesh, input, (uint)indices.Length);
        Assert.Equal(expectedPerSubgroup, perSubgroup);

        // Without indices the vertices are numbered on from 0; the second point would then lie in the next column.
        foreach (var indexed in shape == Shape.GeometryHalfPoints ? (bool[])[true] : [true, false])
        {
            var alone = Draw(program, input, indices, indexed, instances, pack: false, gpuLaunch: false);
            AssertColumns(alone, instances);
            foreach (var gpuLaunch in (bool[])[false, true])
            {
                var packed = Draw(program, input, indices, indexed, instances, pack: true, gpuLaunch);
                AssertSame(alone, packed, $"{shape} {indexSet} x{instances} indexed={indexed} gpuLaunch={gpuLaunch}");
            }
        }

        output.WriteLine($"{shape} {input} {indexSet}: {instances} instances, {perSubgroup} in a subgroup");
    }

    // The quads of a cached meshlet share their vertices, so more instances fit than with whole triangles.
    [Theory]
    [InlineData(Shape.NarrowWave64, 1, 8u)]
    [InlineData(Shape.NarrowWave64, 2, 4u)]
    [InlineData(Shape.NarrowWave64, 3, 2u)]
    [InlineData(Shape.NarrowWave64Passthrough, 2, 4u)]
    [InlineData(Shape.Wave32, 1, 10u)]
    [InlineData(Shape.Wave32, 3, 3u)]
    public void PackedInstancesOfACachedMeshletDrawWhatWholeTrianglesDo(Shape shape, int quads, uint expectedPerMeshlet)
    {
        if (SkipWithoutMetalDevice("the packed meshlet draw")) return;

        const Gen5MslMeshInputTopology input = Gen5MslMeshInputTopology.TriangleList;
        const uint instances = 7;
        var program = Program.Compile(shape);
        var indices = Indices(quads == 1 ? nameof(OneQuad) : quads == 2 ? nameof(TwoQuads) : nameof(ThreeQuads));
        var meshlet = Meshlet(quads);
        Assert.Equal(expectedPerMeshlet, Gen5MslMeshLaunch.InstancesPerMeshlet(program.Mesh, meshlet[3]));

        var alone = Draw(program, input, indices, indexed: true, instances, pack: false, gpuLaunch: false);
        AssertColumns(alone, instances);
        foreach (var (pack, gpuLaunch) in ((bool, bool)[])[(false, false), (true, false), (false, true), (true, true)])
        {
            var shared = Draw(program, input, indices, indexed: true, instances, pack, gpuLaunch, meshlet);
            AssertSame(alone, shared, $"{shape} {quads} quads pack={pack} gpuLaunch={gpuLaunch}");
        }
    }

    [Fact]
    public void AnInstanceThatDoesNotFitTwiceOrDrawsNothingIsNotPacked()
    {
        const Gen5MslMeshInputTopology list = Gen5MslMeshInputTopology.TriangleList;
        var narrow = Program.Compile(Shape.NarrowWave64).Mesh;
        Assert.Equal(10u, narrow.PrimitivesPerSubgroup);
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerSubgroup(narrow, list, 0));
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerSubgroup(narrow, list, 2));
        Assert.Equal(10u, Gen5MslMeshLaunch.InstancesPerSubgroup(narrow, list, 3));
        Assert.Equal(2u, Gen5MslMeshLaunch.InstancesPerSubgroup(narrow, list, 15));
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerSubgroup(narrow, list, 18));
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerSubgroup(narrow, list, 300));
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerMeshlet(narrow, 0));
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerMeshlet(narrow, 17 | (3u << 16)));

        // An amplified subgroup is one input point's.
        var amplified = Gen5NggFixtures.CompileOrThrow(
            Gen5NggFixtures.AmplifiedWave64Triangle(), Gen5NggFixtures.AmplifiedStageInfo).MeshInfo!;
        Assert.Equal(1u, Gen5MslMeshLaunch.InstancesPerSubgroup(amplified, Gen5MslMeshInputTopology.PointList, 1));

        Assert.Equal(0u, Gen5MslMeshLaunch.InstanceGroups(0, 5));
        Assert.Equal(1u, Gen5MslMeshLaunch.InstanceGroups(5, 5));
        Assert.Equal(2u, Gen5MslMeshLaunch.InstanceGroups(6, 5));
        Assert.Equal(1u << 31, Gen5MslMeshLaunch.InstanceGroups(uint.MaxValue, 2));
    }

    // Whatever a subgroup is given, its lanes and exports hold it: the lanes past its threads would draw nothing.
    [Fact]
    public void PackedInstancesFitTheSubgroup()
    {
        foreach (var shape in Enum.GetValues<Shape>())
        {
            var mesh = Program.Compile(shape).Mesh;
            foreach (var input in Enum.GetValues<Gen5MslMeshInputTopology>())
            {
                for (uint count = 0; count <= 200; count++)
                {
                    var instances = Gen5MslMeshLaunch.InstancesPerSubgroup(mesh, input, count);
                    if (instances == 1)
                    {
                        continue;
                    }

                    Assert.Equal(1u, Gen5MslMeshLaunch.SubgroupCount(mesh, input, count));
                    var primitives = instances * (mesh.HasGeometryHalf
                        ? Gen5MslMeshInfo.InputPrimitiveCount(input, count) : count / mesh.VerticesPerPrimitive);
                    var vertices = !mesh.HasGeometryHalf ? primitives * mesh.VerticesPerPrimitive
                        : input == Gen5MslMeshInputTopology.TriangleStrip ? primitives + (2 * instances)
                        : input == Gen5MslMeshInputTopology.PointList ? primitives : primitives * 3;
                    var lanes = mesh.HasGeometryHalf ? Gen5MslMeshInfo.WaveLanes : mesh.ThreadsPerThreadgroup;
                    var label = $"{shape} {input} {count}: {instances} instances, {vertices} vertices, {primitives} primitives";
                    Assert.True(vertices <= Math.Min(mesh.MaxVertices, lanes), label);
                    Assert.True(primitives <= Math.Min(mesh.MaxPrimitives, lanes), label);
                    if (mesh.HasGeometryHalf)
                    {
                        Assert.True(primitives * mesh.GeometryVerticesOut <= lanes, label);
                    }
                }
            }
        }
    }

    private static uint[] Indices(string name) => name switch
    {
        nameof(OneQuad) => OneQuad,
        nameof(TwoQuads) => TwoQuads,
        nameof(ThreeQuads) => ThreeQuads,
        nameof(Strip) => Strip,
        nameof(LongStrip) => LongStrip,
        _ => Points,
    };

    // The header, the vertices' index values, and one packed local triple per triangle.
    private static uint[] Meshlet(int quads)
    {
        var words = new List<uint> { 0, 0, 0, (uint)(quads * 4) | ((uint)(quads * 2) << 16) };
        words.AddRange(Enumerable.Range(0, quads * 4).Select(vertex => (uint)vertex));
        for (uint quad = 0; quad < quads; quad++)
        {
            var first = quad * 4 * 0x010101u;
            words.Add(first + (0u | (1u << 8) | (2u << 16)));
            words.Add(first + (2u | (1u << 8) | (3u << 16)));
        }

        return [.. words];
    }

    // The draw as the host records it (DrawMesh), or as the kernel launches it from the guest's record.
    private float[] Draw(
        Program program, Gen5MslMeshInputTopology input, uint[] indices, bool indexed, uint instances, bool pack, bool gpuLaunch,
        uint[]? meshlet = null)
    {
        var mesh = program.Mesh;
        var count = (uint)indices.Length;
        var subgroups = meshlet is null ? Gen5MslMeshLaunch.SubgroupCount(mesh, input, count) : 1;
        var perSubgroup = !pack || instances < 2 ? 1
            : meshlet is null ? Gen5MslMeshLaunch.InstancesPerSubgroup(mesh, input, count)
            : Gen5MslMeshLaunch.InstancesPerMeshlet(mesh, meshlet[3]);
        var rows = Gen5MslMeshLaunch.InstanceGroups(instances, perSubgroup);
        var words = new uint[Gen5MslMeshInfo.DrawInfoDwordCount];
        Gen5MslMeshLaunch.FillDrawInfo(
            mesh, input, words, count, instances, indexed, IndexType32, firstIndex: 0, baseVertex: 0, FirstInstance, perSubgroup);
        if (meshlet is not null)
        {
            (words[16], words[17], words[18]) = (1, 4, 4 + (meshlet[3] & 0xFFFF));
        }

        MeshIndirectLaunch? launch = null;
        if (gpuLaunch)
        {
            var slot = new byte[Gen5MslMeshLaunch.SlotBytes];
            var parameters = MemoryMarshal.Cast<byte, uint>(
                slot.AsSpan((int)Gen5MslMeshLaunch.ParametersByteOffset, Gen5MslMeshLaunch.ParameterDwords * sizeof(uint)));
            Gen5MslMeshLaunch.WriteMeshParameters(
                parameters, mesh, input, 0, indexed, IndexType32, uint.MaxValue, 1UL << 26, 1u << 20, 1u << 25, pack);
            if (meshlet is not null)
            {
                Gen5MslMeshLaunch.WriteMeshlets(
                    parameters, count, 0, 1, words[17], words[18], Gen5MslMeshLaunch.InstancesPerMeshlet(mesh, meshlet[3]));
            }

            uint[] record = indexed ? [count, instances, 0, 0, FirstInstance] : [count, instances, 0, FirstInstance];
            launch = new MeshIndirectLaunch(Bytes(record), slot, mesh.DrawInfoBufferIndex);
        }

        Assert.True(
            MetalNative.TryRenderMesh(
                program.Library,
                program.EntryPoint,
                "packed_instances_fs",
                [
                    (new byte[Math.Max(program.ArgumentBytes, 8)], 0u),
                    (new byte[64], 1u),
                    (gpuLaunch ? new byte[Gen5MslMeshInfo.DrawInfoByteSize] : Bytes(words), mesh.DrawInfoBufferIndex),
                    (Bytes(indices), mesh.IndexBufferIndex),
                    (meshlet is null ? new byte[16] : Bytes(meshlet), Gen5MslMeshInfo.MeshletBufferIndex),
                ],
                subgroups,
                mesh.ThreadsPerThreadgroup,
                TargetSize,
                TargetSize,
                out var pixels,
                out var error,
                indirect: launch,
                rows: rows),
            $"the mesh draw failed: {error}");
        if (launch is not null)
        {
            var written = MemoryMarshal.Cast<byte, uint>(launch.Written);
            Assert.Equal([subgroups, rows, 1u], written.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3).ToArray());
            Assert.Equal(words, written[..words.Length].ToArray());
        }

        return pixels;
    }

    // Red is the instance index the program was given, plus one: every instance lit its own column and no other is lit.
    private static void AssertColumns(float[] pixels, uint instances)
    {
        for (uint column = 0; column < Gen5NggInstanceFixtures.Columns; column++)
        {
            var values = new HashSet<float>();
            for (uint y = 0; y < TargetSize; y++)
            {
                for (var x = column * CellPixels; x < (column + 1) * CellPixels; x++)
                {
                    values.Add(pixels[((y * TargetSize) + x) * 4]);
                }
            }

            values.Remove(0);
            float[] expected = column >= FirstInstance && column < FirstInstance + instances ? [column + 1] : [];
            Assert.True(values.Order().SequenceEqual(expected), $"column {column}: {string.Join(",", values.Order())}");
        }
    }

    private static void AssertSame(float[] expected, float[] actual, string draw)
    {
        for (var at = 0; at < expected.Length; at += 4)
        {
            var want = expected.AsSpan(at, 4);
            var got = actual.AsSpan(at, 4);
            Assert.True(
                want.SequenceEqual(got),
                $"{draw}: pixel {at / 4 % TargetSize},{at / 4 / TargetSize} is {string.Join("/", got.ToArray())}, not {string.Join("/", want.ToArray())}");
        }
    }

    private static byte[] Bytes(uint[] words) => MemoryMarshal.AsBytes(words.AsSpan()).ToArray();

    private sealed record Program(nint Library, string EntryPoint, int ArgumentBytes, Gen5MslMeshInfo Mesh)
    {
        private static readonly Dictionary<Shape, Program> Compiled = [];

        public static Program Compile(Shape shape)
        {
            lock (Compiled)
            {
                if (Compiled.TryGetValue(shape, out var known))
                {
                    return known;
                }

                var shader = shape switch
                {
                    Shape.NarrowWave64 => Gen5NggFixtures.CompileOrThrow(
                        Gen5NggInstanceFixtures.Cells(), Gen5NggFixtures.Wave64StageInfo),
                    Shape.NarrowWave64Passthrough => Gen5NggFixtures.CompileOrThrow(
                        Gen5NggInstanceFixtures.Cells(passthrough: true), Gen5NggFixtures.Wave64StageInfo with { Passthrough = true }),
                    Shape.Wave32 => Gen5NggFixtures.CompileOrThrow(
                        Gen5NggInstanceFixtures.Cells(), Gen5NggInstanceFixtures.Wave32StageInfo),
                    _ => Gen5NggFixtures.CompileOrThrow(
                        Gen5NggInstanceFixtures.GeometryCells(points: shape == Shape.GeometryHalfPoints),
                        Gen5NggInstanceFixtures.GeometryStageInfo),
                };
                var mesh = shader.MeshInfo!;
                Assert.Equal(shape is Shape.GeometryHalf or Shape.GeometryHalfPoints, mesh.HasGeometryHalf);
                Assert.Equal(shape is Shape.NarrowWave64 or Shape.NarrowWave64Passthrough, mesh.NarrowWave64);
                nint library = 0;
                if (MetalNative.IsAvailable)
                {
                    var source = Gen5MslPrimitiveId.BuildMeshSource(shader) + FragmentSource;
                    Assert.True(MetalNative.TryCompileLibrary(source, out library, out var error), $"{error}\n{source}");
                }

                return Compiled[shape] = new Program(
                    library, shader.EntryPoint, (int)(shader.ArgumentLayout?.ByteSize ?? 0), mesh);
            }
        }
    }

    // param0 (the instance plus one, and the row or GS primitive id), the primitive index and the winding.
    private const string FragmentSource = """

        struct PackedInstancesIn
        {
            float4 position [[position]];
            float4 param0 [[user(locn0)]];
        };

        fragment float4 packed_instances_fs(
            PackedInstancesIn in [[stage_in]], uint primitive [[primitive_id]], bool front [[front_facing]])
        {
            return float4(round(in.param0.x) + 1.0f, in.param0.y, float(primitive), front ? 1.0f : 0.5f);
        }
        """;

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
