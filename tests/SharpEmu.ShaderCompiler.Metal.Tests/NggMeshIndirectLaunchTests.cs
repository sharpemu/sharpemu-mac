// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The indirect launch of a primitive shader: <see cref="Gen5MslMeshLaunch.KernelSource"/>
/// has to write, from a guest indirect record on the GPU, exactly the draw-info block and the
/// launch the render host's DrawMesh writes on the CPU from the same counts
/// (<see cref="Gen5MslMeshLaunch.SubgroupCount"/>, <see cref="Gen5MslMeshLaunch.FillDrawInfo"/>),
/// and a draw launched from that has to rasterize what the CPU draw does.
/// </summary>
public sealed class NggMeshIndirectLaunchTests(ITestOutputHelper output)
{
    private const uint TargetSize = 32;
    private const ulong MaxThreadgroups = 1UL << 26;
    // IndirectArgumentGuard's caps, which the host passes.
    private const uint MaxInstances = 1u << 20;
    private const uint MaxVertices = 1u << 25;
    private const int RecordBytes = 32;

    private static readonly uint[] Counts = [0, 1, 2, 3, 29, 30, 31, 36, 64, 65, 1000, 0xFFFF_FFFF];
    private static readonly uint[] Instances = [0, 1, 3, MaxInstances, MaxInstances + 1];
    private static readonly uint[] IndexLimits = [uint.MaxValue, 31, LaunchCase.FirstIndexOrVertex + 1, LaunchCase.FirstIndexOrVertex];

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheLaunchKernelWritesWhatTheCpuDrawWrites(bool pack)
    {
        if (SkipWithoutMetalDevice("the indirect launch kernel")) return;

        foreach (var (name, mesh) in Meshes())
        {
            var cases = new List<LaunchCase>();
            foreach (var input in Enum.GetValues<Gen5MslMeshInputTopology>())
            {
                foreach (var count in Counts)
                {
                    foreach (var instances in Instances)
                    {
                        cases.Add(new LaunchCase(input, Indexed: false, count, instances, 0));
                        foreach (var limit in IndexLimits)
                        {
                            cases.Add(new LaunchCase(input, Indexed: true, count, instances, limit));
                        }
                    }
                }
            }

            Assert.InRange(cases.Count, 1, 1024); // One threadgroup runs them all.
            var records = new byte[cases.Count * RecordBytes];
            var slots = new byte[cases.Count * (int)Gen5MslMeshLaunch.SlotBytes];
            for (var index = 0; index < cases.Count; index++)
            {
                var launch = cases[index];
                WriteRecord(records.AsSpan(index * RecordBytes), launch);
                Gen5MslMeshLaunch.WriteMeshParameters(
                    Parameters(slots, index),
                    mesh,
                    launch.Input,
                    (ulong)(index * RecordBytes),
                    launch.Indexed,
                    IndexType32,
                    launch.IndexLimit,
                    MaxThreadgroups, MaxInstances, MaxVertices, pack);
            }

            Assert.True(
                MetalNative.TryRunMeshLaunchKernel(records, slots, (uint)cases.Count, out var written, out var error),
                $"[{name}] the launch kernel failed: {error}");
            for (var index = 0; index < cases.Count; index++)
            {
                var launch = cases[index];
                var slot = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(
                    written.AsSpan(index * (int)Gen5MslMeshLaunch.SlotBytes, (int)Gen5MslMeshLaunch.SlotBytes));
                var (expectedGrid, expectedWords) = CpuLaunch(mesh, launch, pack);
                var label = $"[{name}] {launch}";
                Assert.True(
                    expectedGrid.AsSpan().SequenceEqual(slot.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3)),
                    $"{label}: grid {string.Join(",", slot.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3).ToArray())} " +
                    $"!= {string.Join(",", expectedGrid)}");
                if (expectedWords is not null)
                {
                    var actual = slot[..(int)Gen5MslMeshInfo.DrawInfoDwordCount].ToArray();
                    Assert.True(
                        expectedWords.AsSpan().SequenceEqual(actual),
                        $"{label}: draw info {string.Join(",", actual)} != {string.Join(",", expectedWords)}");
                }
            }

            output.WriteLine($"[{name}] {cases.Count} launches match DrawMesh.");
        }
    }

    // Cached meshlets are offered for one index range (WriteMeshlets). A record that names it, its count clamped as the
    // whole-subgroup launch clamps it, launches them; any other record, and a program meshlets are not built for,
    // launches the subgroups it would have.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheLaunchKernelTakesMeshletsOnlyForTheRangeTheyWereBuiltFrom(bool pack)
    {
        if (SkipWithoutMetalDevice("the indirect launch kernel")) return;

        const uint first = LaunchCase.FirstIndexOrVertex;
        const uint perMeshlet = 2;
        const Gen5MslMeshInputTopology list = Gen5MslMeshInputTopology.TriangleList;
        (LaunchCase Launch, uint Count, uint First, bool Taken)[] cases =
        [
            (new LaunchCase(list, Indexed: true, 36, 1, uint.MaxValue), 36, first, true),
            (new LaunchCase(list, Indexed: true, 36, 3, uint.MaxValue), 36, first, true),
            (new LaunchCase(list, Indexed: true, 1000, 1, 31), 31 - first, first, true),
            (new LaunchCase(list, Indexed: true, 36, 1, 31), 36, first, false),
            (new LaunchCase(list, Indexed: true, 36, 1, uint.MaxValue), 33, first, false),
            (new LaunchCase(list, Indexed: true, 36, 1, uint.MaxValue), 36, first + 3, false),
            (new LaunchCase(list, Indexed: false, 36, 1, 0), 36, 0, false),
            (new LaunchCase(list, Indexed: true, 36, 0, uint.MaxValue), 36, first, true),
        ];
        foreach (var (name, mesh) in Meshes())
        {
            var records = new byte[cases.Length * RecordBytes];
            var slots = new byte[cases.Length * (int)Gen5MslMeshLaunch.SlotBytes];
            for (var index = 0; index < cases.Length; index++)
            {
                WriteRecord(records.AsSpan(index * RecordBytes), cases[index].Launch);
                Gen5MslMeshLaunch.WriteMeshParameters(
                    Parameters(slots, index), mesh, list, (ulong)(index * RecordBytes), cases[index].Launch.Indexed, IndexType32,
                    cases[index].Launch.IndexLimit, MaxThreadgroups, MaxInstances, MaxVertices, pack);
                Gen5MslMeshLaunch.WriteMeshlets(
                    Parameters(slots, index), cases[index].Count, cases[index].First, 2, 8, 40, perMeshlet);
            }

            Assert.True(
                MetalNative.TryRunMeshLaunchKernel(records, slots, (uint)cases.Length, out var written, out var error),
                $"[{name}] the launch kernel failed: {error}");
            for (var index = 0; index < cases.Length; index++)
            {
                var launch = cases[index].Launch;
                var slot = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(
                    written.AsSpan(index * (int)Gen5MslMeshLaunch.SlotBytes, (int)Gen5MslMeshLaunch.SlotBytes));
                var taken = cases[index].Taken && !mesh.HasGeometryHalf && !mesh.Amplified;
                var (grid, words) = CpuLaunch(mesh, launch, pack);
                if (taken)
                {
                    var packed = pack && launch.Instances > 1;
                    grid = launch.Instances == 0 ? [0, 0, 1]
                        : [2, packed ? Gen5MslMeshLaunch.InstanceGroups(launch.Instances, perMeshlet) : launch.Instances, 1];
                    if (words is not null)
                    {
                        (words[16], words[17], words[18], words[19]) = (2, 8, 40, packed ? perMeshlet : 0);
                    }
                }

                var label = $"[{name}] case {index} {launch}";
                Assert.True(
                    grid.AsSpan().SequenceEqual(slot.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3)),
                    $"{label}: grid {string.Join(",", slot.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3).ToArray())}");
                if (words is not null)
                {
                    Assert.True(
                        words.AsSpan().SequenceEqual(slot[..(int)Gen5MslMeshInfo.DrawInfoDwordCount]),
                        $"{label}: draw info {string.Join(",", slot[..(int)Gen5MslMeshInfo.DrawInfoDwordCount].ToArray())}");
                }
            }
        }
    }

    // The kernel stores the range a drawing record names, clamped, at the launch's own entry; one that draws nothing, or
    // more than is launched, leaves the entry as it was, and a launch without an entry stores nothing. Where in the bound
    // buffer the guest's indices start is the program's business alone.
    [Fact]
    public void TheLaunchKernelStoresTheRangeADrawingRecordNames()
    {
        if (SkipWithoutMetalDevice("the indirect launch kernel")) return;

        var mesh = Meshes().First().Mesh;
        const Gen5MslMeshInputTopology list = Gen5MslMeshInputTopology.TriangleList;
        LaunchCase[] cases =
        [
            new(list, Indexed: true, 36, 1, uint.MaxValue),
            new(list, Indexed: true, 1000, 2, 31),
            new(list, Indexed: true, 36, 0, uint.MaxValue),
            new(list, Indexed: true, 0, 1, uint.MaxValue),
            new(list, Indexed: true, 36, 1, uint.MaxValue),
            new(list, Indexed: true, 36, uint.MaxValue, uint.MaxValue),
        ];
        uint[] entries = [1, 2, 3, 4, 0, 5];
        var records = new byte[cases.Length * RecordBytes];
        var slots = new byte[cases.Length * (int)Gen5MslMeshLaunch.SlotBytes];
        for (var index = 0; index < cases.Length; index++)
        {
            WriteRecord(records.AsSpan(index * RecordBytes), cases[index]);
            Gen5MslMeshLaunch.WriteMeshParameters(
                Parameters(slots, index), mesh, list, (ulong)(index * RecordBytes), true, IndexType32, cases[index].IndexLimit,
                MaxThreadgroups, MaxInstances, MaxVertices, indexStart: 1);
            Gen5MslMeshLaunch.WriteObservedSlot(Parameters(slots, index), entries[index]);
        }

        var observed = Bytes([.. Enumerable.Repeat(9u, 6 * Gen5MslMeshLaunch.ObservedDwords)]);
        Assert.True(
            MetalNative.TryRunMeshLaunchKernel(records, slots, observed, (uint)cases.Length, out var written, out var error), error);
        Assert.Equal(LaunchCase.FirstIndexOrVertex + 1, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(written)[4]);
        Assert.Equal(
            [9u, 9u, 36u, LaunchCase.FirstIndexOrVertex, 31u - LaunchCase.FirstIndexOrVertex, LaunchCase.FirstIndexOrVertex,
                9u, 9u, 9u, 9u, 9u, 9u],
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(observed).ToArray());
    }

    // A non-indexed draw counts its vertices from its first vertex: the draw-info block's base
    // vertex (word 5) carries it for every program, amplified or not, as [[base_vertex]] carries
    // vertexStart on the vertex path; an indexed draw keeps its own base vertex there.
    [Fact]
    public void ANonIndexedDrawCarriesItsFirstVertexAsTheBaseVertex()
    {
        foreach (var (name, mesh) in Meshes())
        {
            var words = new uint[Gen5MslMeshInfo.DrawInfoDwordCount];
            Gen5MslMeshLaunch.FillDrawInfo(
                mesh, Gen5MslMeshInputTopology.TriangleList, words, 36, 1, indexed: false, 0, firstIndex: 100, baseVertex: 0, 0);
            Assert.True(words[5] == 100u, $"[{name}] non-indexed base vertex {words[5]}");
            Assert.Equal(0u, words[4]);
            Gen5MslMeshLaunch.FillDrawInfo(
                mesh, Gen5MslMeshInputTopology.TriangleList, words, 36, 1, indexed: true, IndexType32, firstIndex: 100, baseVertex: -5, 0);
            Assert.True(words[5] == unchecked((uint)-5), $"[{name}] indexed base vertex {words[5]}");
            Assert.Equal(100u, words[4]);
        }
    }

    [Fact]
    public void TheLaunchKernelWritesARectangleListsDraw()
    {
        if (SkipWithoutMetalDevice("the indirect launch kernel")) return;

        // (vertexCount, instanceCount, firstVertex, firstInstance): three rectangles, 18 drawn vertices, from
        // vertex 4, twice from instance 1; then an empty instance count, more instances and more
        // vertices than a draw has, which draw nothing.
        uint[] records =
        [
            9, 2, 4, 1, 0, 0, 0, 0,
            9, 0, 4, 1, 0, 0, 0, 0,
            9, MaxInstances + 1, 4, 1, 0, 0, 0, 0,
            MaxVertices + 1, 1, 4, 1, 0, 0, 0, 0,
        ];
        var recordBytes = new byte[records.Length * sizeof(uint)];
        Buffer.BlockCopy(records, 0, recordBytes, 0, recordBytes.Length);
        var slots = new byte[4 * Gen5MslMeshLaunch.SlotBytes];
        for (var index = 0; index < 4; index++)
        {
            Gen5MslMeshLaunch.WriteRectangleParameters(
                Parameters(slots, index), (ulong)(index * RecordBytes), MaxThreadgroups, MaxInstances, MaxVertices);
        }

        Assert.True(MetalNative.TryRunMeshLaunchKernel(recordBytes, slots, 4, out var written, out var error), error);
        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(written);
        var grid = (int)Gen5MslMeshLaunch.GridByteOffset / 4;
        Assert.Equal([4u, 0u, 0u, 0u], words[..4].ToArray());
        Assert.Equal([18u, 2u, 0u, 1u], words.Slice(grid, 4).ToArray());
        for (var index = 1; index < 4; index++)
        {
            Assert.Equal(0u, words[(index * (int)Gen5MslMeshLaunch.SlotBytes / 4) + grid]);
        }
    }

    // The CPU path reads the record back and draws through DrawMesh: an indexed draw binds
    // the indices from its first index on, a non-indexed one has no start DrawMesh uses. The
    // GPU path binds the indices from the start and launches from what the kernel wrote. The
    // narrow wave64 program draws 12 triangles whose corners are all index 3 (degenerate) but
    // triangle 10's, 0/1/2 through the screen center, as in the narrow wave64 runtime test;
    // the GS half assembles 64 strip or list vertices into one input primitive per subgroup.
    [Theory]
    [InlineData("narrow wave64", true, Gen5MslMeshInputTopology.TriangleList, 36u)]
    // VGT_ESGS_RING_ITEMSIZE 8 and 16: the GS vertex offsets are vertex indices in ring item units (upstream
    // Gen5SpirvTranslator.Mesh ScaleOffset), so a guest dividing by its own item size finds triangle 10's corners.
    [InlineData("narrow wave64", true, Gen5MslMeshInputTopology.TriangleList, 36u, 3u)]
    [InlineData("narrow wave64", true, Gen5MslMeshInputTopology.TriangleList, 36u, 4u)]
    [InlineData("gs half", false, Gen5MslMeshInputTopology.TriangleStrip, 64u)]
    [InlineData("gs half", false, Gen5MslMeshInputTopology.TriangleList, 64u)]
    public void AnIndirectDrawWithGpuWrittenArgumentsRendersLikeTheCpuDraw(
        string program, bool indexed, Gen5MslMeshInputTopology input, uint count, uint ringItemShift = 2)
    {
        if (SkipWithoutMetalDevice("the indirect mesh draw")) return;

        var shader = program == "narrow wave64"
            ? Gen5NggFixtures.CompileOrThrow(
                Gen5NggFixtures.Wave64Triangles(ringItemShift),
                Gen5NggFixtures.Wave64StageInfo with { ExportRingItemSize = 1u << (int)ringItemShift })
            : Gen5NggFixtures.CompileOrThrow(
                Gen5NggFixtures.CullingTriangle(), Gen5NggFixtures.StageInfo with { GeometryVerticesOut = 3 });
        var mesh = shader.MeshInfo!;
        Assert.True(program == "narrow wave64" ? mesh.NarrowWave64 : mesh.HasGeometryHalf);
        var source = shader.Source + FragmentSource;
        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var compileError), compileError);

        const uint firstIndex = 6;
        var drawn = new uint[indexed ? count : 4];
        Array.Fill(drawn, 3u);
        if (indexed)
        {
            drawn[30] = 0;
            drawn[31] = 1;
            drawn[32] = 2;
        }

        var guestIndices = new uint[firstIndex + drawn.Length];
        Array.Fill(guestIndices, 3u);
        drawn.CopyTo(guestIndices, (int)firstIndex);

        // The CPU draw: the counts read back, the indices bound from the first index on; a non-indexed draw counts
        // its vertices from the record's first vertex, which the CPU draw passes as its own.
        var words = new uint[Gen5MslMeshInfo.DrawInfoDwordCount];
        Gen5MslMeshLaunch.FillDrawInfo(mesh, input, words, count, 1, indexed, IndexType32, indexed ? 0 : firstIndex, 0, 0);
        var subgroups = Gen5MslMeshLaunch.SubgroupCount(mesh, input, count);
        var cpu = Render(library, shader, mesh, Bytes(words), Bytes(drawn), subgroups, indirect: null);

        // The GPU draw: the guest record, the whole index buffer, the kernel's launch.
        var slot = new byte[Gen5MslMeshLaunch.SlotBytes];
        Gen5MslMeshLaunch.WriteMeshParameters(
            Parameters(slot, 0), mesh, input, 0, indexed, IndexType32, uint.MaxValue, MaxThreadgroups, MaxInstances, MaxVertices);
        uint[] record = indexed ? [count, 1, firstIndex, 0, 0] : [count, 1, firstIndex, 0];
        var launch = new MeshIndirectLaunch(Bytes(record), slot, mesh.DrawInfoBufferIndex);
        var gpu = Render(
            library, shader, mesh, new byte[Gen5MslMeshInfo.DrawInfoByteSize],
            Bytes(indexed ? guestIndices : drawn), 0, launch);

        var lit = cpu.Where((value, index) => index % 4 == 1 && value != 0).Count();
        output.WriteLine($"[{program} {input}] subgroups={subgroups} lit pixels={lit}");
        Assert.True(lit > 0, $"[{program}] the CPU draw rasterized nothing, so the comparison would prove nothing");
        Assert.Equal(cpu, gpu);
        var written = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(launch.Written);
        Assert.Equal([subgroups, 1u, 1u], written.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3).ToArray());
        // Word for word what the CPU draw bound, but for the first index the GPU path keeps.
        var block = written[..(int)Gen5MslMeshInfo.DrawInfoDwordCount].ToArray();
        if (indexed)
        {
            Assert.Equal(firstIndex, block[4]);
            block[4] = 0;
        }

        Assert.Equal(words, block);
    }

    // The draw upstream launches from a task stage (MeshTaskLaunch, 7cf0ac568): an automatic indirect draw of a
    // mesh-style primitive shader, one input point per subgroup, whose (vertexCount, instanceCount, firstVertex,
    // firstInstance) a GPU pass wrote. Upstream's task stage reads the record and emits one mesh group per point with
    // the first vertex in its payload. Here the launch kernel reads it and launches one amplified subgroup per point,
    // with the first vertex in the draw-info block's base vertex, which numbers the point (its ES vertex index). Only
    // point 1 puts the fixture's triangle through the center, so a record of one point from vertex 1 lights it and one
    // from vertex 0 does not, on the GPU launch exactly as on the CPU draw of the same counts. A second instance draws
    // the same triangle again; zero instances draw nothing.
    [Theory]
    [InlineData(1u, 1u, true)]
    [InlineData(0u, 1u, false)]
    [InlineData(1u, 2u, true)]
    [InlineData(1u, 0u, false)]
    public void AnAmplifiedAutomaticDrawLaunchesItsPointsFromTheGpuRecord(uint firstVertex, uint instances, bool lit)
    {
        if (SkipWithoutMetalDevice("the amplified indirect mesh draw")) return;

        var shader = Gen5NggFixtures.CompileOrThrow(
            Gen5NggFixtures.AmplifiedWave64Triangle(), Gen5NggFixtures.AmplifiedStageInfo);
        var mesh = shader.MeshInfo!;
        Assert.True(mesh.Amplified);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source + FragmentSource, out var library, out var compileError), compileError);
        const Gen5MslMeshInputTopology input = Gen5MslMeshInputTopology.PointList;
        const uint points = 1;

        var words = new uint[Gen5MslMeshInfo.DrawInfoDwordCount];
        Gen5MslMeshLaunch.FillDrawInfo(mesh, input, words, points, instances, false, 0, firstVertex, 0, 0);
        var subgroups = Gen5MslMeshLaunch.SubgroupCount(mesh, input, points);
        Assert.Equal(points, subgroups);
        // The direct draw of the test rig launches one grid row, so the CPU draw is compared for one instance.
        var cpu = instances == 1 ? RenderAmplified(library, shader, mesh, Bytes(words), subgroups, null) : null;

        var slot = new byte[Gen5MslMeshLaunch.SlotBytes];
        Gen5MslMeshLaunch.WriteMeshParameters(Parameters(slot, 0), mesh, input, 0, false, 0, 0, MaxThreadgroups, MaxInstances, MaxVertices);
        var launch = new MeshIndirectLaunch(Bytes([points, instances, firstVertex, 0]), slot, mesh.DrawInfoBufferIndex);
        var gpu = RenderAmplified(library, shader, mesh, new byte[Gen5MslMeshInfo.DrawInfoByteSize], 0, launch);

        var written = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(launch.Written);
        var grid = written.Slice((int)Gen5MslMeshLaunch.GridByteOffset / 4, 3).ToArray();
        Assert.Equal(instances == 0 ? [0u, 0u, 1u] : [subgroups, instances, 1u], grid);
        Assert.Equal(firstVertex, written[5]);
        var center = Green(gpu, TargetSize / 2, TargetSize / 2);
        output.WriteLine($"first vertex {firstVertex}, {instances} instance(s): center green {center}");
        Assert.Equal(lit ? 1.0f : 0.0f, center, 3);
        Assert.Equal(0.0f, Green(gpu, 1, 1), 3);
        if (cpu is not null)
        {
            Assert.Equal(cpu, gpu);
        }
    }

    // The amplified program also binds the meshlet slot (DrawMesh binds the null buffer there for any program without a
    // GS half) and reads its draw from the block, or from the launch the kernel wrote.
    private float[] RenderAmplified(
        nint library, Gen5MslShader shader, Gen5MslMeshInfo mesh, byte[] drawInfo, uint threadgroups, MeshIndirectLaunch? indirect)
    {
        Assert.True(
            MetalNative.TryRenderMesh(
                library,
                shader.EntryPoint,
                "gen5_mesh_test_fs",
                [
                    (new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 8)], 0u),
                    (new byte[64], 1u),
                    (drawInfo, mesh.DrawInfoBufferIndex),
                    (new byte[16], mesh.IndexBufferIndex),
                    (new byte[16], Gen5MslMeshInfo.MeshletBufferIndex),
                ],
                threadgroups,
                mesh.ThreadsPerThreadgroup,
                TargetSize,
                TargetSize,
                out var pixels,
                out var error,
                indirect: indirect),
            $"the amplified mesh draw failed: {error}");
        return pixels;
    }

    private static float Green(float[] pixels, uint x, uint y) => pixels[(int)(((y * TargetSize) + x) * 4) + 1];

    private float[] Render(
        nint library,
        Gen5MslShader shader,
        Gen5MslMeshInfo mesh,
        byte[] drawInfo,
        byte[] indices,
        uint threadgroups,
        MeshIndirectLaunch? indirect)
    {
        Assert.True(
            MetalNative.TryRenderMesh(
                library,
                shader.EntryPoint,
                "gen5_mesh_test_fs",
                [
                    (new byte[Math.Max(shader.ArgumentLayout?.ByteSize ?? 0, 8)], 0u),
                    (new byte[64], 1u),
                    (drawInfo, mesh.DrawInfoBufferIndex),
                    (indices, mesh.IndexBufferIndex),
                ],
                threadgroups,
                mesh.ThreadsPerThreadgroup,
                TargetSize,
                TargetSize,
                out var pixels,
                out var error,
                indirect: indirect),
            $"the mesh draw failed: {error}");
        return pixels;
    }

    private const uint IndexType32 = 2;

    private readonly record struct LaunchCase(
        Gen5MslMeshInputTopology Input, bool Indexed, uint Count, uint Instances, uint IndexLimit)
    {
        // Fixed starts, so the words that only carry them are checked too.
        public const uint FirstIndexOrVertex = 7;
        public const int BaseVertex = -5;
        public const uint FirstInstance = 2;
    }

    private static void WriteRecord(Span<byte> destination, LaunchCase launch)
    {
        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(destination[..RecordBytes]);
        words[0] = launch.Count;
        words[1] = launch.Instances;
        words[2] = LaunchCase.FirstIndexOrVertex;
        if (launch.Indexed)
        {
            words[3] = unchecked((uint)LaunchCase.BaseVertex);
            words[4] = LaunchCase.FirstInstance;
        }
        else
        {
            words[3] = LaunchCase.FirstInstance;
        }
    }

    // What DrawMesh launches and writes for the record's counts read back on the CPU: a grid
    // of (subgroups, rows of instances, 1), or nothing (an empty grid) when it would draw nothing.
    private static (uint[] Grid, uint[]? Words) CpuLaunch(Gen5MslMeshInfo mesh, LaunchCase launch, bool pack)
    {
        // The record as IndirectArgumentGuard clamps it for the CPU draw.
        const uint first = LaunchCase.FirstIndexOrVertex;
        var count = !launch.Indexed ? (launch.Count > MaxVertices ? 0u : launch.Count)
            : first < launch.IndexLimit ? Math.Min(launch.Count, launch.IndexLimit - first) : 0u;
        var subgroups = Gen5MslMeshLaunch.SubgroupCount(mesh, launch.Input, count);
        var instancesPerSubgroup = pack && launch.Instances > 1
            ? Gen5MslMeshLaunch.InstancesPerSubgroup(mesh, launch.Input, count) : 1;
        var rows = Gen5MslMeshLaunch.InstanceGroups(launch.Instances, instancesPerSubgroup);
        if (subgroups == 0 || launch.Instances == 0 || launch.Instances > MaxInstances ||
            (ulong)subgroups * rows > MaxThreadgroups)
        {
            return ([0, 0, 1], null);
        }

        var words = new uint[Gen5MslMeshInfo.DrawInfoDwordCount];
        Gen5MslMeshLaunch.FillDrawInfo(
            mesh,
            launch.Input,
            words,
            count,
            launch.Instances,
            launch.Indexed,
            IndexType32,
            LaunchCase.FirstIndexOrVertex,
            launch.Indexed ? LaunchCase.BaseVertex : 0,
            LaunchCase.FirstInstance,
            instancesPerSubgroup);
        return ([subgroups, rows, 1], words);
    }

    private static IEnumerable<(string Name, Gen5MslMeshInfo Mesh)> Meshes()
    {
        yield return ("narrow wave64", Gen5NggFixtures.CompileOrThrow(
            Gen5NggFixtures.Wave64Triangles(), Gen5NggFixtures.Wave64StageInfo).MeshInfo!);
        yield return ("wave32 culling", Gen5NggFixtures.CompileOrThrow(Gen5NggFixtures.CullingTriangle()).MeshInfo!);
        yield return ("gs half", Gen5NggFixtures.CompileOrThrow(
            Gen5NggFixtures.CullingTriangle(), Gen5NggFixtures.StageInfo with { GeometryVerticesOut = 3 }).MeshInfo!);
        yield return ("gs half strip of four", new Gen5MslMeshInfo(
            ThreadsPerThreadgroup: 64, WavesPerThreadgroup: 2, MaxVertices: 64, MaxPrimitives: 64,
            VerticesPerPrimitive: 3, Topology: Gen5MslMeshTopology.Triangle, ThreadgroupMemoryBytes: 4096,
            DrawInfoBufferIndex: 2, IndexBufferIndex: 3, ReadsIndexBuffer: true, GeometryVerticesOut: 4));
        yield return ("geometry separate input and output capacities", new Gen5MslMeshInfo(
            ThreadsPerThreadgroup: 128, WavesPerThreadgroup: 2, MaxVertices: 96, MaxPrimitives: 88,
            VerticesPerPrimitive: 3, Topology: Gen5MslMeshTopology.Triangle, ThreadgroupMemoryBytes: 4096,
            DrawInfoBufferIndex: 2, IndexBufferIndex: 3, ReadsIndexBuffer: true, GeometryVerticesOut: 24,
            Wave64: true, GeometryInputVertices: 24, GeometryInputPrimitives: 4));
        // A mesh-style subgroup (one input point, PRIM_AMP_FACTOR primitives out): one subgroup per point.
        yield return ("amplified wave64", Gen5NggFixtures.CompileOrThrow(
            Gen5NggFixtures.AmplifiedWave64Triangle(), Gen5NggFixtures.AmplifiedStageInfo).MeshInfo!);
        yield return ("points", new Gen5MslMeshInfo(
            ThreadsPerThreadgroup: 32, WavesPerThreadgroup: 1, MaxVertices: 32, MaxPrimitives: 32,
            VerticesPerPrimitive: 1, Topology: Gen5MslMeshTopology.Point, ThreadgroupMemoryBytes: 4096,
            DrawInfoBufferIndex: 2, IndexBufferIndex: 3, ReadsIndexBuffer: true));
    }

    private static Span<uint> Parameters(byte[] slots, int index) =>
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(slots.AsSpan(
            (index * (int)Gen5MslMeshLaunch.SlotBytes) + (int)Gen5MslMeshLaunch.ParametersByteOffset,
            Gen5MslMeshLaunch.ParameterDwords * sizeof(uint)));

    private static byte[] Bytes(uint[] words)
    {
        var bytes = new byte[words.Length * sizeof(uint)];
        Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    // As the runtime tests: the program's param0.x in red, coverage in green.
    private const string FragmentSource = """

        struct Gen5MeshTestIn
        {
            float4 position [[position]];
            float4 param0 [[user(locn0)]];
        };

        fragment float4 gen5_mesh_test_fs(Gen5MeshTestIn in [[stage_in]])
        {
            return float4(in.param0.x, 1.0f, 0.0f, 1.0f);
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
