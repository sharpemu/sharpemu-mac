// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Indirect draws and dispatches whose record only the GPU can read take clamped counts (MetalRenderHost.IndirectGuard.cs,
/// upstream's SpirvIndirectGuard). Every count here is one the GPU survives without the guard.
/// </summary>
public sealed class IndirectGuardSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 16;
    private const uint Red = 0xFF0000FF;
    private const uint InstancesOver = IndirectArgumentGuard.MaxInstanceCount + 1;
    private const uint VerticesOver = IndirectArgumentGuard.MaxAutoVertexCount + 1;
    private const uint Threads = 64;
    private const uint MaxGroups = 8;
    private const uint Untouched = 0xFFFFFFFF;

    /// <summary>FetchVertex, after every vertex stored s16 to record 0 (one dword) of the V# in s[20:23].</summary>
    private static readonly uint[] StoreWordFetchVertex =
    [
        0x7E0C0210,                // v_mov_b32_e32 v6, s16
        0x7E0E0280,                // v_mov_b32_e32 v7, 0
        0xE0702000, 0x80050607,    // buffer_store_dword v6, v7, s[20:23], 0 idxen
        0xE0382000, 0x80020005,    // buffer_load_dwordx4 v[0:3], v5, s[8:11], 0 idxen
        0xE0382000, 0x80030A05,    // buffer_load_dwordx4 v[10:13], v5, s[12:15], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x03020100,    // exp pos0 v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0 v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    /// <summary>Four vertical red stripes, six indices each, over one target.</summary>
    private sealed class Stripes
    {
        private readonly SceneRig _rig;
        private readonly uint[] _mesh;
        private readonly ulong _indices;
        private readonly ulong _target;

        public Stripes(SceneRig rig, ulong indices = 0, int mapped = 24)
        {
            _rig = rig;
            var vertices = new List<SceneVertex>();
            var words = new List<ushort>();
            for (var stripe = 0; stripe < 4; stripe++)
            {
                var left = -1f + (stripe / 2f);
                var first = vertices.Count;
                vertices.AddRange(
                [
                    SceneVertex.At(left, -1, 0.5f, 1, 0, 0), SceneVertex.At(left + 0.5f, -1, 0.5f, 1, 0, 0),
                    SceneVertex.At(left, 1, 0.5f, 1, 0, 0), SceneVertex.At(left + 0.5f, 1, 0.5f, 1, 0, 0),
                ]);
                words.AddRange(new[] { 0, 1, 2, 2, 1, 3 }.Select(corner => (ushort)(first + corner)));
            }

            _mesh = rig.UploadMesh(vertices);
            _indices = indices != 0 ? indices : rig.Memory.Allocate(48, 256);
            rig.Memory.Write<ushort>(_indices, words.Take(mapped).ToArray());
            _target = rig.ColorTarget(Size, Size);
        }

        public void State(ScenePm4 pm4, uint[]? vertexProgram = null, uint[]? vertexData = null, uint[]? pixelProgram = null, uint[]? pixelData = null)
        {
            new SceneState(Size, Size).ColorTarget(0, _target, Size, Size)
                .VertexShader(_rig.Program(vertexProgram ?? ScenePrograms.FetchVertex), [.. _mesh, .. vertexData ?? []])
                .PixelShader(_rig.Program(pixelProgram ?? ScenePrograms.InterpolatedColor), pixelData ?? []).Emit(pm4);
            pm4.NumInstances(1);
        }

        public void Direct(ScenePm4 pm4, uint stripe) =>
            pm4.IndexType(0).DrawIndexed(_indices + (stripe * 12), 6, 6);

        public void Indirect(ScenePm4 pm4, ulong record, uint boundIndices = 24) =>
            pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)_indices, (uint)(_indices >> 32))
                .Packet(ScenePm4.OpIndexBufferSize, boundIndices).DrawIndexIndirect(record);

        /// <summary>The stripes drawn, one letter each; a stripe drawn in part fails.</summary>
        public string Drawn()
        {
            var pixels = _rig.ReadImage<uint>(_target, Size, Size);
            var drawn = "";
            for (var stripe = 0; stripe < 4; stripe++)
            {
                var red = Enumerable.Range(0, (int)(Size * Size)).Count(at => at % (int)Size / 4 == stripe && pixels[at] == Red);
                Assert.True(red is 0 or (int)(Size * Size) / 4, $"stripe {stripe}: {red} red pixels");
                drawn += red != 0 ? (char)('0' + stripe) : '-';
            }

            return drawn;
        }
    }

    private static ulong Record(SceneRig rig) => rig.Memory.Upload<uint>([0, 0, 0, 0, 0, 0, 0, 0], 256);

    [Theory]
    [InlineData(6u, 1u, 0u, 24u, "0---")]
    [InlineData(6u, 2u, 6u, 24u, "-1--")]
    [InlineData(6u, IndirectArgumentGuard.MaxInstanceCount, 6u, 24u, "-1--")]
    [InlineData(12u, 1u, 0u, 6u, "0---")]
    [InlineData(18u, 1u, 6u, 12u, "-1--")]
    [InlineData(6u, 1u, 6u, 6u, "----")]
    [InlineData(6u, 1u, 0xFFFFFFFAu, 6u, "----")]
    [InlineData(6u, InstancesOver, 0u, 24u, "----")]
    public void AnIndexedRecordTheGpuWroteStaysInsideTheBoundIndices(uint count, uint instances, uint first, uint bound, string expected)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var stripes = new Stripes(rig);
        var record = Record(rig);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, count, instances, first);
        stripes.State(pm4);
        stripes.Indirect(pm4, record, bound);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(expected, stripes.Drawn());
        Assert.Equal(new[] { count, instances, first }, rig.Read<uint>(record, 3));
    }

    [Theory]
    [InlineData(6u, 1u, true)]
    [InlineData(6u, IndirectArgumentGuard.MaxInstanceCount, true)]
    [InlineData(6u, InstancesOver, false)]
    [InlineData(VerticesOver, 1u, false)]
    public void AnAutomaticRecordTheGpuWroteDrawsNothingPastTheCaps(uint vertices, uint instances, bool drawn)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var record = Record(rig);
        var target = rig.ColorTarget(8, 8);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, vertices, instances, 0);
        rig.DrawMeshIndirect(pm4, new SceneState(8, 8).ColorTarget(0, target, 8, 8), SceneDraws.Quad(0.5f, 1, 0, 0), record);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.All(rig.ReadImage<uint>(target, 8, 8), pixel => Assert.Equal(drawn ? Red : 0u, pixel));
    }

    /// <summary>Records written before the pass: one guard serves all its draws and the pass is not split.</summary>
    [Fact]
    public void TheIndirectDrawsOfAPassShareOneGuardInsideIt()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var direct = Passes(indirect: false, out var none);
        var indirect = Passes(indirect: true, out var counts);
        Assert.Equal((0, 0), none);
        Assert.Equal((1, 2), counts);
        Assert.Equal(direct, indirect);
    }

    private long Passes(bool indirect, out (long Guards, long Records) counts)
    {
        using var rig = CreateRig()!;
        var stripes = new Stripes(rig);
        ulong[] records = [Record(rig), Record(rig)];
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[0], 6, 1, 6);
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[1], 6, 1, 18);
        stripes.State(pm4);
        for (var stripe = 0u; stripe < 4; stripe++)
        {
            if (indirect && stripe % 2 == 1) stripes.Indirect(pm4, records[stripe / 2]);
            else stripes.Direct(pm4, stripe);
        }

        var passes = rig.Host.RenderPassSerial;
        rig.Submit(pm4);
        passes = rig.Host.RenderPassSerial - passes;
        Assert.Empty(rig.Fatals);
        Assert.Equal("0123", stripes.Drawn());
        var guards = rig.Host.IndirectGuardCounts;
        counts = (guards.Draws, guards.DrawRecords);
        return passes;
    }

    /// <summary>
    /// A draw of the pass stores the instance count of a later draw's record, after the pass's first guard ran: the later
    /// draw's guard reads it again.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordAnEarlierDrawOfThePassStoresToIsReadAfterIt(bool vertexStage)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var stripes = new Stripes(rig);
        ulong[] records = [Record(rig), Record(rig)];
        var stored = Descriptors.Buffer(records[1] + 4, 4, 1, 20);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[0], 6, 1, 0);
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[1], 6, 0, 18);
        stripes.State(pm4);
        stripes.Indirect(pm4, records[0]);
        if (vertexStage) stripes.State(pm4, StoreWordFetchVertex, [1, 0, 0, 0, .. stored]);
        else stripes.State(pm4, pixelProgram: ScenePrograms.StoreUserWordColor, pixelData: [.. stored, 1]);
        stripes.Direct(pm4, 1);
        stripes.State(pm4);
        stripes.Indirect(pm4, records[1]);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 6u, 1u, 18u }, rig.Read<uint>(records[1], 3));
        Assert.Equal("01-3", stripes.Drawn());
        Assert.Equal(2, rig.Host.IndirectGuardCounts.Draws);
    }

    /// <summary>
    /// The index range is mapped for one stripe only. A record the GPU writes is not waited for: the guard stops at the
    /// mapped indices.
    /// </summary>
    [Theory]
    [InlineData(6u, 0u, "0---")]
    [InlineData(12u, 0u, "0---")]
    [InlineData(6u, 6u, "----")]
    public void ARecordOverAPartlyMappedIndexRangeStaysWithTheGpu(uint count, uint first, string expected)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var stripes = new Stripes(rig, SceneMemory.Base + SceneMemory.Size - 12, mapped: 6);
        var record = Record(rig);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, count, 1, first);
        stripes.State(pm4);
        stripes.Indirect(pm4, record);
        _ = rig.Host.TakeIndirectCounters();
        rig.Submit(pm4);
        var counters = rig.Host.TakeIndirectCounters();
        Assert.Empty(rig.Fatals);
        Assert.Equal("0", Regex.Match(counters, @"indirect_cpu=(\d+)").Groups[1].Value);
        Assert.Equal(expected, stripes.Drawn());
    }

    private static ulong GroupOutput(SceneRig rig)
    {
        var address = rig.Memory.Allocate(Threads * MaxGroups * 8, 256);
        rig.Memory.Write<uint>(address, Enumerable.Repeat(Untouched, (int)(Threads * MaxGroups * 2)).ToArray());
        return address;
    }

    /// <summary>Thread g of the dispatch writes record g of the output, which holds the first eight groups.</summary>
    private static ScenePm4 Consumer(SceneRig rig, ScenePm4 pm4, ulong output) =>
        rig.ComputeSetup(pm4, ComputeScenePrograms.MultiDimX,
            [.. Descriptors.Buffer(output, 8, Threads * MaxGroups, 20), Threads * MaxGroups, 1u, Threads, 1u, 1u], Threads);

    private static int GroupsRun(SceneRig rig, ulong output)
    {
        var words = rig.Read<uint>(output, (int)(Threads * MaxGroups * 2));
        var threads = Enumerable.Range(0, (int)(Threads * MaxGroups)).Count(index => words[index * 2] != Untouched);
        Assert.Equal(0, threads % (int)Threads);
        return threads / (int)Threads;
    }

    [Theory]
    [InlineData(3u, 1u, 1u, 3, 0)]
    [InlineData(65536u, 1u, 1u, 8, 0)]
    [InlineData(1u, 65536u, 1u, 1, 0)]
    [InlineData(1u, 1u, 65536u, 1, 0)]
    [InlineData(2u, 0u, 1u, 0, 0)]
    [InlineData(0xFFFFFFFFu, 0u, 1u, 0, 0)]
    // The cap is 2^24 groups in all (MetalRenderHost.IndirectGroupCap.cs), and no product of the counts may wrap below it.
    [InlineData((1u << 24) + 1, 1u, 1u, 0, 1)]
    [InlineData(1u << 13, 1u << 12, 1u, 0, 1)]
    [InlineData(1u << 9, 1u << 8, 1u << 8, 0, 1)]
    [InlineData(1u << 22, 1u << 22, 1u << 20, 0, 1)]
    [InlineData(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0, 1)]
    [InlineData(0x81818181u, 1u, 1u, 0, 1)]
    public void ADispatchRecordTheGpuWroteRunsNothingPastTheGroupLimit(uint x, uint y, uint z, int expected, int refused)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var record = Record(rig);
        var groups = GroupOutput(rig);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, x, y, z);
        Consumer(rig, pm4, groups).DispatchIndirect(record);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(expected, GroupsRun(rig, groups));
        Assert.Equal(refused, rig.Host.RefusedGroupCounts);
        Assert.Contains($"guard_refused={refused} ", rig.Host.TakeIndirectCounters(), StringComparison.Ordinal);
        Assert.Contains("guard_refused=0 ", rig.Host.TakeIndirectCounters(), StringComparison.Ordinal);
    }

    /// <summary>Indirect dispatches the stream does not order run beside each other behind one guard.</summary>
    [Fact]
    public void DispatchesThatMayOverlapShareOneGuard()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong[] records = [Record(rig), Record(rig), Record(rig)];
        ulong[] outputs = [GroupOutput(rig), GroupOutput(rig), GroupOutput(rig)];
        // A marked dispatch makes the host open concurrent compute encoders from then on.
        rig.Host.NextDispatchMayOverlap = true;
        var pm4 = new ScenePm4();
        for (var index = 0u; index < 3; index++)
        {
            IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[index], index + 1, 1, 1);
        }

        pm4.Event(ScenePm4.EventCsPartialFlush);
        for (var index = 0; index < 3; index++)
        {
            Consumer(rig, pm4, outputs[index]).DispatchIndirect(records[index]);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal([1, 2, 3], outputs.Select(address => GroupsRun(rig, address)));
        var counts = rig.Host.IndirectGuardCounts;
        Assert.Equal((1, 3), (counts.Dispatches, counts.DispatchRecords));
    }

    /// <summary>Dispatches the stream orders share a guard too while nothing writes their records behind it.</summary>
    [Theory]
    [InlineData(true, true, 1)]
    [InlineData(false, true, 1)]
    [InlineData(true, false, 3)]
    public void OrderedDispatchesShareAGuardNothingWroteBehind(bool concurrentEncoder, bool kept, int guards)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var saved = LiveSwitches.DispatchGuardsKept.Value;
        try
        {
            LiveSwitches.DispatchGuardsKept.SetNow(kept ? 1 : 0);
            ulong[] records = [Record(rig), Record(rig), Record(rig)];
            ulong[] outputs = [GroupOutput(rig), GroupOutput(rig), GroupOutput(rig)];
            rig.Host.NextDispatchMayOverlap = concurrentEncoder;
            var pm4 = new ScenePm4();
            for (var index = 0u; index < 3; index++)
            {
                IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[index], index + 1, 1, 1);
            }

            for (var index = 0; index < 3; index++)
            {
                pm4.Event(ScenePm4.EventCsPartialFlush);
                Consumer(rig, pm4, outputs[index]).DispatchIndirect(records[index]);
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            Assert.Equal([1, 2, 3], outputs.Select(address => GroupsRun(rig, address)));
            var counts = rig.Host.IndirectGuardCounts;
            Assert.Equal((guards, 3), (counts.Dispatches, counts.DispatchRecords));
        }
        finally
        {
            LiveSwitches.DispatchGuardsKept.SetNow(saved);
        }
    }

    /// <summary>
    /// A guard that runs beside the dispatch writing another record may read that record too early, so the dispatch that takes
    /// it, behind a flush, is guarded again.
    /// </summary>
    [Fact]
    public void ARecordWrittenBesideAGuardIsGuardedAgainBehindTheFlush()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        ulong[] records = [Record(rig), Record(rig)];
        ulong[] outputs = [GroupOutput(rig), GroupOutput(rig)];
        rig.Host.NextDispatchMayOverlap = true;
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[0], 2, 1, 1);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[1], 5, 1, 1);
        Consumer(rig, pm4, outputs[0]).DispatchIndirect(records[0]);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        Consumer(rig, pm4, outputs[1]).DispatchIndirect(records[1]);

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal([2, 5], outputs.Select(address => GroupsRun(rig, address)));
        var counts = rig.Host.IndirectGuardCounts;
        Assert.Equal((2, 2), (counts.Dispatches, counts.DispatchRecords));
    }

    /// <summary>One record written twice, each time before the dispatch that takes it: the second is guarded again.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARecordRewrittenBetweenTwoDispatchesIsGuardedAgain(bool concurrentEncoder)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var record = Record(rig);
        ulong[] outputs = [GroupOutput(rig), GroupOutput(rig)];
        rig.Host.NextDispatchMayOverlap = concurrentEncoder;
        var pm4 = new ScenePm4();
        for (var index = 0u; index < 2; index++)
        {
            IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, 2 + (index * 3), 1, 1);
            pm4.Event(ScenePm4.EventCsPartialFlush);
            Consumer(rig, pm4, outputs[index]).DispatchIndirect(record);
            pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal([2, 5], outputs.Select(address => GroupsRun(rig, address)));
        Assert.Equal(2, rig.Host.IndirectGuardCounts.Dispatches);
    }

    private const uint ThreadDimensions = 0x21;

    private static int ThreadsRun(SceneRig rig, ulong output)
    {
        var words = rig.Read<uint>(output, (int)(Threads * MaxGroups * 2));
        return Enumerable.Range(0, (int)(Threads * MaxGroups)).Count(index => words[index * 2] != Untouched);
    }

    /// <summary>
    /// Counts in threads are converted by the guard the group shares, and each dispatch runs exactly its threads, the last
    /// group in part. Ordered by the stream they share it too; without the switch each has a conversion pass of its own.
    /// </summary>
    [Theory]
    [InlineData(true, false, 1)]
    [InlineData(true, true, 1)]
    [InlineData(false, false, 0)]
    [InlineData(false, true, 0)]
    public void CountsInThreadsShareOneGuard(bool enabled, bool ordered, int guards)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var saved = LiveSwitches.OverlapThreadDispatch.Value;
        try
        {
            LiveSwitches.OverlapThreadDispatch.SetNow(enabled ? 1 : 0);
            uint[] threads = [Threads - 3, 1, (Threads * 3) + 5, 0];
            var records = threads.Select(_ => Record(rig)).ToArray();
            var outputs = threads.Select(_ => GroupOutput(rig)).ToArray();
            rig.Host.NextDispatchMayOverlap = true;
            var pm4 = new ScenePm4();
            for (var index = 0; index < threads.Length; index++)
            {
                IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[index], threads[index], 1, 1);
            }

            pm4.Event(ScenePm4.EventCsPartialFlush);
            for (var index = 0; index < threads.Length; index++)
            {
                if (ordered) pm4.Event(ScenePm4.EventCsPartialFlush);
                Consumer(rig, pm4, outputs[index]).DispatchIndirect(records[index], ThreadDimensions);
            }

            var overlapped = rig.Host.GuestDispatchOrder.Overlapped;
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            Assert.Equal(threads.Select(static count => (int)count), outputs.Select(address => ThreadsRun(rig, address)));
            var counts = rig.Host.IndirectGuardCounts;
            Assert.Equal((guards, guards * threads.Length), (counts.Dispatches, counts.DispatchRecords));
            // The dispatches that write the records run beside each other in every case.
            Assert.Equal((threads.Length - 1) * (enabled && !ordered ? 2 : 1), rig.Host.GuestDispatchOrder.Overlapped - overlapped);
        }
        finally
        {
            LiveSwitches.OverlapThreadDispatch.SetNow(saved);
        }
    }

    /// <summary>The counts of all three axes, the last group of each in part: every thread runs once, and none past them.</summary>
    [Theory]
    [InlineData(true, 10u, 13u, 3u)]
    [InlineData(false, 10u, 13u, 3u)]
    [InlineData(true, 4u, 8u, 5u)]
    [InlineData(true, 7u, 0u, 3u)]
    public void CountsInThreadsHoldOnEveryAxis(bool guarded, uint x, uint y, uint z)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint localX = 4, localY = 8, localZ = 2, width = 12, height = 16, depth = 6, total = width * height * depth;
        var saved = LiveSwitches.OverlapThreadDispatch.Value;
        try
        {
            LiveSwitches.OverlapThreadDispatch.SetNow(guarded ? 1 : 0);
            var record = Record(rig);
            var output = rig.Memory.Allocate(total * 8, 256);
            rig.Memory.Write<uint>(output, Enumerable.Repeat(Untouched, (int)total * 2).ToArray());
            var pm4 = new ScenePm4();
            IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, x, y, z);
            pm4.Event(ScenePm4.EventCsPartialFlush);
            // Thread (x, y, z) writes its place into the word of that place.
            rig.ComputeSetup(pm4, ComputeScenePrograms.MultiDimXYZ,
                [.. Descriptors.Buffer(output, 8, total, 20), width, height, localX, localY, localZ],
                localX, localY, localZ, groupIdY: true, groupIdZ: true, threadIdComponents: 2)
                .DispatchIndirect(record, ThreadDimensions);
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            var words = rig.Read<uint>(output, (int)total * 2);
            for (var index = 0u; index < total; index++)
            {
                var (atX, atY, atZ) = (index % width, index / width % height, index / (width * height));
                Assert.Equal(atX < x && atY < y && atZ < z ? atX | (atY << 10) | (atZ << 20) : Untouched, words[index * 2]);
            }
        }
        finally
        {
            LiveSwitches.OverlapThreadDispatch.SetNow(saved);
        }
    }

    /// <summary>Thread counts written again behind the guard that read them are converted again.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AThreadRecordRewrittenBetweenTwoDispatchesIsGuardedAgain(bool concurrentEncoder)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var record = Record(rig);
        ulong[] outputs = [GroupOutput(rig), GroupOutput(rig)];
        rig.Host.NextDispatchMayOverlap = concurrentEncoder;
        var pm4 = new ScenePm4();
        for (var index = 0u; index < 2; index++)
        {
            IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, record, 7 + (index * Threads), 1, 1);
            pm4.Event(ScenePm4.EventCsPartialFlush);
            Consumer(rig, pm4, outputs[index]).DispatchIndirect(record, ThreadDimensions);
            pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal([7, 7 + (int)Threads], outputs.Select(address => ThreadsRun(rig, address)));
        Assert.Equal(2, rig.Host.IndirectGuardCounts.Dispatches);
    }

    /// <summary>A program compiled with its group axes in another order gets its counts on those axes, or none past the cap.</summary>
    [Theory]
    [InlineData(new[] { 0, 1, 2 }, new uint[] { 3, 5, 7 }, new uint[] { 3, 5, 7 })]
    [InlineData(new[] { 1, 0, 2 }, new uint[] { 3, 5, 7 }, new uint[] { 5, 3, 7 })]
    [InlineData(new[] { 2, 0, 1 }, new uint[] { 3, 5, 7 }, new uint[] { 5, 7, 3 })]
    [InlineData(new[] { 2, 0, 1 }, new uint[] { 3, 0x10000, 7 }, new uint[] { 0x10000, 7, 3 })]
    [InlineData(new[] { 2, 0, 1 }, new uint[] { 3, 0x1000000, 7 }, new uint[] { 0, 0, 0 })]
    public void AGuardedDispatchRecordLandsOnTheProgramsAxes(int[] physicalAxisOfLogical, uint[] record, uint[] expected)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var address = rig.Memory.Upload<uint>(record, 256);
        using (MetalAutoreleasePool.Enter())
        {
            // A window is resident for the command buffer that was open when it was resolved.
            var encoder = rig.Host.EnsureComputeEncoder();
            var range = rig.Host.GuestMemory.Resolve(address, 12);
            var slot = rig.Host.EncodeDispatchGuard(encoder, in range, address, physicalAxisOfLogical);
            rig.Host.FlushAndWaitForGpu();
            Assert.Equal(expected, MemoryMarshal.Cast<byte, uint>(rig.Host.GuestMemory.RingSpanAt(slot.GpuAddress, 12)).ToArray());
        }
    }
}
