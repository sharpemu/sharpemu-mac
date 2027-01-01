// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class NativeOcclusionSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const ulong Ready = 1UL << 63;
    private static ulong Query(SceneRig rig) => rig.Memory.Allocate(256, 64);
    private static void Dump(ScenePm4 pm4, ulong address) => pm4.EventWithAddress(ScenePm4.EventPixelPipeStatDump, 1, address);
    private static ulong Delta(SceneRig rig, ulong query)
    {
        var words = rig.Read<ulong>(query, 32);
        ulong samples = 0;
        for (var block = 0; block < 16; block++)
        {
            Assert.Equal(Ready, words[block * 2] & Ready);
            Assert.Equal(Ready, words[block * 2 + 1] & Ready);
            samples += (words[block * 2 + 1] & ~Ready) - (words[block * 2] & ~Ready);
        }
        return samples;
    }

    [Fact]
    public void DefaultQueryModePublishesNativeSamplesUnlessExplicitlyDisabled()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = rig.ColorTarget(Size, Size);
        var query = Query(rig);
        var pm4 = new ScenePm4();
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        Dump(pm4, query);
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(pm4, query + 8);
        rig.Submit(pm4);
        var samples = Delta(rig, query);
        if (Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_NATIVE_OCCLUSION") == "0")
            Assert.Equal(16UL, samples);
        else
            Assert.Equal((ulong)Size * Size, samples);
        Assert.Equal(0xFF0000FFu, SceneDraws.Pixel(rig.ReadImage(target, Size, Size), Size, Size / 2, Size / 2));
    }

    // A draw with neither a colour nor a depth target writes nothing, but the DB counts the samples it covers, and a query
    // around it reads them. It used to be left out, so such a query read zero.
    [Theory]
    [InlineData(0u, false)]
    [InlineData(0u, true)]
    [InlineData(1u, false)]
    [InlineData(1u, true)]
    [InlineData(2u, true)]
    public void AQueryAroundADrawWithoutTargetsCountsTheSamplesItCovers(uint samplesLog2, bool scissored)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var small = Query(rig); var whole = Query(rig); var uncounted = Query(rig); var after = Query(rig);
        SceneState State(int left, int top, int right, int bottom, bool counts = true)
        {
            var state = new SceneState(Size, Size).ScreenScissor(left, top, right, bottom);
            state.Context[Cx.CbTargetMask] = 0;
            state.Context[Cx.PaScAaConfig] = samplesLog2 | (samplesLog2 << 4);
            state.Context[Cx.DbCountControl] = counts ? 1u << 8 : 0u;
            return state;
        }

        var pm4 = new ScenePm4();
        // The smaller area first: the next draw must not inherit the pass it made.
        Dump(pm4, small);
        rig.DrawMesh(pm4, scissored ? State(5, 3, 20, 17) : State(0, 0, 8, 8), SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(pm4, small + 8);
        Dump(pm4, whole);
        rig.DrawMesh(pm4, State(0, 0, (int)Size, (int)Size), SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(pm4, whole + 8);
        Dump(pm4, uncounted);
        rig.DrawMesh(pm4, State(0, 0, (int)Size, (int)Size, counts: false), SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(pm4, uncounted + 8);
        // Outside a query nobody reads the count, and the draw is still left out.
        rig.DrawMesh(pm4, State(0, 0, (int)Size, (int)Size), SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(pm4, after);
        Dump(pm4, after + 8);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var samples = 1UL << (int)samplesLog2;
        Assert.Equal((scissored ? 15UL * 14UL : 64UL) * samples, Delta(rig, small));
        Assert.Equal((ulong)Size * Size * samples, Delta(rig, whole));
        Assert.Equal(0UL, Delta(rig, uncounted));
        Assert.Equal(0UL, Delta(rig, after));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var count));
        Assert.Equal(((scissored ? 15UL * 14UL : 64UL) + ((ulong)Size * Size)) * samples, count);
    }

    // How a title measures how much of a light is visible (Ghost of Tsushima's glare): the samples of a shape with the depth
    // test over those of the same shape without it. The second draw binds no depth target.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheShareOfAShapeInSightIsItsTestedCountOverItsUntestedOne(bool laterSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var depth = new DepthRig(rig, Size, Size, 3);
        var tested = Query(rig); var untested = Query(rig);
        var pm4 = depth.Pm4;
        var occluder = depth.State().DepthControl(true, true, CompareFunc.Always);
        occluder.Context[Cx.DbCountControl] = 0;
        depth.Draw(occluder, depth.Full(0.1f, 0, 0, 0));
        depth.Draw(occluder, depth.Rect(0.9f, 0, 0, 0, 0, 0, (int)Size / 4, (int)Size));
        SceneState Shape(bool test)
        {
            var state = depth.State().DepthControl(test, false, CompareFunc.GreaterEqual);
            state.Context[Cx.CbTargetMask] = 0;
            state.Context[Cx.DbCountControl] = 1u << 8;
            return state;
        }

        var shape = depth.Rect(0.5f, 1, 0, 0, 0, 0, (int)Size, (int)Size / 2);
        Dump(pm4, tested);
        rig.DrawMesh(pm4, Shape(true), shape);
        Dump(pm4, tested + 8);
        if (laterSubmission)
        {
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        Dump(pm4, untested);
        rig.DrawMesh(pm4, Shape(false), shape);
        Dump(pm4, untested + 8);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal((ulong)Size * Size / 2, Delta(rig, untested));
        Assert.Equal((ulong)Size * Size * 3 / 8, Delta(rig, tested));
    }

    [Fact]
    public void DisabledCountingPassesDoNotReduceOrChangeTheCounter()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var targets = new[] { rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size) };
        var seed = new ScenePm4();
        var counted = new SceneState(Size, Size).ColorTarget(0, targets[0], Size, Size);
        counted.Context[Cx.DbCountControl] = 1u << 8;
        // The counter runs from its first use on (NativeOcclusionSceneTests.OnUse.cs).
        Dump(seed, Query(rig));
        rig.DrawMesh(seed, counted, SceneDraws.Quad(0.1f, 1, 0, 0));
        rig.Submit(seed);
        var before = rig.Host.NativeOcclusionTotals;
        var sparse = rig.Memory.Allocate(128, 64);
        const ulong Sentinel = 0x123456789ABCDEF0;
        for (var i = 0; i < 16; i++) rig.Memory.Write64(sparse + (ulong)i * 8, Sentinel);
        var pm4 = new ScenePm4();
        foreach (var target in targets)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
            state.Context[Cx.DbCountControl] = 0;
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
            // Only hardware block three is selected; it publishes the ready-only
            // word and must not make this disabled pass produce a prefix snapshot.
            pm4.EventWithAddress(ScenePm4.EventPixelPipeStatControl, 1, (3UL << 9) | (8UL << 11));
            Dump(pm4, sparse);
        }
        rig.Submit(pm4);
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var count));
        Assert.Equal((ulong)Size * Size, count);
        var totals = rig.Host.NativeOcclusionTotals;
        Assert.Equal(before.Reductions, totals.Reductions);
        Assert.True(totals.UnusedPasses - before.UnusedPasses >= 3, $"Expected three disabled passes: {totals}.");
        Assert.True(totals.InitializedSlots - before.InitializedSlots < 32);
        var words = rig.Read<ulong>(sparse, 16);
        for (var i = 0; i < words.Length; i++) Assert.Equal(i == 12 ? Ready : Sentinel, words[i]);
        foreach (var target in targets)
            Assert.Equal(0xFF0000FFu, SceneDraws.Pixel(rig.ReadImage(target, Size, Size), Size, Size / 2, Size / 2));
    }

    [Fact]
    public void CountingModeTransitionsAndEmptySnapshotsPreserveEarlierResults()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        var first = Query(rig); var second = Query(rig);
        var pm4 = new ScenePm4();
        Dump(pm4, first);
        state.Context[Cx.DbCountControl] = 1u << 8;
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(pm4, first + 8);
        Dump(pm4, second);
        state.Context[Cx.DbCountControl] = 0;
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 0, 1, 0));
        state.Context[Cx.DbCountControl] = (1u << 8) | 1u;
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 0, 1, 0));
        state.Context[Cx.DbCountControl] = 1u << 8;
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 0, 0, 1));
        Dump(pm4, second + 8);
        rig.Submit(pm4);
        Assert.Equal((ulong)Size * Size, Delta(rig, first));
        Assert.Equal((ulong)Size * Size, Delta(rig, second));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var count));
        Assert.Equal(2UL * Size * Size, count);
        Assert.True(rig.Host.NativeOcclusionTotals.InitializedSlots < 32);
    }

    [Fact]
    public void HiddenVisibleAndEmptyQueriesKeepDistinctSnapshotsWithoutSplittingEveryDump()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var d = new DepthRig(rig, Size, Size, 3);
        var setup = d.State().DepthControl(true, true, CompareFunc.Always);
        setup.Context[Cx.DbCountControl] = 0;
        d.Draw(setup, d.Full(0.25f, 1, 0, 0));
        var tested = d.State().DepthControl(true, false, CompareFunc.Less);
        tested.Context[Cx.DbCountControl] = 1u << 8;
        var hidden = Query(rig); var visible = Query(rig); var empty = Query(rig);
        Dump(d.Pm4, hidden);
        d.Draw(tested, d.Full(0.75f, 0, 1, 0));
        Dump(d.Pm4, hidden + 8);
        Dump(d.Pm4, visible);
        d.Draw(tested, d.Full(0.1f, 0, 1, 0));
        d.Draw(tested, d.Full(0.1f, 0, 1, 0));
        Dump(d.Pm4, visible + 8);
        Dump(d.Pm4, empty); Dump(d.Pm4, empty + 8);
        rig.Submit(d.Pm4);
        Assert.Equal(0UL, Delta(rig, hidden));
        Assert.Equal(2UL * Size * Size, Delta(rig, visible));
        Assert.Equal(0UL, Delta(rig, empty));
        var totals = rig.Host.NativeOcclusionTotals;
        Assert.Equal(6, totals.Dumps);
        Assert.True(totals.Reductions < totals.Dumps, $"Each dump split a pass: {totals}.");
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var count));
        Assert.Equal(2UL * Size * Size, count);
    }

    [Fact]
    public void ResetAndSparseDumpPreserveOtherBytesAndQueues()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        // The counter runs from its first use on (NativeOcclusionSceneTests.OnUse.cs): a guest that reads its value resets it first.
        Assert.True(rig.Host.ResetOcclusionCounter(0));
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        rig.Submit(pm4);
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var drawn));
        Assert.Equal((ulong)Size * Size, drawn);
        var result = rig.Memory.Allocate(128, 64);
        for (var i = 0; i < 16; i++) rig.Memory.Write64(result + (ulong)i * 8, 0x123456789ABCDEF0);
        Assert.True(rig.Host.DumpOcclusionCounter(0, result, 9, 32));
        Assert.True(rig.Host.ResetOcclusionCounter(1));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var unchanged));
        Assert.Equal(drawn, unchanged);
        var words = rig.Read<ulong>(result, 16);
        for (var i = 0; i < words.Length; i++)
            Assert.Equal(i == 0 ? Ready | drawn : i == 12 ? Ready : 0x123456789ABCDEF0UL, words[i]);
        Assert.True(rig.Host.ResetOcclusionCounter(0));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var reset));
        Assert.Equal(0UL, reset);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void QueryPairsRemainCorrectAcrossCommandBuffersAndReusedGuestMemory(bool visible)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        var query = Query(rig);
        for (var round = 0; round < 4; round++)
        {
            // A previous ready pair must not become the result of a new empty query.
            var begin = new ScenePm4(); Dump(begin, query); rig.Submit(begin);
            var end = new ScenePm4();
            if (visible && (round & 1) == 0) rig.DrawMesh(end, state, SceneDraws.Quad(0.1f, 1, 0, 0));
            Dump(end, query + 8); rig.Submit(end);
            Assert.Equal(visible && (round & 1) == 0 ? (ulong)Size * Size : 0UL, Delta(rig, query));
        }
    }
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void ClearedQueryMemoryAndPendingPredicationRespectVisibility(bool visible, bool noWait)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var query = Query(rig);
        // Seed a stale visible pair, then replace it through guest WRITE_DATA.
        for (var block = 0; block < 16; block++)
        {
            rig.Memory.Write64(query + (ulong)block * 16, Ready);
            rig.Memory.Write64(query + (ulong)block * 16 + 8, Ready | 123);
        }
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        var pm4 = new ScenePm4();
        var clear = new uint[67];
        clear[0] = 1u << 8; clear[1] = (uint)query; clear[2] = (uint)(query >> 32);
        pm4.Packet(ScenePm4.OpWriteData, clear);
        Dump(pm4, query);
        if (visible) rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0, right: 0f));
        Dump(pm4, query + 8);
        pm4.SetPredication(1, true, noWait, false, query);
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 0, 1, 0, left: 0f), predicated: true);
        rig.Submit(pm4);
        var pixel = SceneDraws.Pixel(rig.ReadImage(target, Size, Size), Size, Size * 3 / 4, Size / 2);
        Assert.Equal(visible || noWait ? 0xFF00FF00u : 0u, pixel);
        Assert.Equal(visible ? (ulong)Size * Size / 2 : 0UL, Delta(rig, query));
    }

    [Fact]
    public void PacketResetAndComputeQueueLeaveGraphicsCounterIndependent()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        var query = Query(rig);
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        // The counter runs from its first use on (NativeOcclusionSceneTests.OnUse.cs): a guest that reads its value resets it first.
        Assert.True(rig.Host.ResetOcclusionCounter(0));
        var graphics = new ScenePm4();
        rig.DrawMesh(graphics, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        rig.Submit(graphics);
        var compute = new ScenePm4().Event(ScenePm4.EventPixelPipeStatReset);
        Dump(compute, query); Dump(compute, query + 8);
        rig.Submit(compute.ToArray(), queue: 0x20);
        Assert.Equal(0UL, Delta(rig, query));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var graphicsCount));
        Assert.Equal((ulong)Size * Size, graphicsCount);
        rig.Submit(new ScenePm4().Event(ScenePm4.EventPixelPipeStatReset));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var reset));
        Assert.Equal(0UL, reset);
    }

    // A pass that goes on across a switch to another queue and back (SHARPEMU_METAL_V2_OCCLUSION_QUEUE_KEEPS_PASS) adds
    // each draw to the count of the queue it was drawn on, as ending the pass at each switch did.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APassAcrossAQueueSwitchKeepsEachQueuesCount(bool keepPass)
    {
        // On a busy host the held commit can fall due by its age between two of the buffers, which ends the pass as well: the
        // counts have to be right then too, and one of a few runs goes without it.
        for (var run = 1; CountsAcrossAQueueSwitch(keepPass) is { } kept; run++)
        {
            if (keepPass ? kept >= 2 : kept == 0) return;
            Assert.True(keepPass && run < 5, $"{kept} switches kept the pass");
        }
    }

    // The queue switches that kept the pass open, or null without a device.
    private long? CountsAcrossAQueueSwitch(bool keepPass)
    {
        using var rig = CreateRig();
        if (rig is null) return null;
        rig.Host.NativeOcclusionEnabled = true;
        rig.Host.OcclusionQueueKeepsPass = keepPass;
        var graphicsQuery = Query(rig);
        var computeQuery = Query(rig);
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        var first = new ScenePm4();
        Dump(first, graphicsQuery);
        rig.DrawMesh(first, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        var compute = new ScenePm4();
        Dump(compute, computeQuery);
        Dump(compute, computeQuery + 8);
        var second = new ScenePm4();
        rig.DrawMesh(second, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        Dump(second, graphicsQuery + 8);
        var keptBefore = rig.Host.OcclusionQueueSwitchesKept;
        rig.Enqueue(first.ToArray());
        rig.Enqueue(compute.ToArray(), queue: 0x20);
        rig.Enqueue(second.ToArray());
        rig.Drain();
        Assert.Equal(2UL * Size * Size, Delta(rig, graphicsQuery));
        Assert.Equal(0UL, Delta(rig, computeQuery));
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var graphicsCount));
        Assert.Equal(2UL * Size * Size, graphicsCount);
        return rig.Host.OcclusionQueueSwitchesKept - keptBefore;
    }

    [Fact]
    public void MoreThanOneBatchOfDumpsPreservesEverySnapshot()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        const int count = 4100;
        var results = rig.Memory.Allocate(count * 256, 64);
        var target = rig.ColorTarget(Size, Size);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        var pm4 = new ScenePm4();
        for (var i = 0; i < count; i++)
        {
            if (i == 0 || i == 4096) rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
            Dump(pm4, results + (ulong)i * 256);
        }
        rig.Submit(pm4);
        var words = rig.Read<ulong>(results, count * 32);
        for (var i = 0; i < count; i++)
            Assert.Equal(Ready | ((ulong)Size * Size * (i < 4096 ? 1UL : 2UL)), words[i * 32]);
    }

    // Every pass dumps into a result buffer of its own, so one command buffer's held snapshots read from as many
    // buffers as it has passes: past the scatter's old limit of 32 they still land through one dispatch.
    [Fact]
    public void DumpsFromMoreThanThirtyTwoPassesLandThroughOneScatter()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        const int passes = 48;
        var targets = new[] { rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size) };
        var results = rig.Memory.Allocate(passes * 256, 64);
        var before = rig.Host.LabelScatterTotals;
        var pm4 = new ScenePm4();
        for (var i = 0; i < passes; i++)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, targets[i % 2], Size, Size);
            state.Context[Cx.DbCountControl] = 1u << 8;
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
            Dump(pm4, results + (ulong)i * 256);
        }
        rig.Submit(pm4);
        var words = rig.Read<ulong>(results, passes * 32);
        for (var i = 0; i < passes; i++)
        {
            Assert.Equal(Ready | ((ulong)Size * Size * (ulong)(i + 1)), words[i * 32]);
            for (var block = 1; block < 16; block++) Assert.Equal(Ready, words[i * 32 + block * 2]);
        }
        var after = rig.Host.LabelScatterTotals;
        Assert.True(after.Batches > before.Batches, $"The dumps did not land through the scatter: {before} -> {after}.");
        Assert.Equal(before.Declined, after.Declined);
    }

    [Fact]
    public void BatchBudgetWaitsForCompletedStorageWithoutLosingDrawsOrDumps()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        rig.Host.NativeOcclusionBatchBudget = 2;
        var targets = new[] { rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size) };
        var query = Query(rig);
        var pm4 = new ScenePm4();
        Dump(pm4, query);
        for (var i = 0; i < 12; i++)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, targets[i % 2], Size, Size);
            state.Context[Cx.DbCountControl] = 1u << 8;
            rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        }
        Dump(pm4, query + 8);
        rig.Submit(pm4);
        Assert.Equal(12UL * Size * Size, Delta(rig, query));
        var totals = rig.Host.NativeOcclusionTotals;
        Assert.Equal(2, totals.Buffers);
        Assert.True(totals.BudgetWaits > 0, $"The tiny budget did not exercise backpressure: {totals}.");
        // Room is made before a draw takes its resources: the wait can commit the submission it would have taken them in.
        Assert.Equal(0, rig.Host.EncodedAfterCommit);
        foreach (var target in targets)
            Assert.Equal(0xFF0000FFu, SceneDraws.Pixel(rig.ReadImage(target, Size, Size), Size, Size / 2, Size / 2));
    }

}
