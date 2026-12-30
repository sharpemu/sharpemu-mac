// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Indirect arguments the guest CPU wrote, and records a shader of the same submission overwrites, pinned against upstream's
/// command-processor fetch (GpuCommandInterpreter.DispatchIndirectAt, IndirectArgumentWindow).
/// <para>
/// Upstream fetches an indirect dispatch's record when the packet is interpreted, but only keeps the fetched operand when the
/// CPU holds the record's bytes and the dispatch's OWN shader then overwrites them (IndirectArgumentWindow.BeforeShaderWrite,
/// the record's <c>FetchedArguments</c>, IRenderHost.PrepareFetchedDispatchArguments); a later indirect packet over the same
/// record, with no synchronisation between, then reads that kept operand. A record any other shader wrote is read when the
/// dispatch executes (Fetch returns null: ShaderWritesOverlap, HasGpuWrittenCommandData), as is a record the CPU wrote and
/// nothing overwrote. Metal takes part in the window since the fetch-time port (MetalRenderHost.IndirectArgumentFetch.cs).
/// </para>
/// </summary>
public sealed class IndirectArgumentSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Threads = 64;
    private const uint MaxGroups = 8;
    private const uint Untouched = 0xFFFFFFFF;

    private static uint[] Vsharp(ulong address, uint stride, uint records) => Descriptors.Buffer(address, stride, records, 20);

    private sealed record Scene(ulong Arguments, ulong Output);

    private static Scene Build(SceneRig rig, uint[] record)
    {
        var arguments = rig.Memory.Upload<uint>([.. record, 0xAAAAAAAA], 256);
        var output = rig.Memory.Allocate(Threads * MaxGroups * 8, 256);
        rig.Memory.Write<uint>(output, Enumerable.Repeat(Untouched, (int)(Threads * MaxGroups * 2)).ToArray());
        return new Scene(arguments, output);
    }

    /// <summary>MultiDimX: thread g of the dispatch writes record g (two words) of the output; the record count says how many groups ran.</summary>
    private static ScenePm4 Consumer(SceneRig rig, ScenePm4 pm4, Scene scene) =>
        rig.ComputeSetup(pm4, ComputeScenePrograms.MultiDimX,
            [.. Vsharp(scene.Output, 8, Threads * MaxGroups), Threads * MaxGroups, 1u, Threads, 1u, 1u], Threads);

    /// <summary>MultiDimX writes a record per thread; the groups that ran are the output records it touched.</summary>
    private static uint GroupsRun(SceneRig rig, Scene scene)
    {
        var words = rig.Read<uint>(scene.Output, (int)(Threads * MaxGroups * 2));
        var threads = Enumerable.Range(0, (int)(Threads * MaxGroups)).Count(index => words[index * 2] != Untouched || words[(index * 2) + 1] != Untouched);
        Assert.Equal(0, threads % (int)Threads);
        return (uint)(threads / (int)Threads);
    }

    /// <summary>A producer: one wave writes {x, y, z} over the record at <paramref name="record"/> (lane t &lt; 3 writes word t).</summary>
    private static ScenePm4 Producer(SceneRig rig, ScenePm4 pm4, ulong record, uint x, uint y, uint z) =>
        rig.ComputeSetup(pm4, ComputeScenePrograms.WriteDispatchArgs, [.. Vsharp(record, 4, 3), x, y, z], Threads);

    /// <summary>One group of the producer: the record's first three words are written on the GPU.</summary>
    internal static void WriteRecordOnTheGpu(SceneRig rig, ScenePm4 pm4, ulong record, uint x, uint y, uint z) =>
        Producer(rig, pm4, record, x, y, z).DispatchDirect(1, 1, 1);

    /// <summary>The same through a buffer of that many bytes: every record in it is one GPU work may write, and the rest keep their words.</summary>
    internal static void WriteRecordsOnTheGpu(SceneRig rig, ScenePm4 pm4, ulong records, uint bytes, uint x, uint y, uint z) =>
        rig.ComputeSetup(pm4, ComputeScenePrograms.WriteDispatchArgs, [.. Vsharp(records, 4, bytes / 4), x, y, z], Threads).DispatchDirect(1, 1, 1);

    // ------------------------------------------------------------------ (a) CPU-written record

    [Theory]
    [InlineData(3u, true)]
    [InlineData(3u, false)]
    [InlineData(1u, true)]
    [InlineData(5u, true)]
    public void AnIndirectDispatchWhoseRecordTheCpuWroteBeforeTheSubmissionRunsThoseGroups(uint groups, bool setBase)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [groups, 1u, 1u]);
        var pm4 = new ScenePm4();
        Consumer(rig, pm4, scene);
        if (setBase) pm4.DispatchIndirect(scene.Arguments);
        else pm4.DispatchIndirectInline(scene.Arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(groups, GroupsRun(rig, scene));
        Assert.Equal(new[] { groups, 1u, 1u, 0xAAAAAAAAu }, rig.Read<uint>(scene.Arguments, 4));
    }

    /// <summary>The record is rewritten by the CPU between two submissions: each dispatch runs the groups it was submitted with.</summary>
    [Fact]
    public void ARecordTheCpuRewritesBetweenSubmissionsIsReadAgainEachTime()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [2u, 1u, 1u]);
        foreach (var groups in new[] { 2u, 6u, 1u, 4u })
        {
            rig.Memory.Write<uint>(scene.Arguments, [groups, 1u, 1u]);
            rig.Memory.Write<uint>(scene.Output, Enumerable.Repeat(Untouched, (int)(Threads * MaxGroups * 2)).ToArray());
            var pm4 = new ScenePm4();
            Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
            rig.Submit(pm4);
            Assert.Equal(groups, GroupsRun(rig, scene));
        }
    }

    // ------------------------------------------------------------------ (a) for draws

    [Theory]
    [InlineData(6u, true)]
    [InlineData(0u, false)]
    public void AnIndirectDrawWhoseRecordTheCpuWroteBeforeTheSubmissionDrawsThoseVertices(uint vertexCount, bool drawn)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var arguments = rig.Memory.Upload<uint>([vertexCount, 1u, 0u, 0u], 256);
        var target = rig.ColorTarget(8, 8);
        var state = new SceneState(8, 8).ColorTarget(0, target, 8, 8);
        var pm4 = rig.DrawMeshIndirect(new ScenePm4(), state, SceneDraws.Quad(0.5f, 1, 0, 0), arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var pixels = rig.ReadImage<uint>(target, 8, 8);
        Assert.All(pixels, pixel => Assert.Equal(drawn ? 0xFF0000FFu : 0u, pixel));
    }

    // ------------------------------------------------------------------ (b) an earlier dispatch overwrites the record

    /// <summary>
    /// An EARLIER, direct dispatch overwrites the record the CPU wrote, with no synchronisation before the indirect dispatch.
    /// Upstream: the writer is not the indirect dispatch itself, so its write ends the record's window and the packet reads the
    /// record when it executes: the producer's counts. Metal reads at execution as well.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndirectDispatchReadsTheRecordAnEarlierDispatchOverwroteInTheSameSubmission(bool synchronized)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [5u, 1u, 1u]);
        var pm4 = new ScenePm4();
        Producer(rig, pm4, scene.Arguments, 2, 1, 1).DispatchDirect(1, 1, 1);
        if (synchronized) pm4.Event(ScenePm4.EventCsPartialFlush);
        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 2u, 1u, 1u }, rig.Read<uint>(scene.Arguments, 3));
        Assert.Equal(2u, GroupsRun(rig, scene));
    }

    // ------------------------------------------------------------------ (b') the dispatch overwrites its own record

    /// <summary>
    /// An indirect dispatch (record the CPU wrote: one group) whose own shader overwrites its record with {3, 1, 1}, then, with no
    /// synchronisation, a second indirect dispatch over the same record. Upstream keeps the operand the first packet fetched
    /// (IndirectArgumentWindow.BeforeShaderWrite on the executing record) and the second packet reads that: ONE group, the counts
    /// the CP saw before the first dispatch's shader ran. Metal the same (SHARPEMU_METAL_V2_INDIRECT_FETCH=0: three groups).
    /// </summary>
    [Fact]
    public void AnIndirectDispatchAfterOneThatOverwroteItsOwnRecordReadsTheOperandTheFirstFetched()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [1u, 1u, 1u]);
        var pm4 = new ScenePm4();
        // First: an indirect dispatch of the producer over the record (one group), which writes {3, 1, 1} into it.
        Producer(rig, pm4, scene.Arguments, 3, 1, 1).DispatchIndirect(scene.Arguments);
        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 3u, 1u, 1u }, rig.Read<uint>(scene.Arguments, 3));
        Assert.Equal(1u, GroupsRun(rig, scene));
    }

    /// <summary>
    /// After the self-overwriting dispatch: what lies between it and the later indirect dispatch. Nothing but another indirect
    /// packet over the record, or a command-processor write elsewhere: the kept operand still serves (one group). A
    /// command-processor write over the record ends it (IndirectArgumentWrites.Invalidate): the packet reads the record when it
    /// executes, the CP's {2, 1, 1}.
    /// </summary>
    [Theory]
    [InlineData("second-indirect-packet", 1u)]
    [InlineData("write-data-elsewhere", 1u)]
    [InlineData("write-data-over-the-record", 2u)]
    public void AKeptOperandServesLaterPacketsUntilSomethingEndsIt(string between, uint expectedGroups)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [1u, 1u, 1u]);
        var scratch = rig.Memory.Upload<uint>([0u, 0u, 0u, 0u], 256);
        var pm4 = new ScenePm4();
        Producer(rig, pm4, scene.Arguments, 3, 1, 1).DispatchIndirect(scene.Arguments);
        switch (between)
        {
            case "second-indirect-packet":
                Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
                break;
            case "write-data-elsewhere":
                pm4.Packet(ScenePm4.OpWriteData, 1u << 8, (uint)scratch, (uint)(scratch >> 32), 2u, 1u, 1u);
                break;
            case "write-data-over-the-record":
                pm4.Packet(ScenePm4.OpWriteData, 1u << 8, (uint)scene.Arguments, (uint)(scene.Arguments >> 32), 2u, 1u, 1u);
                break;
        }

        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(expectedGroups, GroupsRun(rig, scene));
    }

    /// <summary>
    /// Another writer between the self-overwriting dispatch and the next indirect packet over its record, with no
    /// synchronisation: upstream records that writer before it reaches the packet, its write ends the kept operand
    /// (BeforeShaderWrite from a writer that is not the executing record), and the packet reads the record when it executes:
    /// {2, 1, 1}, two groups. The writer is a direct dispatch's shader, or a draw's pixel shader storing 2 over the record's
    /// first word; Metal holds either unrecorded when the packet is fetched (IndirectArgumentWindow.Fetch settles it first).
    /// </summary>
    [Theory]
    [InlineData("direct-dispatch")]
    [InlineData("draw")]
    public void AnotherWriterAfterASelfOverwriteEndsTheKeptOperand(string writer)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [1u, 1u, 1u]);
        var pm4 = new ScenePm4();
        Producer(rig, pm4, scene.Arguments, 3, 1, 1).DispatchIndirect(scene.Arguments);
        if (writer == "direct-dispatch")
        {
            Producer(rig, pm4, scene.Arguments, 2, 1, 1).DispatchDirect(1, 1, 1);
        }
        else
        {
            var target = rig.ColorTarget(8, 8);
            rig.DrawMesh(pm4, new SceneState(8, 8).ColorTarget(0, target, 8, 8), SceneDraws.Quad(0.5f, 1, 0, 0),
                ScenePrograms.StoreUserWordColor, [.. Vsharp(scene.Arguments, 4, 1), 2u]);
        }

        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 2u, 1u, 1u }, rig.Read<uint>(scene.Arguments, 3));
        Assert.Equal(2u, GroupsRun(rig, scene));
    }

    /// <summary>
    /// (b') in thread units (DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS, which Metal converts to groups on the GPU when it reads
    /// the record there): the record the CPU wrote says 64 threads (one group), the first dispatch's shader overwrites it with
    /// 192, and a second thread-unit indirect dispatch over it, with no synchronisation, runs the kept 64 threads: one group.
    /// </summary>
    [Fact]
    public void AThreadUnitIndirectDispatchAfterOneThatOverwroteItsOwnRecordRunsTheThreadsTheFirstFetched()
    {
        const uint threadDimensions = 1u | (1u << 5);
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [Threads, 1u, 1u]);
        var pm4 = new ScenePm4();
        Producer(rig, pm4, scene.Arguments, 3 * Threads, 1, 1).DispatchIndirect(scene.Arguments, threadDimensions);
        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments, threadDimensions);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 3 * Threads, 1u, 1u }, rig.Read<uint>(scene.Arguments, 3));
        Assert.Equal(1u, GroupsRun(rig, scene));
    }

    /// <summary>
    /// Thread counts only the GPU knows. The output holds the first 512 threads. A count of more groups than a record may ask
    /// for (MetalRenderHost.IndirectGroupCap.cs) runs nothing and is counted, up to the largest: it may not wrap round.
    /// </summary>
    [Theory]
    [InlineData(0u, 0, 0)]
    [InlineData(1u, 1, 0)]
    [InlineData(65u, 65, 0)]
    [InlineData(70000u * Threads, (int)(Threads * MaxGroups), 0)]
    [InlineData((Threads << 24) + 1, 0, 1)]
    [InlineData(0xFFFFFFFFu, 0, 1)]
    public void AThreadUnitIndirectDispatchRunsTheThreadsTheGpuWrote(uint threads, int expected, int refused)
    {
        const uint threadDimensions = 1u | (1u << 5);
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [0u, 0u, 0u]);
        var pm4 = new ScenePm4();
        WriteRecordOnTheGpu(rig, pm4, scene.Arguments, threads, 1, 1);
        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments, threadDimensions);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var words = rig.Read<uint>(scene.Output, (int)(Threads * MaxGroups * 2));
        var ran = Enumerable.Range(0, (int)(Threads * MaxGroups)).Where(index => words[index * 2] != Untouched).ToArray();
        Assert.Equal(Enumerable.Range(0, expected), ran);
        Assert.Equal(refused, rig.Host.RefusedGroupCounts);
    }

    /// <summary>
    /// (b') for draws: an indirect draw (the CPU wrote six vertices) whose own pixel shader overwrites its record's vertex count
    /// with zero, then, with no synchronisation, a second indirect draw over the same record into another target. Upstream
    /// keeps the operand the first packet fetched (BeforeShaderWrite on the executing record) and the second packet draws from
    /// it: six vertices, both targets covered.
    /// </summary>
    [Fact]
    public void AnIndirectDrawAfterOneThatOverwroteItsOwnRecordDrawsTheOperandTheFirstFetched()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var arguments = rig.Memory.Upload<uint>([6u, 1u, 0u, 0u], 256);
        var first = rig.ColorTarget(8, 8);
        var second = rig.ColorTarget(8, 8);
        var pm4 = rig.DrawMeshIndirect(new ScenePm4(), new SceneState(8, 8).ColorTarget(0, first, 8, 8), SceneDraws.Quad(0.5f, 1, 0, 0),
            arguments, ScenePrograms.StoreUserWordColor, [.. Vsharp(arguments, 4, 1), 0u]);
        rig.DrawMeshIndirect(pm4, new SceneState(8, 8).ColorTarget(0, second, 8, 8), SceneDraws.Quad(0.5f, 1, 0, 0), arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 0u, 1u, 0u, 0u }, rig.Read<uint>(arguments, 4));
        Assert.All(rig.ReadImage<uint>(first, 8, 8), pixel => Assert.Equal(0xFF0000FFu, pixel));
        Assert.All(rig.ReadImage<uint>(second, 8, 8), pixel => Assert.Equal(0xFF0000FFu, pixel));
    }

    /// <summary>
    /// The interpreter takes a register or ticket table captured at submit unless the host says
    /// GPU work may have written it (HasGpuWrittenCommandData). Metal cannot tell for tables (work its worker holds
    /// unrecorded, GPU stores that already landed), so it keeps answering true there, as before the window, while it answers
    /// the window's own question (HasGpuWrittenIndirectArguments) for a record only the CPU wrote: no.
    /// </summary>
    [Fact]
    public void TheHostKeepsReReadingCommandTablesWhileTheWindowTakesCpuRecords()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var record = rig.Memory.Upload<uint>([1u, 1u, 1u, 0u], 256);
        SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost host = rig.Host;
        Assert.True(host.HasGpuWrittenCommandData(record, 12));
        Assert.False(host.HasGpuWrittenIndirectArguments(record, 12));
    }

    /// <summary>
    /// A kept operand does not outlive its submission: the first submission's indirect dispatch overwrites its own record
    /// with {3, 1, 1} (kept: one group), and the next submission's indirect dispatch over the record, with no packet between,
    /// reads the record as the GPU left it: three groups. The window is cleared when a submission ends and when one starts
    /// (GpuCommandInterpreter); nothing else ends the kept record here, since Metal's window does not compare the record's
    /// bytes (MetalRenderHost.IndirectArgumentFetch.cs).
    /// </summary>
    [Fact]
    public void AKeptOperandEndsWithItsSubmission()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [1u, 1u, 1u]);
        var first = new ScenePm4();
        Producer(rig, first, scene.Arguments, 3, 1, 1).DispatchIndirect(scene.Arguments);
        rig.Submit(first);
        Assert.Equal(new[] { 3u, 1u, 1u }, rig.Read<uint>(scene.Arguments, 3));
        var second = new ScenePm4();
        Consumer(rig, second, scene).DispatchIndirect(scene.Arguments);
        rig.Submit(second);
        Assert.Empty(rig.Fatals);
        Assert.Equal(3u, GroupsRun(rig, scene));
    }

    /// <summary>
    /// (b) for draws: an earlier direct dispatch overwrites an indirect draw's record (the CPU wrote zero vertices) with six
    /// vertices, no synchronisation between. Not the draw's own write, so the draw reads its record when it executes: drawn.
    /// </summary>
    [Fact]
    public void AnIndirectDrawReadsTheRecordAnEarlierDispatchOverwroteInTheSameSubmission()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var arguments = rig.Memory.Upload<uint>([0u, 1u, 0u, 0u], 256);
        var target = rig.ColorTarget(8, 8);
        var state = new SceneState(8, 8).ColorTarget(0, target, 8, 8);
        var pm4 = Producer(rig, new ScenePm4(), arguments, 6, 1, 0).DispatchDirect(1, 1, 1);
        rig.DrawMeshIndirect(pm4, state, SceneDraws.Quad(0.5f, 1, 0, 0), arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(new[] { 6u, 1u, 0u, 0u }, rig.Read<uint>(arguments, 4));
        Assert.All(rig.ReadImage<uint>(target, 8, 8), pixel => Assert.Equal(0xFF0000FFu, pixel));
    }

    /// <summary>
    /// Draws whose programs store nothing cannot write over their own record: once the programs are known (the first submission
    /// teaches them), a later packet over the same record is not held until they are recorded. The write of a dispatch in
    /// between is still found: the draws behind it take the record as it is when they execute.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DrawsThatStoreNothingShareARecordWithoutWaitingForEachOther(bool written)
    {
        const int draws = 24;
        using var rig = CreateRig();
        if (rig is null) return;
        var arguments = rig.Memory.Upload<uint>([6u, 1u, 0u, 0u], 256);
        var target = rig.ColorTarget(8, 8);
        ScenePm4 Draw(ScenePm4 pm4, float red) => rig.DrawMeshIndirect(pm4, new SceneState(8, 8).ColorTarget(0, target, 8, 8),
            SceneDraws.Quad(0.5f, red, 0, 0), arguments);
        rig.Submit(Draw(new ScenePm4(), 0.25f));

        var pm4 = new ScenePm4();
        for (var index = 0; index < draws; index++) Draw(pm4, index == draws - 1 ? 1f : 0.5f);
        if (written)
        {
            // No vertices from here on.
            Producer(rig, pm4, arguments, 0, 1, 0).DispatchDirect(1, 1, 1);
            for (var index = 0; index < draws; index++) Draw(pm4, 0.5f);
        }

        _ = rig.Host.TakeIndirectSettleWaits();
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.All(rig.ReadImage<uint>(target, 8, 8), pixel => Assert.Equal(0xFF0000FFu, pixel));
        Assert.Equal(0, rig.Host.TakeIndirectSettleWaits());
    }

    /// <summary>The same two dispatches with a synchronisation between them: the second reads the new record, in both.</summary>
    [Fact]
    public void AnIndirectDispatchAfterASynchronisationReadsTheRecordTheFirstOverwroteItselfWith()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = Build(rig, [1u, 1u, 1u]);
        var pm4 = new ScenePm4();
        Producer(rig, pm4, scene.Arguments, 3, 1, 1).DispatchIndirect(scene.Arguments);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        Consumer(rig, pm4, scene).DispatchIndirect(scene.Arguments);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(3u, GroupsRun(rig, scene));
    }
}
