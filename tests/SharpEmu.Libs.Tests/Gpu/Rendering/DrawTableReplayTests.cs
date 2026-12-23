// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// Draw replay of programs that read a flattened resource table (RenderRecorder.IsDrawReplayable, a host that answers
// IRenderHost.ReplaysTableDraws): a draw that repeats the sealed one, table words included, replays it; anything else
// takes the full path, as before.
[Collection(SchedulingStateCollection.Name)]
public sealed class DrawTableReplayTests : IDisposable
{
    // An open rendering scope keeps the targets in place from one draw to the next (RenderRecorder.KeepTargets).
    private readonly RecordingRenderHost _host = new() { AcceptDrawReplay = true, ReplaysTableDraws = true, Scope = new DrawScopeToken(1, 0, 0) };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly RegisterBanks _banks = Banks();
    private long _sequence;

    public DrawTableReplayTests() => _executor = new RenderExecutor(_host, _pipelines);

    public void Dispose() => _fatal.Dispose();

    // A program whose bindings are its flattened table and nothing else (or a written buffer, or nothing at all).
    private static ShaderProgramInfo TableProgram(ShaderStageKind stage, ulong hash, bool table = true, bool writes = false, bool reads = false)
    {
        var info = new ShaderResourceInfo();
        return new ShaderProgramInfo
        {
            Stage = stage,
            Hash = hash,
            ParameterExportMask = 1,
            Buffers = writes || reads ? [new BufferResourceInfo(false, writes, false, false, false, 16, 0)] : [],
            Resources = new SpecializedResourceInfo { Info = info },
            Bindings = BindingLayout.Allocate(info, [], usesGlobalDataShare: false, usesFlattenedTable: table, usesShaderBase: false),
        };
    }

    private static readonly ShaderProgramInfo Vertex = TableProgram(ShaderStageKind.Vertex, 0x7AB1_E001);
    private static readonly ShaderProgramInfo Pixel = TableProgram(ShaderStageKind.Pixel, 0x7AB1_E002, table: false);

    // Each draw gets programs resolved anew (the shader-program stamp moves) with a table array of its own.
    private void Draw(uint[] table, ShaderProgramInfo? vertex = null, long step = 1, uint[][]? writtenBuffers = null,
        uint[][]? images = null, ShaderProgram? vertexHandle = null)
    {
        var programs = Programs(
            vertexStage: new ShaderStageResources(vertex ?? Vertex,
                new ResourceSnapshot { FlattenedResourceTable = [.. table], Buffers = writtenBuffers ?? [], Images = images ?? [] }),
            pixelStage: new ShaderStageResources(Pixel, new ResourceSnapshot()));
        _pipelines.Graphics = vertexHandle is { } handle
            ? new GraphicsPrograms(programs.VertexInput, programs.PixelInput) { Vertex = handle, Pixel = programs.Pixel }
            : programs;
        _banks.MarkWritten(1u << (int)RegisterStamp.ShaderPrograms);
        _sequence += step;
        _host.ItemSequence = _sequence;
        _executor.DrawAuto(1, _banks, Auto(3));
    }

    private int Count(string prefix) => _host.Calls.Count(call => call.StartsWith(prefix, StringComparison.Ordinal));

    private void AssertBothDrawn() => Assert.Equal(2, Count("draw 3 1 0 0"));

    private int LastIndexOf(string call) => _host.Calls.FindLastIndex(entry => entry.StartsWith(call, StringComparison.Ordinal));

    [Fact]
    public void ADrawRepeatedWithTheSameTableWordsReplays()
    {
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(1, Count("commit Graphics"));
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(2, Count("seal_draw"));
    }

    // The snapshot words are compared: a table word that changed (guest or GPU wrote the table) is a vertex_table miss
    // before the host is asked.
    [Fact]
    public void ATableWordThatChangedTakesTheFullPath()
    {
        Draw([1, 2, 3]);
        Draw([1, 2, 4]);

        AssertBothDrawn();
        Assert.Equal(2, Count("commit Graphics"));
        Assert.Equal(0, Count("replay_draw"));
    }

    // The host refuses (a new submission: the sealed draw's table upload no longer stands): the draw takes the full path
    // and seals its own basis.
    [Fact]
    public void AReplayTheHostRefusesTakesTheFullPath()
    {
        _host.AcceptDrawReplay = false;
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(2, Count("commit Graphics"));
        Assert.Equal(2, Count("seal_draw"));
    }

    [Fact]
    public void AnItemBetweenTheDrawsTakesTheFullPath()
    {
        Draw([1, 2, 3]);
        Draw([1, 2, 3], step: 2);

        AssertBothDrawn();
        Assert.Equal(2, Count("commit Graphics"));
        Assert.Equal(0, Count("replay_draw"));
    }

    [Fact]
    public void ADrawThatWritesMemoryStillSealsNothing()
    {
        var writing = TableProgram(ShaderStageKind.Vertex, 0x7AB1_E003, writes: true);
        uint[][] buffers = [BufferDescriptor(VertexBase, 16, 1)];
        Draw([1, 2, 3], writing, writtenBuffers: buffers);
        Draw([1, 2, 3], writing, writtenBuffers: buffers);

        AssertBothDrawn();
        Assert.Equal(0, Count("seal_draw"));
        Assert.Equal(0, Count("replay_draw"));
    }

    // A host that does not keep the table rule (the Vulkan host, or SHARPEMU_DRAW_TABLE_REPLAY=0 on Metal): such draws
    // are refused at seal, as before the widening.
    [Fact]
    public void AHostWithoutTableDrawReplaySealsNothing()
    {
        _host.ReplaysTableDraws = false;
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(2, Count("commit Graphics"));
        Assert.Equal(0, Count("seal_draw"));
    }

    // A program without a table seals as it always did, whatever the host answers.
    [Fact]
    public void AProgramWithoutATableIsUnchangedByTheSwitch()
    {
        _host.ReplaysTableDraws = false;
        var plain = TableProgram(ShaderStageKind.Vertex, 0x7AB1_E004, table: false);
        Draw([], plain);
        Draw([], plain);

        AssertBothDrawn();
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(1, Count("commit Graphics"));
    }

    // Slice 1b: the replay's comparisons run before the preparation (RenderRecorder.IsReplayCandidate). A replayed draw
    // skips the leave-out decision and the early program wait (its programs are the sealed draw's, whose compiles are
    // done), and still opens the preparation the host replays into, asked only once it is open.
    [Fact]
    public void AReplayedDrawSkipsTheProgramWaitButOpensThePreparation()
    {
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(1, Count("await_programs"));
        Assert.Equal(2, Count("preparation_begin"));
        Assert.True(LastIndexOf("replay_draw") > LastIndexOf("preparation_begin"), "the host was asked before the preparation opened");
    }

    // A candidate the host refuses takes the full path without the wait it skipped: nothing of its programs compiles
    // (the sealed draw resolved a pipeline from the same handles), and its pipeline is resolved there as before.
    [Fact]
    public void ACandidateTheHostRefusesDrawsInFullWithoutTheWait()
    {
        _host.AcceptDrawReplay = false;
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(1, Count("await_programs"));
        Assert.Equal(2, Count("commit Graphics"));
    }

    // Owed stores land before every preparation, a replayed draw's too: the replay reads what they write.
    [Fact]
    public void OwedStoresLandBeforeAReplayedDraw()
    {
        _host.OwesStores = true;
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(2, Count("land_owed_stores"));
        Assert.True(LastIndexOf("land_owed_stores") < LastIndexOf("preparation_begin"));
        Assert.True(LastIndexOf("preparation_begin") < LastIndexOf("replay_draw"));
    }

    // Landing the stores runs work between the comparisons and the preparation (the item sequence moves): the sequence
    // is asked again inside the preparation, and the draw takes the full path.
    [Fact]
    public void WorkRunWhileStoresLandRefusesTheReplay()
    {
        _host.OwesStores = true;
        Draw([1, 2, 3]);
        _host.OnLandOwedStores = () => _host.ItemSequence++;
        Draw([1, 2, 3]);

        AssertBothDrawn();
        Assert.Equal(0, Count("replay_draw"));
        Assert.Equal(2, Count("commit Graphics"));
    }

    // The same program descriptions under other handles (a module built again, another permutation): no candidate, so
    // the draw waits for its programs before the preparation and takes the full path.
    [Fact]
    public void AProgramHandleThatChangedWaitsForItsProgramsAndDrawsInFull()
    {
        Draw([1, 2, 3]);
        Draw([1, 2, 3], vertexHandle: new ShaderProgram(0x11, 2));

        AssertBothDrawn();
        Assert.Equal(0, Count("replay_draw"));
        Assert.Equal(2, Count("await_programs"));
        Assert.Equal(2, Count("commit Graphics"));
    }

    // A texture bound in place of another between two otherwise equal draws: an image word differs, a miss before the
    // preparation, and the draw binds in full.
    [Fact]
    public void AnImageReboundBetweenTheDrawsDrawsInFull()
    {
        Draw([1, 2, 3], images: [[0x1000, 0, 0, 0, 0, 0, 0, 0]]);
        Draw([1, 2, 3], images: [[0x2000, 0, 0, 0, 0, 0, 0, 0]]);

        AssertBothDrawn();
        Assert.Equal(0, Count("replay_draw"));
        Assert.Equal(2, Count("await_programs"));
        Assert.Equal(2, Count("commit Graphics"));
    }

    // A draw left out while its pipeline compiles seals nothing, so the next equal draw is no candidate and draws in full
    // once the pipeline is built; only the draw after that replays.
    [Fact]
    public void ADrawLeftOutWhileCompilingIsNeverABasis()
    {
        _host.LeavesOutDrawsWhileCompiling = true;
        _pipelines.PendingGraphicsCompiles = 1;
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        Assert.Equal(2, Count("draw 3 1 0 0"));
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(2, _pipelines.Calls.Count(call => call == "try_create_graphics_pipeline"));
        Assert.Equal(2, Count("seal_draw"));
    }

    // A host that binds a stage's buffers and table again (IRenderHost.RebindsReplayedStages) is offered a draw that
    // differs in those alone. The draw after it is compared with the one the host keeps (KeepsReboundDraw): the third draw
    // here repeats the first, and only a host that still holds the first may take it as a repeat.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawWithATableOfItsOwnReplaysOnAHostThatRebindsIt(bool keepsRebound)
    {
        _host.RebindsReplayedStages = true;
        _host.KeepsReboundDraw = keepsRebound;
        Draw([1, 2, 3]);
        Draw([1, 2, 4]);
        Draw([1, 2, 3]);
        Draw([1, 2, 3]);

        Assert.Equal(4, Count("draw 3 1 0 0"));
        Assert.Equal(1, Count("commit Graphics"));
        Assert.Equal(keepsRebound ? 2 : 1, Count("replay_rebound vertex=True pixel=False"));
        Assert.Equal(keepsRebound ? 1 : 2, Count("replay_draw"));
    }

    [Fact]
    public void ADrawWithBuffersOfItsOwnReplaysOnAHostThatRebindsThem()
    {
        var reading = TableProgram(ShaderStageKind.Vertex, 0x7AB1_E005, reads: true);
        _host.RebindsReplayedStages = true;
        Draw([1, 2, 3], reading, writtenBuffers: [BufferDescriptor(VertexBase, 16, 1)]);
        Draw([1, 2, 5], reading, writtenBuffers: [BufferDescriptor(VertexBase + 0x100, 16, 1)]);

        AssertBothDrawn();
        Assert.Equal(1, Count("commit Graphics"));
        Assert.Equal(1, Count("replay_rebound vertex=True pixel=False"));
        Assert.Equal(0, Count("replay_draw"));
    }

    // An image word that differs beside the table is not the host's to bind again.
    [Fact]
    public void AnImageOfItsOwnBesideTheTableDrawsInFull()
    {
        _host.RebindsReplayedStages = true;
        Draw([1, 2, 3], images: [[0x1000, 0, 0, 0, 0, 0, 0, 0]]);
        Draw([1, 2, 4], images: [[0x2000, 0, 0, 0, 0, 0, 0, 0]]);

        AssertBothDrawn();
        Assert.Equal(0, Count("replay_"));
        Assert.Equal(2, Count("commit Graphics"));
    }
}
