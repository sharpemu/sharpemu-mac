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
    private static ShaderProgramInfo TableProgram(ShaderStageKind stage, ulong hash, bool table = true, bool writes = false)
    {
        var info = new ShaderResourceInfo();
        return new ShaderProgramInfo
        {
            Stage = stage,
            Hash = hash,
            ParameterExportMask = 1,
            Buffers = writes ? [new BufferResourceInfo(false, true, false, false, false, 16, 0)] : [],
            Resources = new SpecializedResourceInfo { Info = info },
            Bindings = BindingLayout.Allocate(info, [], usesGlobalDataShare: false, usesFlattenedTable: table, usesShaderBase: false),
        };
    }

    private static readonly ShaderProgramInfo Vertex = TableProgram(ShaderStageKind.Vertex, 0x7AB1_E001);
    private static readonly ShaderProgramInfo Pixel = TableProgram(ShaderStageKind.Pixel, 0x7AB1_E002, table: false);

    // Each draw gets programs resolved anew (the shader-program stamp moves) with a table array of its own.
    private void Draw(uint[] table, ShaderProgramInfo? vertex = null, long step = 1, uint[][]? writtenBuffers = null)
    {
        _pipelines.Graphics = Programs(
            vertexStage: new ShaderStageResources(vertex ?? Vertex,
                new ResourceSnapshot { FlattenedResourceTable = [.. table], Buffers = writtenBuffers ?? [] }),
            pixelStage: new ShaderStageResources(Pixel, new ResourceSnapshot()));
        _banks.MarkWritten(1u << (int)RegisterStamp.ShaderPrograms);
        _sequence += step;
        _host.ItemSequence = _sequence;
        _executor.DrawAuto(1, _banks, Auto(3));
    }

    private int Count(string prefix) => _host.Calls.Count(call => call.StartsWith(prefix, StringComparison.Ordinal));

    private void AssertBothDrawn() => Assert.Equal(2, Count("draw 3 1 0 0"));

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
}
