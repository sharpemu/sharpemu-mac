// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// Draw delta (SHARPEMU_DRAW_DELTA, DrawDelta): which draws may be one, what refuses their programs, and that their resolver
// job is taken once. The draws themselves are in DrawRepeatSceneTests.Delta.cs (Metal device tests).
[Collection(SchedulingStateCollection.Name)]
public sealed class DrawDeltaTests : IDisposable
{
    private readonly RecordingRenderHost _host = new() { AcceptDrawReplay = true, AcceptDrawRepeat = true, ReplaysTableDraws = true, Scope = new DrawScopeToken(1, 0, 0) };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public DrawDeltaTests() => _executor = new RenderExecutor(_host, _pipelines);

    public void Dispose() => _fatal.Dispose();

    [Theory]
    [InlineData("0", (int)DrawDelta.DeltaMode.Off)]
    [InlineData("1", (int)DrawDelta.DeltaMode.On)]
    [InlineData("verify", (int)DrawDelta.DeltaMode.Verify)]
    public void ParsesTheSwitch(string text, int expected) => Assert.Equal(expected, LiveSwitches.DrawDelta.Parse(text));

    [Fact]
    public void RefusesAnUnknownValue() => Assert.Null(LiveSwitches.DrawDelta.Parse("census"));

    [Fact]
    public void IsActiveOnlyWithARepeatItCanBeEncodedFrom()
    {
        var (delta, repeat) = (DrawDelta.Mode, DrawRepeat.Mode);
        try
        {
            foreach (var mode in Enum.GetValues<DrawDelta.DeltaMode>())
            {
                foreach (var under in Enum.GetValues<DrawRepeat.RepeatMode>())
                {
                    DrawDelta.Mode = mode;
                    DrawRepeat.Mode = under;
                    Assert.Equal(mode != DrawDelta.DeltaMode.Off && (under is DrawRepeat.RepeatMode.On or DrawRepeat.RepeatMode.Verify),
                        DrawDelta.Active);
                }
            }
        }
        finally
        {
            DrawDelta.Mode = delta;
            DrawRepeat.Mode = repeat;
        }
    }

    public static TheoryData<RegisterStamp> Stamps => [.. Enum.GetValues<RegisterStamp>()];

    // Every stamp but the user data's is one the executor derives state from.
    [Theory]
    [MemberData(nameof(Stamps))]
    public void OnlyTheUserDataMayMove(RegisterStamp stamp)
    {
        var banks = Banks();
        var copy = new DrawDelta.SnapshotCopy(banks.Snapshot(null));
        Assert.Equal(0u, copy.MovedIn(banks.Snapshot(null)));

        banks.MarkWritten(1u << (int)stamp);
        var moved = copy.MovedIn(banks.Snapshot(null));

        Assert.Equal(1u << (int)stamp, moved);
        Assert.Equal(stamp is RegisterStamp.VertexUserData or RegisterStamp.PixelUserData or RegisterStamp.ComputeUserData,
            DrawDelta.OnlyUserDataMoved(moved));
    }

    [Theory]
    [InlineData("index_type", 0)]
    [InlineData("composite_depth", 1)]
    [InlineData("user_data_marker", 2)]
    public void AFieldNoStampCoversMayNotMove(string field, int bit)
    {
        var banks = Banks();
        var copy = new DrawDelta.SnapshotCopy(banks.Snapshot(null));
        switch (field)
        {
            case "index_type":
                banks.IndexTypeAndSize ^= 1;
                break;
            case "composite_depth":
                banks.CompositeDepthSizeXy = 0x003F003F;
                break;
            default:
                banks.UserDataMarker = UserScalarKind.Region;
                break;
        }

        banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
        var moved = copy.MovedIn(banks.Snapshot(null));
        Assert.Equal((1u << (RegisterStamps.Count + bit)) | (1u << (int)RegisterStamp.PixelUserData), moved);
        Assert.False(DrawDelta.OnlyUserDataMoved(moved));
    }

    // Snapshots are pooled: the copy still says what the object held once it holds another one.
    [Fact]
    public void TheCopyOutlivesTheSnapshotItWasMadeFrom()
    {
        var banks = Banks();
        var copy = new DrawDelta.SnapshotCopy(banks);
        banks.MarkWritten(1u << (int)RegisterStamp.ContextDynamic);
        Assert.Equal(1u << (int)RegisterStamp.ContextDynamic, copy.MovedIn(banks));
    }

    // One name per counter of the whole report, or a parser of it would add two up.
    [Fact]
    public void TheReportNamesEveryReasonOnce()
    {
        _ = DrawRepeat.TakeReport();
        for (var refusal = (DrawDelta.Refusal)0; refusal < DrawDelta.Refusal.Count; refusal++) DrawDelta.Refuse(refusal);
        for (var refusal = (DrawRepeat.Refusal)0; refusal < DrawRepeat.Refusal.Count; refusal++) DrawRepeat.Refuse(refusal);
        DrawDelta.NoteMoved((1u << (RegisterStamps.Count + 3)) - 1);
        DrawDelta.NoteCandidate();
        DrawDelta.NoteDrawn(rebound: true);
        DrawDelta.NoteDrawn(rebound: false, indexed: false, gpuCounts: true);
        DrawDelta.NoteEmpty();

        var report = DrawRepeat.TakeReport();

        var names = System.Text.RegularExpressions.Regex.Matches(report, @"([a-z_]+)=\d").Select(match => match.Groups[1].Value).ToArray();
        Assert.Equal(names.Length, names.Distinct().Count());
        Assert.Equal((int)DrawDelta.Refusal.Count, names.Count(name => name.StartsWith("delta_", StringComparison.Ordinal)) - 3);
        Assert.Equal(RegisterStamps.Count + 3, names.Count(name => name.StartsWith("moved_", StringComparison.Ordinal)));
        Assert.Contains(" delta_candidates=1 deltas=2 deltas_rebound=1 deltas_non_indexed=1 deltas_gpu_counts=1 deltas_empty=1 ", report, StringComparison.Ordinal);
        Assert.DoesNotContain("moved_", DrawRepeat.TakeReport(), StringComparison.Ordinal);
    }

    // The nine kinds StageInputMismatch names, in its order.
    [Fact]
    public void AStageMismatchKeepsItsNameAsARefusal()
    {
        Assert.Equal(DrawDelta.Refusal.VertexProgram, DrawDelta.StageRefusal(0, pixel: false));
        Assert.Equal(DrawDelta.Refusal.VertexMips, DrawDelta.StageRefusal(8, pixel: false));
        Assert.Equal(DrawDelta.Refusal.PixelProgram, DrawDelta.StageRefusal(0, pixel: true));
        Assert.Equal(DrawDelta.Refusal.PixelMips, DrawDelta.StageRefusal(8, pixel: true));
    }

    [Fact]
    public void AnEntryBoundAgainIsNotCompared()
    {
        Assert.Empty(DrawRepeat.StateDifferences([("buffers", DrawRepeat.Rebound), ("table", "a")], [("buffers", "1000"), ("table", "a")], out _));
        Assert.Single(DrawRepeat.StateDifferences([("buffers", DrawRepeat.Rebound), ("table", "a")], [("buffers", "1000"), ("table", "b")], out _));
        // Only what the delta would bind may be left open.
        Assert.Single(DrawRepeat.StateDifferences([("buffers", "1000")], [("buffers", DrawRepeat.Rebound)], out _));
        // A foreseen value counts while what it was read from stands.
        Assert.Empty(DrawRepeat.StateDifferences([("buffers", new DrawRepeat.Foreseen("1000", () => true))], [("buffers", "1000")], out _));
        Assert.Equal("buffers: 2000 != 1000", Assert.Single(DrawRepeat.StateDifferences(
            [("buffers", new DrawRepeat.Foreseen("1000", () => true))], [("buffers", "2000")], out _)));
        Assert.Empty(DrawRepeat.StateDifferences([("buffers", new DrawRepeat.Foreseen("1000", () => false))], [("buffers", "2000")], out _));
    }

    // A vertex program whose fetch adds s20 to its vertex index and s21 to its instance index.
    private static VertexInputInfo OffsetInput(uint vertexOffset, uint instanceOffset) => new()
    {
        FetchEmbedded = true,
        Stage = new ShaderStageResources(Program(ShaderStageKind.Vertex, userDataBase: 20, vertexOffsetScalar: 20, instanceOffsetScalar: 21),
            new ResourceSnapshot { UserData = [vertexOffset, instanceOffset] }, VertexShader),
    };

    // The offsets come from the draw's own user data, never from the draw before it.
    [Fact]
    public void ADirectDrawTakesTheOffsetsOfItsOwnUserData()
    {
        var arguments = Indexed(6, baseVertex: 2);
        var before = new RenderRecorder.RepeatedDraw(default, new DrawEmission { FirstIndex = 3, VertexOffset = 99, FirstInstance = 98 }, default);

        var described = RenderRecorder.DescribeDelta(in before, 0, in arguments, OffsetInput(7, 5));

        Assert.Equal(9, described.Emission.VertexOffset);
        Assert.Equal(5u, described.Emission.FirstInstance);
        Assert.Equal(3u, described.Emission.FirstIndex);
        // An offset register of the draw state wins over the shader's own.
        Assert.Equal(13, RenderRecorder.DescribeDelta(in before, 11, in arguments, OffsetInput(7, 5)).Emission.VertexOffset);
    }

    // Without an index buffer the counts are the draw's own too, a record's as the full path takes them, and an offset in a named
    // register is added to the record's.
    [Theory]
    [InlineData(false, false, 40u, 3u)]
    [InlineData(true, false, 47u, 3u)]
    [InlineData(true, true, 47u, 8u)]
    public void ADrawWithoutAnIndexBufferTakesTheCountsOfItsOwnRecord(bool vertexInRegister, bool instanceInRegister, uint firstVertex, uint firstInstance)
    {
        var arguments = new DrawAutoArguments(0, 0, 1, 0, 0, 0, DrawOffsetSource.IndirectArguments, IndirectArgumentsAddress: 0x1000,
            FirstVertexInRegister: vertexInRegister, FirstInstanceInRegister: instanceInRegister);
        var before = new RenderRecorder.RepeatedDraw(new DrawCall("DrawAuto", RecordedOperation.DrawIndexAuto, 99, 98, 97),
            new DrawEmission(false, 0, 96, 95), default);

        var resolved = RenderExecutor.WithRecord(in arguments, [12, 2, 40, 3]);
        var described = RenderRecorder.DescribeDelta(in before, 11, in resolved, OffsetInput(7, 5));

        Assert.Equal(new DrawCall("DrawAuto", RecordedOperation.DrawIndexAuto, 12, 2, 3), described.Draw);
        Assert.Equal(new DrawEmission(false, 0, firstVertex, firstInstance), described.Emission);
        Assert.False(described.DrawsNothing);
        resolved = RenderExecutor.WithRecord(in arguments, [12, 0, 40, 3]);
        Assert.True(RenderRecorder.DescribeDelta(in before, 11, in resolved, OffsetInput(7, 5)).DrawsNothing);
        // Left to the GPU, the record is named and what it says is not known here.
        described = RenderRecorder.DescribeDelta(in before, 11, in arguments, OffsetInput(7, 5));
        Assert.Equal(0x1000ul, described.Emission.IndirectArgumentsAddress);
        Assert.False(described.DrawsNothing);
    }

    // A direct one takes its packet's count and the offsets of its registers.
    [Fact]
    public void ADirectDrawWithoutAnIndexBufferTakesTheOffsetsOfItsOwnUserData()
    {
        var arguments = new DrawAutoArguments(0, 0, 6, 1, 0, 0, DrawOffsetSource.Packet);
        var before = new RenderRecorder.RepeatedDraw(default, new DrawEmission(false, 0, 96, 95), default);
        Assert.Equal(new DrawEmission(false, 0, 7, 5), RenderRecorder.DescribeDelta(in before, 0, in arguments, OffsetInput(7, 5)).Emission);
        Assert.Equal(11u, RenderRecorder.DescribeDelta(in before, 11, in arguments, OffsetInput(7, 5)).Emission.FirstVertex);
        Assert.Equal(6u, RenderRecorder.DescribeDelta(in before, 0, in arguments, OffsetInput(7, 5)).Draw.Count);
    }

    // The offsets a delta derives are those its full path draws with.
    [Theory]
    [InlineData(0u, 7u, 0)]
    [InlineData(11u, 7u, 4)]
    [InlineData(0u, unchecked((uint)-3), 8)]
    public void TheOffsetsAreTheFullPaths(uint register, uint scalar, int baseVertex)
    {
        var input = OffsetInput(scalar, 0);
        _pipelines.Graphics = With(Programs(), vertexInput: input);
        var banks = Banks();
        banks.UserConfig.IndexOffset = register;
        var arguments = Indexed(3, baseVertex: baseVertex);

        _executor.DrawIndexed(1, banks, arguments);

        var (vertexOffset, firstInstance) = RenderExecutor.ResolveIndexedOffsets(register, in arguments, input);
        Assert.Contains($"draw_indexed 3 1 0 {vertexOffset} {firstInstance}", _host.Calls);
    }

    private static GraphicsPrograms With(GraphicsPrograms programs, VertexInputInfo? vertexInput = null, PixelInputInfo? pixelInput = null, ShaderProgram? vertex = null,
        bool disableBlending = false, SolidColorClear? solidClear = null) =>
        new(vertexInput ?? programs.VertexInput, pixelInput ?? programs.PixelInput)
        {
            Vertex = vertex ?? programs.Vertex, Pixel = programs.Pixel, DisableBlending = disableBlending, SolidClear = solidClear,
        };

    [Fact]
    public void ProgramsOfAKindTheReplayNeverSealsAreRefused()
    {
        var previous = Programs();
        Assert.Equal(DrawDelta.Refusal.Count, RenderRecorder.RefusePrograms(Programs(), previous));
        Assert.Equal(DrawDelta.Refusal.Programs, RenderRecorder.RefusePrograms(With(previous, disableBlending: true), previous));
        Assert.Equal(DrawDelta.Refusal.Programs, RenderRecorder.RefusePrograms(With(previous, solidClear: default(SolidColorClear)), previous));
        Assert.Equal(DrawDelta.Refusal.Programs, RenderRecorder.RefusePrograms(new GraphicsPrograms { Available = false }, previous));
    }

    private static ShaderProgramInfo Replayable(ShaderStageKind stage, ulong hash, bool table)
    {
        var info = new ShaderResourceInfo();
        return new ShaderProgramInfo
        {
            Stage = stage,
            Hash = hash,
            ParameterExportMask = 1,
            Resources = new SpecializedResourceInfo { Info = info },
            Bindings = BindingLayout.Allocate(info, [], usesGlobalDataShare: false, usesFlattenedTable: table, usesShaderBase: false),
        };
    }

    private static readonly ShaderProgramInfo Vertex = Replayable(ShaderStageKind.Vertex, 0xDE17_A001, table: true);
    private static readonly ShaderProgramInfo Pixel = Replayable(ShaderStageKind.Pixel, 0xDE17_A002, table: false);

    private static ShaderStageResources VertexStage(uint[] table, uint[][]? images = null) =>
        new(Vertex, new ResourceSnapshot { FlattenedResourceTable = table, Images = images ?? [] });

    private static readonly VertexInputBuffer Stream = new(VertexBase, 16, 64);

    private static VertexInputInfo SealedInput(uint[]? table = null, VertexInputBuffer? stream = null, uint[][]? images = null) => new()
    {
        Buffers = [stream ?? Stream],
        Stage = VertexStage(table ?? [1, 2, 3], images),
    };

    // The recorder of an executor that has drawn and sealed one draw.
    private RenderRecorder SealedRecorder(out GraphicsPrograms programs)
    {
        programs = With(Programs(), SealedInput(), new PixelInputInfo { InputCount = 1, Stage = new ShaderStageResources(Pixel, new ResourceSnapshot()) });
        _pipelines.Graphics = programs;
        _host.ItemSequence = 1;
        _executor.DrawIndexed(1, Banks(), Indexed(3));
        Assert.Contains(_host.Calls, call => call.StartsWith("seal_draw", StringComparison.Ordinal));
        return (RenderRecorder)typeof(RenderExecutor).GetField("_recorder", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(_executor)!;
    }

    private static DrawDelta.Refusal Compare(RenderRecorder recorder, GraphicsPrograms programs, GraphicsPrograms previous, bool pixelActive = true, bool stores = false)
    {
        var taken = new RenderExecutor.DeltaPrograms(programs, previous, pixelActive, stores);
        return recorder.CompareDelta(in taken, out _);
    }

    // The fetched streams, which no replay binds again, and everything else the pipeline or the bindings are made from.
    [Fact]
    public void WhatTheReplayCannotBindIsRefusedByName()
    {
        var recorder = SealedRecorder(out var programs);
        Assert.Equal(DrawDelta.Refusal.Count, Compare(recorder, programs, programs));
        Assert.Equal(DrawDelta.Refusal.Count, Compare(recorder, With(programs, SealedInput()), programs));

        Assert.Equal(DrawDelta.Refusal.VertexInput,
            Compare(recorder, With(programs, SealedInput(stream: new VertexInputBuffer(VertexBase + 0x1000, 16, 64))), programs));
        Assert.Equal(DrawDelta.Refusal.VertexImages, Compare(recorder, With(programs, SealedInput(images: [new uint[8]])), programs));
        Assert.Equal(DrawDelta.Refusal.Handles, Compare(recorder, With(programs, vertex: new ShaderProgram(0x33)), programs));
        Assert.Equal(DrawDelta.Refusal.Stores, Compare(recorder, programs, programs, stores: true));
        Assert.Equal(DrawDelta.Refusal.PixelActive, Compare(recorder, programs, programs, pixelActive: false));
        Assert.Equal(DrawDelta.Refusal.Interpolators,
            Compare(recorder, With(programs, pixelInput: new PixelInputInfo
            {
                InputCount = 1, Stage = programs.PixelInput.Stage, InterpolatorSettings = [0x20],
            }), programs));
    }

    // One job, one resolution: taken for the delta, and carried to the full path when the delta is refused after all.
    [Fact]
    public void ARefusedDeltaHandsItsProgramsToTheFullPath()
    {
        using var prefetch = Prefetch(out var first, out var second);
        var before = new RegisterBanksMark(first);

        Assert.True(_executor.TryTakeDeltaPrograms(second, in before, out var taken, out _));
        Assert.Same(_pipelines.Graphics, taken.Programs);
        Assert.True(taken.PixelActive);
        Assert.Equal(2, Resolutions);
        prefetch.Current = null;
        _executor.CarryTakenPrograms(second);
        _executor.DrawIndexed(1, second, Indexed(3));

        Assert.Equal(2, Resolutions);
        Assert.Equal(2, _host.Calls.Count(call => call.StartsWith("draw_indexed ", StringComparison.Ordinal)));
    }

    // Another draw was resolved last: its program inputs are not the ones to take with, and the job stays the draw's.
    [Fact]
    public void AnotherLastResolutionRefusesAndLeavesTheJob()
    {
        using var prefetch = Prefetch(out _, out var second);
        var other = new RegisterBanksMark(Banks());

        Assert.False(_executor.TryTakeDeltaPrograms(second, in other, out _, out var refusal));

        Assert.Equal(DrawDelta.Refusal.Inputs, refusal);
        _executor.DrawIndexed(1, second, Indexed(3));
        Assert.Equal(2, Resolutions);
    }

    private int Resolutions => _pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal));

    private sealed class ConcurrentHost : IConcurrentResolveHost
    {
        public void BeginConcurrentResolve() { }
        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => true;
    }

    // The first draw drawn in full, the second submitted and next to be taken.
    private ParallelProgramPrefetch Prefetch(out RegisterBanks first, out RegisterBanks second)
    {
        var prefetch = new ParallelProgramPrefetch(_executor, _host, new ConcurrentHost());
        _executor.Prefetch = prefetch;
        var banks = Banks();
        first = banks.Snapshot(null);
        prefetch.Current = prefetch.Submit(first, gate: 0, indexed: true);
        _executor.DrawIndexed(1, first, Indexed(3));
        banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
        second = banks.Snapshot(null);
        prefetch.Current = prefetch.Submit(second, gate: 0, indexed: true);
        prefetch.WaitIdle();
        return prefetch;
    }
}
