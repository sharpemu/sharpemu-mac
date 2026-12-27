// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// An indirect draw whose counts the host reads on the CPU (here a program the host runs as a mesh pipeline) is recorded
// skipped once its targets resolve, then recorded again as the draw itself (RenderRecorder.SkippedDrawRepeatsTargets).
// Under one draw scope, with the targets the previous draw acquired, neither record acquires them again.
[Collection(SchedulingStateCollection.Name)]
public sealed class SkippedDrawTargetsTests : IDisposable
{
    // Hands each record to a real recorder, after an optional change to the skipped record that resolved its targets.
    private sealed class ForwardingSink(RenderRecorder recorder) : IResolvedCommandSink
    {
        public Action<ResolvedDraw>? OnSkippedWithTargets;

        public long NextSequence() => recorder.NextSequence();

        public void Record(ResolvedDraw record)
        {
            if (record.Kind == ResolvedDrawKind.Skipped && record.TargetsResolved)
            {
                OnSkippedWithTargets?.Invoke(record);
            }

            recorder.Record(record);
        }

        public void Record(ResolvedDispatch record) => recorder.Record(record);
    }

    private const ulong IndirectArguments = RecordingRenderHost.MemoryBase + 0x60_0000;

    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly ForwardingSink _sink;
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly bool _savedSwitch = RenderRecorder.SkippedDrawKeepsTargets;

    public SkippedDrawTargetsTests()
    {
        var pending = new PendingGpuWrites();
        var pool = new RecordPool();
        _sink = new ForwardingSink(new RenderRecorder(_host, _pipelines, strictDrawResources: false, pending, pool));
        _executor = new RenderExecutor(_host, _pipelines, _sink, pending, pool);
        _host.Scope = new DrawScopeToken(1, 1, 1);
        _host.WideTargetReuse = true;
        _host.IndirectDrawArgumentsTaken = false;
        _pipelines.Graphics = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]);
        var bytes = new byte[5 * sizeof(uint)];
        uint[] words = [6, 2, 4, 3, 1];
        for (var index = 0; index < words.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * sizeof(uint)), words[index]);
        }

        _host.WriteGuest(IndirectArguments, bytes);
    }

    public void Dispose()
    {
        RenderRecorder.SkippedDrawKeepsTargets = _savedSwitch;
        _fatal.Dispose();
    }

    private static DrawIndexedArguments MeshIndirect() =>
        Indexed(40, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = IndirectArguments };

    private int TargetLookups() => _host.Calls.Count(call => call.StartsWith("find_image", StringComparison.Ordinal));

    // A plain draw acquires the targets; the mesh draw after it, both its records, and the draw after that keep them.
    private (int MeshLookups, int NextLookups) DrawPlainMeshPlain(RegisterBanks banks)
    {
        _executor.DrawIndexed(7, banks, Indexed(6));
        Assert.Equal(1, TargetLookups());
        _host.Calls.Clear();
        _executor.DrawIndexed(8, banks, MeshIndirect());
        Assert.Contains(_host.Calls, call => call.StartsWith("draw_indexed 6 2 ", StringComparison.Ordinal));
        var mesh = TargetLookups();
        _host.Calls.Clear();
        _executor.DrawIndexed(9, banks, Indexed(6));
        return (mesh, TargetLookups());
    }

    [Fact]
    public void AMeshDrawRepeatingThePreviousTargetsAcquiresNothingAndKeepsThemForTheNextDraw()
    {
        var (mesh, next) = DrawPlainMeshPlain(Banks());

        Assert.Equal(0, mesh);
        Assert.Equal(0, next);
    }

    // SHARPEMU_SKIPPED_DRAW_KEEPS_TARGETS=0: the skipped record and the draw each acquire the targets, as before.
    [Fact]
    public void WithTheSwitchOffBothRecordsAcquireTheTargets()
    {
        RenderRecorder.SkippedDrawKeepsTargets = false;
        var (mesh, next) = DrawPlainMeshPlain(Banks());

        Assert.Equal(2, mesh);
        Assert.Equal(0, next);
    }

    // A skipped record whose targets did not resolve acquires nothing: the targets the draw before it kept stand.
    [Fact]
    public void ASkippedRecordWithUnresolvedTargetsLeavesTheKeptTargets()
    {
        _sink.OnSkippedWithTargets = record => record.TargetsResolved = false;
        var (mesh, next) = DrawPlainMeshPlain(Banks());

        Assert.Equal(0, mesh);
        Assert.Equal(0, next);
    }

    // An indirect draw that turns out empty: its record, then a skipped one that resets the bindings and has no targets.
    private void DrawEmptyMesh(ulong submit, RegisterBanks banks)
    {
        _host.WriteGuest(IndirectArguments, new byte[5 * sizeof(uint)]);
        _executor.DrawIndexed(submit, banks, MeshIndirect());
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw_indexed", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(true, 0, 0)]
    [InlineData(false, 3, 1)]
    public void ARunOfEmptyDrawsLeavesTheTargetsToTheDrawBehindIt(bool keeps, int emptyLookups, int nextLookups)
    {
        RenderRecorder.SkippedDrawKeepsTargets = keeps;
        var banks = Banks();
        _executor.DrawIndexed(7, banks, Indexed(6));
        _host.Calls.Clear();
        for (var draw = 0ul; draw < 3; draw++)
        {
            DrawEmptyMesh(8 + draw, banks);
        }

        Assert.Equal(emptyLookups, TargetLookups());
        _host.Calls.Clear();
        _executor.DrawIndexed(20, banks, Indexed(6));

        Assert.Equal(nextLookups, TargetLookups());
        Assert.Contains(_host.Calls, call => call.StartsWith("draw_indexed 6 1 ", StringComparison.Ordinal));
    }

    // What the empty draws leave is checked by the next draw as ever: other registers and a moved scope acquire.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawBehindEmptyDrawsWithOtherTargetsOrInAnotherScopeAcquires(bool otherTargets)
    {
        var banks = Banks();
        _executor.DrawIndexed(7, banks, Indexed(6));
        _host.Calls.Clear();
        DrawEmptyMesh(8, banks);
        Assert.Equal(0, TargetLookups());
        if (otherTargets)
        {
            banks.Context.ColorTargets[0] = RegisterWords.Color(SecondColorBase, 64, 64);
            banks.MarkWritten(1u << (int)RegisterStamp.ColorTargets);
        }
        else
        {
            _host.Scope = new DrawScopeToken(1, 2, 1);
        }

        _host.Calls.Clear();
        _executor.DrawIndexed(9, banks, Indexed(6));

        Assert.Equal(1, TargetLookups());
    }

    // A host that reuses targets only for the same programs (no wide reuse) decides the repeat by the resolved targets
    // and the programs: the same rule holds, neither record of the mesh draw acquires and the next draw keeps them.
    [Fact]
    public void WithoutWideReuseAMeshDrawOnTheSameProgramsStillKeepsTheTargets()
    {
        _host.WideTargetReuse = false;
        var (mesh, next) = DrawPlainMeshPlain(Banks());

        Assert.Equal(0, mesh);
        Assert.Equal(0, next);
    }

    // A skipped record that resets the bindings makes the host forget its attachments: it acquires its targets and drops the kept ones,
    // so the draw itself acquires them again.
    [Fact]
    public void ASkippedRecordThatResetsTheBindingsDropsTheKeptTargets()
    {
        _sink.OnSkippedWithTargets = record => record.ResetBindings = true;
        var (mesh, _) = DrawPlainMeshPlain(Banks());

        Assert.Equal(2, mesh);
    }

    // Only a skipped record keeps them: any other kind (here a fast-clear elimination, which acquires its targets
    // itself) drops them, and the draw after it acquires again.
    [Fact]
    public void ARecordOfAnotherKindDropsTheKeptTargets()
    {
        _sink.OnSkippedWithTargets = record => record.Kind = ResolvedDrawKind.ColorFastClearElimination;
        var (mesh, _) = DrawPlainMeshPlain(Banks());

        Assert.Equal(2, mesh);
    }

    // Other targets than the previous draw's: the skipped record acquires its own, and the draw after it keeps nothing
    // the skipped record found (a skipped record keeps only what a recorded draw acquired).
    [Fact]
    public void ASkippedRecordWithOtherTargetsAcquiresThem()
    {
        var banks = Banks();
        _executor.DrawIndexed(7, banks, Indexed(6));
        _host.Calls.Clear();
        banks.Context.ColorTargets[0] = RegisterWords.Color(SecondColorBase, 64, 64);
        banks.MarkWritten(1u << (int)RegisterStamp.ColorTargets);
        _executor.DrawIndexed(8, banks, MeshIndirect());

        Assert.Equal(2, TargetLookups());
        Assert.Contains(_host.Calls, call => call.StartsWith($"find_image {SecondColorBase:X}", StringComparison.Ordinal));
    }

    // The draw scope moves between the skipped record and the draw (a pass ended, an image replaced while the counts
    // were read): the draw acquires its targets again.
    [Fact]
    public void AScopeThatMovesBeforeTheDrawItselfMakesItAcquireAgain()
    {
        var banks = Banks();
        _executor.DrawIndexed(7, banks, Indexed(6));
        _host.Calls.Clear();
        _host.BeforeGuestRead = address =>
        {
            if (address == IndirectArguments)
            {
                _host.BeforeGuestRead = null;
                _host.Scope = new DrawScopeToken(1, 2, 1);
            }
        };
        _executor.DrawIndexed(8, banks, MeshIndirect());

        Assert.Equal(1, TargetLookups());
    }

    // A scope already moved before the mesh draw: the skipped record acquires (and drops what was kept), and so does the
    // draw, since a skipped record keeps only what a recorded draw acquired.
    [Fact]
    public void AScopeThatMovedBeforeTheSkippedRecordMakesBothAcquire()
    {
        var banks = Banks();
        _executor.DrawIndexed(7, banks, Indexed(6));
        _host.Calls.Clear();
        _host.Scope = new DrawScopeToken(1, 1, 2);
        _executor.DrawIndexed(8, banks, MeshIndirect());

        Assert.Equal(2, TargetLookups());
    }
}
