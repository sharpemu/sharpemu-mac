// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>SHARPEMU_RESOLVE_DELTA: which draw jobs are marked as a delta, and which base a resolver takes for one.</summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class ResolveDeltaJobTests : IDisposable
{
    private const ulong ShardOneShader = 0x0020_0000;

    private sealed class ConcurrentHost : IConcurrentResolveHost
    {
        public bool AllowsCallerResolution => false;
        public void BeginConcurrentResolve() { }
        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => true;
    }

    private readonly FatalScope _fatal = new();
    private readonly ResolveDelta.DeltaMode _mode = ResolveDelta.Mode;
    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RegisterBanks _banks = Banks();
    private readonly object _queue = new();
    private readonly GraphicsPrograms _delta = Programs();
    private ParallelProgramPrefetch _prefetch;

    public ResolveDeltaJobTests()
    {
        ResolveDelta.Mode = ResolveDelta.DeltaMode.On;
        _ = ResolveDelta.TakeReport();
        _prefetch = NewPrefetch();
    }

    public void Dispose()
    {
        _prefetch.Dispose();
        ResolveDelta.Mode = _mode;
        _fatal.Dispose();
    }

    private ParallelProgramPrefetch NewPrefetch() => new(new RenderExecutor(_host, _pipelines), _host, new ConcurrentHost());

    private ParallelProgramPrefetch.Job Draw(object? queue = null, ulong submit = 7, bool indexed = true, int startInstance = -1, ulong counts = 0,
        long gate = 0, bool sourced = true) =>
        _prefetch.SubmitDrawAhead(_banks.Snapshot(null), gate, gate, indexed, startInstance, counts,
            source: sourced ? new DrawJobSource(queue ?? _queue, submit) : default);

    private void MoveUserData() => _banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);

    private void Idle() => Assert.True(Task.Run(_prefetch.WaitIdle).Wait(TimeSpan.FromSeconds(20)));

    private int Resolutions => _pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal));

    private static void AssertReport(string report, params (string Name, int Count)[] counts)
    {
        foreach (var (name, count) in counts)
        {
            Assert.Equal((name, count), (name, int.Parse(Regex.Match(report, $@"\b{name}=(\d+)").Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture)));
        }
    }

    public static TheoryData<RegisterStamp> Stamps => [.. Enum.GetValues<RegisterStamp>()];

    [Theory]
    [MemberData(nameof(Stamps))]
    public void OnlyADrawThatDiffersInItsUserDataIsMarked(RegisterStamp stamp)
    {
        var first = Draw();
        Assert.Equal(-1, first.DeltaOf);
        _banks.MarkWritten(1u << (int)stamp);
        var second = Draw();
        var userData = stamp is RegisterStamp.VertexUserData or RegisterStamp.PixelUserData or RegisterStamp.ComputeUserData;
        Assert.Equal(userData ? first.Index : -1, second.DeltaOf);
        // Whatever the second was, the third follows it.
        MoveUserData();
        Assert.Equal(second.Index, Draw().DeltaOf);
    }

    [Theory]
    [InlineData("queue")]
    [InlineData("submission")]
    [InlineData("indexed")]
    [InlineData("start_instance")]
    [InlineData("counts")]
    [InlineData("no_source")]
    public void AnotherArgumentTheResolutionReadsIsNoDelta(string what)
    {
        Draw();
        MoveUserData();
        var other = what switch
        {
            "queue" => Draw(queue: new object()),
            "submission" => Draw(submit: 8),
            "indexed" => Draw(indexed: false),
            "start_instance" => Draw(startInstance: 3),
            "counts" => Draw(counts: 0x1000),
            _ => Draw(sourced: false),
        };
        Assert.Equal(-1, other.DeltaOf);
        if (what == "no_source")
        {
            // Nor is it a base.
            MoveUserData();
            Assert.Equal(-1, Draw().DeltaOf);
        }
    }

    // Each non-indexed indirect draw reads its counts from its own record. The record gives the counts alone: the programs are
    // resolved from the registers, so the draw is the delta of the one before it (SHARPEMU_RESOLVE_DELTA_RECORDS).
    [Fact]
    public void ADrawWithAnotherCountsRecordIsADelta()
    {
        _pipelines.Delta = (_, last) =>
        {
            Assert.Same(_pipelines.Graphics, last.Programs);
            return _delta;
        };
        var first = Draw(indexed: false, counts: 0x1000);
        Idle();
        MoveUserData();
        var second = Draw(indexed: false, counts: 0x2000);
        Idle();
        Assert.Equal(first.Index, second.DeltaOf);
        Assert.Same(_delta, second.Programs);
        Assert.Equal(first.Inputs, second.Inputs);
        Assert.Equal(1, Resolutions);
        AssertReport(ResolveDelta.TakeReport(), ("marked", 1), ("taken", 1), ("counts_address", 0));
    }

    // A draw with a record and one without are two kinds of draw, whichever comes first.
    [Theory]
    [InlineData(0x1000ul, 0ul)]
    [InlineData(0ul, 0x1000ul)]
    public void ADrawWithARecordAndOneWithoutAreNoDelta(ulong first, ulong second)
    {
        Draw(indexed: false, counts: first);
        MoveUserData();
        Assert.Equal(-1, Draw(indexed: false, counts: second).DeltaOf);
        AssertReport(ResolveDelta.TakeReport(), ("marked", 0), ("first", 1), ("counts_address", 1));
    }

    // SHARPEMU_RESOLVE_DELTA_RECORDS=0: as before it, only a draw with the record of the one before is its delta.
    [Fact]
    public void WithTheRecordsSwitchOffAnotherRecordIsNoDelta()
    {
        var records = LiveSwitches.ResolveDeltaRecords.Value;
        LiveSwitches.ResolveDeltaRecords.SetNow(0);
        try
        {
            Draw(indexed: false, counts: 0x1000);
            MoveUserData();
            Assert.Equal(-1, Draw(indexed: false, counts: 0x2000).DeltaOf);
            MoveUserData();
            Assert.NotEqual(-1, Draw(indexed: false, counts: 0x2000).DeltaOf);
            Idle();
            AssertReport(ResolveDelta.TakeReport(), ("marked", 1), ("first", 1), ("counts_address", 1));
        }
        finally
        {
            LiveSwitches.ResolveDeltaRecords.SetNow(records);
        }
    }

    // A dispatch's job in between takes an index and no part in it; a draw expected to repeat submits no job at all
    // (AgcExports.DeferWholeDraw), so the draw after it still follows the one it repeated.
    [Fact]
    public void TheBaseIsTheLastDrawJobWhateverIsBetween()
    {
        var first = Draw();
        _prefetch.SubmitCompute(_banks.Snapshot(null), 0, 1, 1, 1, 1, false);
        MoveUserData();
        var second = Draw(gate: 1);
        Assert.Equal(2, second.Index);
        Assert.Equal(first.Index, second.DeltaOf);
        _prefetch.AdvanceGate(1);
    }

    [Fact]
    public void ADeltaTakesTheBaseItsShardResolvedLast()
    {
        _pipelines.Delta = (_, last) =>
        {
            Assert.Same(_pipelines.Graphics, last.Programs);
            return _delta;
        };
        var first = Draw();
        Idle();
        MoveUserData();
        var second = Draw();
        Idle();
        Assert.Same(_delta, second.Programs);
        Assert.Equal(first.Inputs, second.Inputs);
        Assert.Equal(1, Resolutions);
        Assert.Equal([first.Index], _pipelines.DeltasAsked);

        // The delta is the next one's base.
        _pipelines.Delta = (_, last) =>
        {
            Assert.Same(_delta, last.Programs);
            return _delta;
        };
        MoveUserData();
        Draw();
        Idle();
        Assert.Equal(second.Index, _pipelines.DeltasAsked[^1]);
        AssertReport(ResolveDelta.TakeReport(), ("marked", 2), ("taken", 2), ("unchanged", 1));
    }

    [Fact]
    public void AnAbandonedBaseIsNoneAndTheDrawIsResolvedAsAnyOther()
    {
        _pipelines.Delta = (_, _) => _delta;
        _pipelines.BeforeGraphicsResolve = _ => throw new InvalidOperationException("abandoned on purpose");
        var first = Draw();
        Idle();
        Assert.Equal(2, first.State);
        _pipelines.BeforeGraphicsResolve = null;
        MoveUserData();
        var second = Draw();
        Idle();
        Assert.Equal(first.Index, second.DeltaOf);
        Assert.Same(_pipelines.Graphics, second.Programs);
        Assert.Empty(_pipelines.DeltasAsked);
        AssertReport(ResolveDelta.TakeReport(), ("taken", 0), ("unresolved", 1));
    }

    [Fact]
    public void AMovedProgramStateIsNoBase()
    {
        _pipelines.Delta = (_, _) => _delta;
        Draw();
        Idle();
        _pipelines.ProgramState = new ProgramStateStamp(1, 0, 0);
        MoveUserData();
        var second = Draw();
        Idle();
        Assert.Same(_pipelines.Graphics, second.Programs);
        Assert.Equal(_pipelines.ProgramState, second.ProgramState);
        AssertReport(ResolveDelta.TakeReport(), ("program_state", 1), ("taken", 0));
    }

    [Fact]
    public void AMeshDrawIsNoBase()
    {
        _pipelines.Delta = (_, _) => _delta;
        var programs = Programs();
        _pipelines.Graphics = new GraphicsPrograms(programs.VertexInput, programs.PixelInput)
        {
            Vertex = programs.Vertex, Pixel = programs.Pixel, MeshInput = new MeshDrawConfiguration(),
        };
        Draw();
        Idle();
        MoveUserData();
        var second = Draw();
        Idle();
        Assert.Same(_pipelines.Graphics, second.Programs);
        AssertReport(ResolveDelta.TakeReport(), ("kind", 1), ("taken", 0));
    }

    [Fact]
    public void ABaseAnotherShardResolvedIsNone()
    {
        _prefetch.Dispose();
        _pipelines.ResolveShardCount = 2;
        var shard = 0;
        _pipelines.ShardOf = (_, _) => Volatile.Read(ref shard);
        _pipelines.Delta = (_, _) => _delta;
        _prefetch = NewPrefetch();
        Draw();
        Idle();
        shard = 1;
        MoveUserData();
        var second = Draw();
        Idle();
        Assert.Same(_pipelines.Graphics, second.Programs);
        // Back on the first shard, which resolved the job before the last.
        shard = 0;
        MoveUserData();
        var third = Draw();
        Idle();
        Assert.Same(_pipelines.Graphics, third.Programs);
        MoveUserData();
        var fourth = Draw();
        Idle();
        Assert.Same(_delta, fourth.Programs);
        AssertReport(ResolveDelta.TakeReport(), ("marked", 3), ("base", 2), ("taken", 1));
    }

    [Fact]
    public void OffMarksAndAsksNothing()
    {
        ResolveDelta.Mode = ResolveDelta.DeltaMode.Off;
        _pipelines.Delta = (_, _) => _delta;
        Draw();
        MoveUserData();
        var second = Draw();
        Idle();
        Assert.Equal(-1, second.DeltaOf);
        Assert.Same(_pipelines.Graphics, second.Programs);
        Assert.Equal(2, Resolutions);
        Assert.Empty(_pipelines.DeltasAsked);

        // The switch turned on: the draws before it are no bases.
        ResolveDelta.Mode = ResolveDelta.DeltaMode.On;
        MoveUserData();
        Assert.Equal(-1, Draw().DeltaOf);
        Idle();
    }

    // unmarked_by: each draw that is no delta is counted once, by the first argument or register that keeps it from being one.
    [Fact]
    public void ADrawThatIsNoDeltaIsCountedByItsFirstReason()
    {
        Draw();
        MoveUserData();
        Draw(submit: 8);
        MoveUserData();
        Draw(submit: 8, indexed: false);
        MoveUserData();
        Draw(submit: 8, indexed: false, startInstance: 3);
        MoveUserData();
        Draw(submit: 8, indexed: false, startInstance: 3, counts: 0x1000);
        _banks.MarkWritten(1u << (int)RegisterStamp.ContextDynamic);
        Draw(submit: 8, indexed: false, startInstance: 3, counts: 0x1000);
        MoveUserData();
        var marked = Draw(submit: 8, indexed: false, startInstance: 3, counts: 0x1000);
        Assert.NotEqual(-1, marked.DeltaOf);
        MoveUserData();
        Draw(queue: new object(), submit: 8, indexed: false, startInstance: 3, counts: 0x1000);
        Draw(sourced: false);
        Idle();

        AssertReport(ResolveDelta.TakeReport(), ("marked", 1), ("first", 1), ("submit", 1), ("indexed", 1), ("start_instance", 1),
            ("counts_address", 1), ("banks", 1), ("queue", 1), ("no_source", 1));
    }

    [Fact]
    public void ARefusalIsCountedByName()
    {
        for (var refusal = (ResolveDeltaRefusal)0; refusal < ResolveDeltaRefusal.Count; refusal++) ResolveDelta.NoteRefused(refusal);
        var names = Regex.Matches(ResolveDelta.TakeReport(), @"([a-z_]+)=1\b").Select(match => match.Groups[1].Value).ToArray();
        Assert.Equal((int)ResolveDeltaRefusal.Count, names.Distinct().Count());
        Assert.Contains("resolve_delta=(mode=on,", _prefetch.TakeResolverReport());
    }
}
