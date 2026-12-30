// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// SHARPEMU_TAKE_REPAIR at the take: which refusals are repaired and from what, what each is counted as, and what the switch
/// does. What a repair makes is KeptStageInputsTests.TakeRepair's.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class TakeRepairTests : IDisposable
{
    private sealed class ConcurrentHost : IConcurrentResolveHost
    {
        internal bool Current;
        internal int DrawRefusals;
        public bool AllowsCallerResolution => false;
        public bool PrefetchedDrawsCrossDispatches => true;
        public void BeginConcurrentResolve() { }
        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => Current;
        public void NoteDrawTakeRefused() => DrawRefusals++;
    }

    private readonly int _mode = LiveSwitches.TakeRepair.Value;
    private readonly FatalScope _fatal = new();
    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly ConcurrentHost _concurrent = new();
    private readonly GraphicsPrograms _repaired = Programs();
    private readonly RegisterBanks _banks = Banks().Snapshot();
    private readonly RenderExecutor _executor;
    private readonly ParallelProgramPrefetch _prefetch;

    public TakeRepairTests()
    {
        LiveSwitches.TakeRepair.SetNow(1);
        _executor = new RenderExecutor(_host, _pipelines);
        _prefetch = new ParallelProgramPrefetch(_executor, _host, _concurrent) { LookaheadMode = ParallelProgramPrefetch.DrawLookaheadMode.On };
        _pipelines.Delta = (_, _) => _repaired;
    }

    public void Dispose()
    {
        _prefetch.Dispose();
        LiveSwitches.TakeRepair.SetNow(_mode);
        _fatal.Dispose();
    }

    private ParallelProgramPrefetch.Job Resolved()
    {
        var job = _prefetch.SubmitDrawAhead(_banks, 0, 0);
        _prefetch.WaitIdle();
        return job;
    }

    private GraphicsPrograms? Take(ParallelProgramPrefetch.Job job, bool otherInputs = false, DrawTakePath path = DrawTakePath.Indexed)
    {
        _prefetch.Current = job;
        var inputs = RenderExecutor.ProgramInputsOf(_banks, _host.FormatSupport, _host.Fatal, indexed: otherInputs);
        return _prefetch.TryTakeGraphics(_banks, in inputs, out var programs, path) ? programs : null;
    }

    private int Resolutions => _pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal));

    private static void AssertReport(string report, params (string Name, int Count)[] counts)
    {
        foreach (var (name, count) in counts)
        {
            Assert.Equal((name, count), (name, int.Parse(Regex.Match(report, $@"\b{name}=(\d+)").Groups[1].Value, CultureInfo.InvariantCulture)));
        }
    }

    [Fact]
    public void ARefusedTakeIsRepairedFromItsOwnJob()
    {
        var job = Resolved();
        ResolveDeltaBase? asked = null;
        _pipelines.Delta = (banks, last) =>
        {
            asked = last;
            Assert.Same(_banks, banks);
            Assert.Same(job.Programs, last.Programs);
            Assert.Equal((job.Index, job.Inputs, job.ProgramState), (last.Index, last.Inputs, last.State));
            Assert.False(last.Described);
            return _repaired;
        };
        Assert.Same(_repaired, Take(job));
        Assert.Equal(1, Resolutions);
        Assert.Equal(1, _concurrent.DrawRefusals);
        // Nothing holds the draw's programs until the next repair.
        Assert.Null(asked!.Programs);
        var counters = _prefetch.TakeCounters();
        Assert.Equal((0L, 1L), (counters.Taken, counters.Refused));
        AssertReport(_prefetch.TakeRepairReport(), ("repaired", 1), ("unchanged", 0), ("verified", 0));
        AssertReport(_prefetch.TakeRepairReport(), ("repaired", 0));
    }

    [Fact]
    public void ATakeThatStandsIsNotRepaired()
    {
        _concurrent.Current = true;
        var job = Resolved();
        Assert.Same(_pipelines.Graphics, Take(job));
        Assert.Empty(_pipelines.DeltasAsked);
        Assert.EndsWith("draw_takes_refused=()", _prefetch.TakeRepairReport());
    }

    [Theory]
    [InlineData("inputs")]
    [InlineData("replanned")]
    [InlineData("job_abandoned")]
    [InlineData("unresolved")]
    public void ARefusalThatLeavesNoBaseIsLeftToTheDraw(string why)
    {
        if (why == "job_abandoned") _pipelines.BeforeGraphicsResolve = static _ => throw new InvalidOperationException("abandoned on purpose");
        if (why == "unresolved") _pipelines.Graphics = new GraphicsPrograms { Available = false };
        var job = Resolved();
        if (why == "replanned") _pipelines.ProgramState = new ProgramStateStamp(1, 0, 0);
        Assert.Null(Take(job, otherInputs: why == "inputs"));
        Assert.Empty(_pipelines.DeltasAsked);
        AssertReport(_prefetch.TakeRepairReport(), ("repaired", 0), (why, 1));
    }

    [Fact]
    public void ARefusedOrAbandonedRepairIsLeftToTheDraw()
    {
        _pipelines.Delta = static (_, _) => null;
        Assert.Null(Take(Resolved()));
        _pipelines.Delta = static (_, _) => throw new SharpEmu.Libs.Gpu.Scheduling.GpuFatal.AbandonedWorkException("left to the draw");
        Assert.Null(Take(Resolved()));
        AssertReport(_prefetch.TakeRepairReport(), ("repaired", 0), ("unsupported", 1), ("abandoned", 1), ("job_abandoned", 0));
    }

    [Fact]
    public void OffResolvesAsBeforeAndStillCountsTheRefusal()
    {
        LiveSwitches.TakeRepair.SetNow(0);
        Assert.Null(Take(Resolved(), path: DrawTakePath.Delta));
        Assert.Empty(_pipelines.DeltasAsked);
        var report = _prefetch.TakeRepairReport();
        Assert.StartsWith("take_repair=(mode=off,repaired=0,", report);
        Assert.EndsWith("draw_takes_refused=(ownership=(delta=1))", report);
    }

    // A guest read of a repair may run deferred work whose draws are repaired in turn.
    [Fact]
    public void ARepairInsideARepairHasABaseOfItsOwn()
    {
        var outer = Resolved();
        var inner = Resolved();
        var nested = Programs();
        var depth = 0;
        _pipelines.Delta = (_, last) =>
        {
            if (++depth == 2) return nested;
            Assert.Same(nested, Take(inner));
            Assert.Equal(outer.Index, last.Index);
            Assert.Same(outer.Programs, last.Programs);
            return _repaired;
        };
        Assert.Same(_repaired, Take(outer));
        AssertReport(_prefetch.TakeRepairReport(), ("repaired", 2));
    }

    [Fact]
    public void VerifyResolvesTheDrawAsWellAndStopsAtADifference()
    {
        LiveSwitches.TakeRepair.SetNow(2);
        // Equal to what the draw's own resolution gives, though another object.
        var usual = _pipelines.Graphics;
        var equal = new GraphicsPrograms { Vertex = usual.Vertex, Pixel = usual.Pixel, VertexInput = usual.VertexInput, PixelInput = usual.PixelInput };
        _pipelines.Delta = (_, _) => equal;
        Assert.Same(equal, Take(Resolved()));
        Assert.Equal(2, Resolutions);
        AssertReport(_prefetch.TakeRepairReport(), ("repaired", 1), ("verified", 1), ("verify_raced", 0));

        // Another vertex buffer, and nothing moved: both are made again and still differ.
        var wrong = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]);
        _pipelines.Delta = (_, _) => wrong;
        var fatal = Assert.ThrowsAny<Exception>(() => Take(Resolved()));
        Assert.Contains("[GPU][TAKE_REPAIR] verify mismatch field=", fatal.Message);
        Assert.Contains("refused=ownership", fatal.Message);
        Assert.Contains("differences=[", fatal.Message);

        // The repair made again gives another answer: guest memory moved, and the later resolution is the draw's.
        var asked = 0;
        _pipelines.Delta = (_, _) => asked++ == 0 ? wrong : equal;
        Assert.Same(_pipelines.Graphics, Take(Resolved()));
        AssertReport(_prefetch.TakeRepairReport(), ("verified", 2), ("verify_raced", 1));
    }

    [Fact]
    public void RefusalsAreCountedByReasonAndByWhoAsked()
    {
        LiveSwitches.TakeRepair.SetNow(0);
        for (var path = (DrawTakePath)0; path < DrawTakePath.Count; path++) Take(Resolved(), path: path);
        Take(Resolved(), otherInputs: true, DrawTakePath.Auto);
        Assert.EndsWith("draw_takes_refused=(inputs=(auto=1),ownership=(other=1,indexed=1,indexed_indirect=1,auto=1,auto_indirect=1,stores=1,tessellation=1,delta=1))",
            _prefetch.TakeRepairReport());
        Assert.Contains(" take_repair=(mode=off,", _prefetch.TakeResolverReport());
    }

    // The executor says what asks.
    [Fact]
    public void ADrawIsCountedUnderItsOwnPath()
    {
        LiveSwitches.TakeRepair.SetNow(0);
        _executor.Prefetch = _prefetch;
        _prefetch.Current = Resolved();
        _executor.DrawAuto(1, _banks, Auto(3));
        _prefetch.Current = _prefetch.SubmitDrawAhead(_banks, 0, 0, indexed: true);
        _prefetch.WaitIdle();
        _executor.DrawIndexed(1, _banks, Indexed(3));
        Assert.EndsWith("draw_takes_refused=(ownership=(indexed=1,auto=1))", _prefetch.TakeRepairReport());
    }
}
