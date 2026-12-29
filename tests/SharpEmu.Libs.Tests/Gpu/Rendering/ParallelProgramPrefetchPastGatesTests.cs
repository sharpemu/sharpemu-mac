// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// While the worker waits for a compile, the resolving thread looks at the jobs behind a gate that cannot open meanwhile
// (ParallelProgramPrefetch.PastGates): what it finds starts compiles and is never what a draw takes.
[Collection(SchedulingStateCollection.Name)]
public sealed class ParallelProgramPrefetchPastGatesTests : IDisposable
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly FatalScope _fatal = new();
    private readonly ConcurrentHost _concurrent = new();
    private readonly ParallelProgramPrefetch _prefetch;
    private int _resolutions;

    public ParallelProgramPrefetchPastGatesTests()
    {
        var executor = new RenderExecutor(_host, _pipelines);
        _prefetch = new ParallelProgramPrefetch(executor, _host, _concurrent, allowCallerResolution: true) { PastGates = true };
        executor.Prefetch = _prefetch;
        _pipelines.BeforeGraphicsResolve = _ => Interlocked.Increment(ref _resolutions);
    }

    public void Dispose()
    {
        _prefetch.Dispose();
        _fatal.Dispose();
    }

    private sealed class ConcurrentHost : IConcurrentResolveHost
    {
        internal int Open, Released;
        public bool PrefetchedDrawsCrossDispatches => true;
        public void BeginConcurrentResolve() => Interlocked.Increment(ref Open);
        public object EndConcurrentResolve()
        {
            Interlocked.Decrement(ref Open);
            return this;
        }

        public bool IsStillCurrent(object assumptions) => true;
        public void ReleaseAssumptions(object assumptions) => Interlocked.Increment(ref Released);
    }

    private static bool Soon(Func<bool> condition) => SpinWait.SpinUntil(condition, Patience);

    private bool Take(RegisterBanks banks, ParallelProgramPrefetch.Job job, out GraphicsPrograms programs)
    {
        _prefetch.Current = job;
        var inputs = RenderExecutor.ProgramInputsOf(banks, _host.FormatSupport, _host.Fatal);
        return _prefetch.TryTakeGraphics(banks, in inputs, out programs);
    }

    [Fact]
    public void JobsBehindAClosedGateAreLookedAtOnceWhileTheWorkerWaitsAndStayQueued()
    {
        var banks = Banks().Snapshot();
        var jobs = Enumerable.Range(0, 5).Select(index => _prefetch.Submit(banks, gate: 1 + index)).ToArray();
        var dispatch = _prefetch.SubmitCompute(banks, 6, 1, 1, 1, 1, indirect: false);
        Thread.Sleep(20);
        Assert.Equal(0, Volatile.Read(ref _resolutions));

        _prefetch.BeginLookingPastGates();
        Assert.True(Soon(() => Volatile.Read(ref dispatch.ExpectedCompute) is not null));
        // One queued meanwhile is found too, though nothing wakes the thread for it.
        var late = _prefetch.Submit(banks, gate: 7);
        Assert.True(Soon(() => Volatile.Read(ref late.Expected) is not null));
        Thread.Sleep(20);
        _prefetch.EndLookingPastGates();

        Assert.All(jobs, job => Assert.Same(_pipelines.Graphics, job.Expected));
        Assert.All(jobs, job => Assert.Equal((0, null), (job.State, job.Programs)));
        Assert.Same(_pipelines.Compute, dispatch.ExpectedCompute);
        Assert.Equal((0, null), (dispatch.State, dispatch.ComputeResult));
        Assert.Equal(6, Volatile.Read(ref _resolutions));
        var (found, abandoned, _, _, _) = _prefetch.TakePastGateCounters();
        Assert.Equal((7L, 0L), (found, abandoned));
        Assert.Equal((0, 7), (_concurrent.Open, _concurrent.Released));
        // Nothing of it counts as resolved.
        Assert.Equal(0, _prefetch.TakeCounters().Resolved);
    }

    // What the draw takes is what its job resolves to once its gate is open, whatever was expected.
    [Fact]
    public void ADrawTakesWhatItsJobResolvesToAfterItsGateOpened()
    {
        var banks = Banks().Snapshot();
        var expected = _pipelines.Graphics;
        var job = _prefetch.Submit(banks, gate: 1);
        _prefetch.BeginLookingPastGates();
        Assert.True(Soon(() => Volatile.Read(ref job.Expected) is not null));
        _prefetch.EndLookingPastGates();

        var real = Programs();
        _pipelines.Graphics = real;
        _prefetch.WaitForLookPastGate();
        _prefetch.AdvanceGate(1);
        _prefetch.WaitIdle();
        Assert.Equal((1, 1L), (job.State, job.ExecutedAtStart));
        Assert.True(Take(banks, job, out var taken));
        Assert.Same(real, taken);
        Assert.NotSame(expected, taken);
        _prefetch.Retire(job);
        Assert.Null(job.Expected);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void NothingIsLookedAtWithoutAWaitOrWithTheSwitchOff(bool enabled, bool waits)
    {
        _prefetch.PastGates = enabled;
        var job = _prefetch.Submit(Banks().Snapshot(), gate: 1);
        if (waits)
        {
            _prefetch.BeginLookingPastGates();
        }

        Thread.Sleep(120);
        Assert.Null(job.Expected);
        Assert.Equal(0, Volatile.Read(ref _resolutions));
        _prefetch.EndLookingPastGates();
    }

    // The item that holds the gate runs beside no resolution of the draws after it, and neither does host work that pauses the
    // resolver; a caller does not take a job from under a look.
    [Fact]
    public void TheItemAtTheGateAndAPauseWaitForTheLookThatRuns()
    {
        using var looking = new ManualResetEventSlim();
        using var go = new ManualResetEventSlim();
        _pipelines.BeforeGraphicsResolve = _ =>
        {
            Assert.True(ParallelProgramPrefetch.LookingPastGate);
            looking.Set();
            go.Wait(Patience);
        };
        var job = _prefetch.Submit(Banks().Snapshot(), gate: 1);
        _prefetch.WaitForLookPastGate();
        _prefetch.BeginLookingPastGates();
        Assert.True(looking.Wait(Patience));
        _prefetch.EndLookingPastGates();
        Assert.False(ParallelProgramPrefetch.LookingPastGate);

        var item = Task.Run(_prefetch.WaitForLookPastGate);
        var pause = Task.Run(_prefetch.Pause);
        Assert.False(_prefetch.TryResolveOnCaller(job));
        Assert.False(Task.WaitAny([item, pause], 50) >= 0, "Something ran beside the look.");
        go.Set();
        Assert.True(Task.WaitAll([item, pause], Patience));
        _prefetch.Resume();
        Assert.True(_prefetch.TakePastGateCounters().WaitMilliseconds > 0);

        _pipelines.BeforeGraphicsResolve = null;
        _prefetch.AdvanceGate(1);
        _prefetch.WaitIdle();
        Assert.Equal(1, job.State);
    }

    // Bytes that something ahead of the job still changes, or registers that are not what the draw will have.
    [Fact]
    public void ALookThatFailsLeavesTheJobAsItWas()
    {
        var banks = Banks().Snapshot();
        _pipelines.BeforeGraphicsResolve = _ => throw new InvalidOperationException("held by a queued store");
        var job = _prefetch.Submit(banks, gate: 1);
        _prefetch.BeginLookingPastGates();
        var abandoned = 0L;
        Assert.True(Soon(() => (abandoned += _prefetch.TakePastGateCounters().Abandoned) == 1));
        _prefetch.EndLookingPastGates();
        Assert.Null(job.Expected);
        Assert.Equal(0, _concurrent.Open);
        Assert.Equal(0, _prefetch.TakeCounters().Abandoned);

        _pipelines.BeforeGraphicsResolve = null;
        _prefetch.AdvanceGate(1);
        _prefetch.WaitIdle();
        Assert.True(Take(banks, job, out _));
    }

    [Fact]
    public void AStopDuringALookEndsTheThread()
    {
        using var looking = new ManualResetEventSlim();
        _pipelines.BeforeGraphicsResolve = _ =>
        {
            looking.Set();
            Thread.Sleep(50);
        };
        var jobs = Enumerable.Range(0, 50).Select(_ => _prefetch.Submit(Banks().Snapshot(), gate: 1)).ToArray();
        _prefetch.BeginLookingPastGates();
        Assert.True(looking.Wait(Patience));
        Assert.True(_prefetch.Stop());
        Assert.True(_prefetch.ResolversEnded);
        Assert.All(jobs, job => Assert.Equal(2, job.State));
        _prefetch.WaitForLookPastGate();
    }
}
