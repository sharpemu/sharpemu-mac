// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// A draw takes the programs a prefetch resolved from its banks, or resolves them itself.
[Collection(SchedulingStateCollection.Name)]
public sealed class RenderExecutorPrefetchTests : IDisposable
{
    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public RenderExecutorPrefetchTests() => _executor = new RenderExecutor(_host, _pipelines);

    public void Dispose() => _fatal.Dispose();

    private sealed class ConcurrentHost(bool current) : IConcurrentResolveHost
    {
        public void BeginConcurrentResolve() { }
        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => ReferenceEquals(this, assumptions) && current;
    }

    // The render host releases what the resolvers read right after it disposes the prefetch (MetalRenderHost.Dispose):
    // Dispose returns once they have ended, not merely told to. A second Dispose is harmless.
    [Fact]
    public void DisposeReturnsOnceTheResolverThreadsHaveEnded()
    {
        var prefetch = new ParallelProgramPrefetch(_executor, _host, new ConcurrentHost(true));
        prefetch.Current = prefetch.Submit(Banks(PrimitiveTriangleStrip).Snapshot(), indexed: false);
        prefetch.WaitIdle();
        Assert.False(prefetch.ResolversEnded);

        prefetch.Dispose();

        Assert.True(prefetch.ResolversEnded);
        prefetch.Dispose();
    }

    // A resolver that blocks in its resolution until the test lets it go (the host's BeginConcurrentResolve runs
    // first in every resolution); the caller's own resolutions do not block.
    private sealed class BlockingConcurrentHost : IConcurrentResolveHost, IDisposable
    {
        public readonly ManualResetEventSlim Entered = new();
        public readonly ManualResetEventSlim Release = new();

        public void BeginConcurrentResolve()
        {
            if (Thread.CurrentThread.Name?.StartsWith(ParallelProgramPrefetch.ThreadName, StringComparison.Ordinal) == true)
            {
                Entered.Set();
                Release.Wait();
            }
        }

        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => true;

        public void Dispose()
        {
            Release.Set();
            Entered.Dispose();
        }
    }

    private static int GraphicsResolutions(FakePipelineProvider pipelines) =>
        pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal));

    // Waits on another thread, so a wait that never returns fails the test instead of hanging it.
    private static void AssertReturns(Action wait, string what) =>
        Assert.True(Task.Run(wait).Wait(TimeSpan.FromSeconds(10)), $"{what} did not return once the prefetch stopped");

    // A job submitted to a stopped prefetch is not queued (no resolver is left to take it): it comes back finished and
    // abandoned, nothing waits for it, and its draw resolves its programs itself. Queued, its waiters waited forever.
    [Fact]
    public void AJobSubmittedAfterStopComesBackAbandonedAndItsDrawResolvesItsOwnPrograms()
    {
        var prefetch = new ParallelProgramPrefetch(_executor, _host, new ConcurrentHost(true));
        Assert.True(prefetch.Stop());
        _executor.Prefetch = prefetch;
        var banks = Banks();

        var job = prefetch.Submit(banks, indexed: false);

        AssertReturns(prefetch.WaitIdle, "WaitIdle");
        AssertReturns(() => prefetch.WaitFinished(prefetch.Submitted), "WaitFinished");
        Assert.Equal(0, GraphicsResolutions(_pipelines));
        prefetch.Current = job;
        AssertReturns(() => _executor.DrawAuto(1, banks, Auto(3)), "The draw's take");
        Assert.Equal(1, GraphicsResolutions(_pipelines));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw ", StringComparison.Ordinal));
    }

    // Jobs still queued when the prefetch stops (here held by a gate no item will open) are released abandoned: every
    // wait returns, and each draw resolves its own programs. The resolvers left them queued and their waiters hung.
    [Fact]
    public void JobsQueuedWhenThePrefetchStopsAreReleasedToTheirDraws()
    {
        var prefetch = new ParallelProgramPrefetch(_executor, _host, new ConcurrentHost(true));
        _executor.Prefetch = prefetch;
        var first = Banks();
        var second = Banks();
        var firstJob = prefetch.Submit(first, gate: 5, indexed: false);
        var secondJob = prefetch.Submit(second, gate: 5, indexed: false);

        Assert.True(prefetch.Stop());

        AssertReturns(prefetch.WaitIdle, "WaitIdle");
        AssertReturns(() => prefetch.WaitFinished(2), "WaitFinished");
        AssertReturns(prefetch.Pause, "Pause");
        prefetch.Resume();
        Assert.Equal(0, GraphicsResolutions(_pipelines));
        prefetch.Current = firstJob;
        AssertReturns(() => _executor.DrawAuto(1, first, Auto(3)), "The first draw's take");
        prefetch.Current = secondJob;
        AssertReturns(() => _executor.DrawAuto(1, second, Auto(3)), "The second draw's take");
        Assert.Equal(2, GraphicsResolutions(_pipelines));
        Assert.Equal(2, _host.Calls.Count(call => call.StartsWith("draw ", StringComparison.Ordinal)));
    }

    // A resolver still in its resolution when Stop gives up on it is reported and left; Stop says so, and every wait,
    // the take's wait for that very job included, returns instead of waiting for it. The draw resolves its own programs.
    [Fact]
    public void WaitsReturnOnceStopHasLeftAResolverRunning()
    {
        using var concurrent = new BlockingConcurrentHost();
        var prefetch = new ParallelProgramPrefetch(_executor, _host, concurrent, allowCallerResolution: false)
        {
            StopTimeout = TimeSpan.FromMilliseconds(100),
        };
        _executor.Prefetch = prefetch;
        var banks = Banks();
        var job = prefetch.Submit(banks, indexed: false);
        Assert.True(concurrent.Entered.Wait(TimeSpan.FromSeconds(10)), "The resolver never took the job");

        Assert.False(prefetch.Stop());
        Assert.False(prefetch.Stop());

        AssertReturns(prefetch.WaitIdle, "WaitIdle");
        AssertReturns(() => prefetch.WaitFinished(1), "WaitFinished");
        AssertReturns(prefetch.Pause, "Pause");
        prefetch.Resume();
        prefetch.Current = job;
        AssertReturns(() => _executor.DrawAuto(1, banks, Auto(3)), "The draw's take");
        Assert.Contains(_host.Calls, call => call.StartsWith("draw ", StringComparison.Ordinal));

        concurrent.Release.Set();
        Assert.True(SpinWait.SpinUntil(() => prefetch.ResolversEnded, TimeSpan.FromSeconds(10)));
    }

    [Theory]
    [InlineData(false, false, true, true)]
    [InlineData(true, true, true, true)]
    [InlineData(true, false, true, false)]
    [InlineData(false, true, true, false)]
    [InlineData(true, true, false, false)]
    public void MeshPrefetchPreservesDrawModeAndOwnership(bool indexed, bool requestedIndexed, bool current, bool accepted)
    {
        _pipelines.MeshShadersSupported = true;
        var banks = Banks(PrimitiveTriangleStrip);
        banks.Context.ShaderStages = 0x20;
        var snapshot = banks.Snapshot();
        using var prefetch = new ParallelProgramPrefetch(_executor, _host, new ConcurrentHost(current));
        prefetch.Current = prefetch.Submit(snapshot, indexed: indexed);
        prefetch.WaitIdle();
        var inputs = RenderExecutor.ProgramInputsOf(snapshot, _host.FormatSupport, _host.Fatal, requestedIndexed);

        Assert.Equal(accepted, prefetch.TryTakeGraphics(snapshot, in inputs, out var programs));
        if (accepted) Assert.Same(_pipelines.Graphics, programs);
        Assert.Single(_pipelines.Calls, call => call.StartsWith("get_mesh_programs", StringComparison.Ordinal));
        Assert.DoesNotContain(_pipelines.Calls, call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal));
        Assert.Equal(indexed ? 4u : PrimitiveTriangleStrip, _pipelines.MeshPrimitiveType);
        Assert.Equal(PrimitiveTriangleStrip, snapshot.UserConfig.PrimitiveType);
        Assert.Equal(PrimitiveTriangleStrip, banks.UserConfig.PrimitiveType);
    }

    [Theory]
    [InlineData(4u, false)]
    [InlineData(4u, true)]
    [InlineData(6u, false)]
    [InlineData(6u, true)]
    [InlineData(2u, false)]
    [InlineData(2u, true)]
    public void MeshResolutionCopiesUserConfigOnlyForIndexedStripExpansion(uint primitive, bool indexed)
    {
        _pipelines.MeshShadersSupported = true;
        var banks = Banks(primitive);
        banks.Context.ShaderStages = 0x20;
        banks.UserConfig.OrderedAppend.Control = 5;
        banks.UserConfig.OrderedAppend.Counters[5] = new() { Counter = 17, Address = 23 };
        var snapshot = banks.Snapshot();
        var inputs = RenderExecutor.ProgramInputsOf(snapshot, _host.FormatSupport, _host.Fatal, indexed);

        _executor.ResolveGraphicsPrograms(snapshot, in inputs);

        var resolved = Assert.IsType<UserConfigRegisters>(_pipelines.MeshUserConfig);
        if (indexed && primitive == PrimitiveTriangleStrip)
        {
            Assert.NotSame(snapshot.UserConfig, resolved);
            Assert.Equal(4u, resolved.PrimitiveType);
            Assert.Equal(5u, resolved.OrderedAppend.Control);
            Assert.Equal(17u, resolved.OrderedAppend.Counters[5].Counter);
            Assert.Equal(23u, resolved.OrderedAppend.Counters[5].Address);
            resolved.OrderedAppend.Counters[5].Counter = 99;
            Assert.Equal(17u, snapshot.UserConfig.OrderedAppend.Counters[5].Counter);
        }
        else
        {
            Assert.Same(snapshot.UserConfig, resolved);
        }
        Assert.Equal(primitive, snapshot.UserConfig.PrimitiveType);
        Assert.Equal(primitive, banks.UserConfig.PrimitiveType);
    }

    // Resolves ahead with the executor, as a worker would, and hands the result back once.
    private sealed class AheadPrefetch(RenderExecutor executor, IRenderHost host) : IProgramPrefetch
    {
        private RegisterBanks? _banks;
        private GraphicsProgramInputs _inputs;
        private GraphicsPrograms? _programs;

        public int Taken { get; private set; }

        public int Declined { get; private set; }

        public void Resolve(RegisterBanks banks, bool indexed = false)
        {
            _banks = banks;
            _inputs = RenderExecutor.ProgramInputsOf(banks, host.FormatSupport, host.Fatal, indexed);
            _programs = executor.ResolveGraphicsPrograms(banks, in _inputs);
        }

        public bool TryTakeGraphics(RegisterBanks banks, in GraphicsProgramInputs inputs, out GraphicsPrograms programs, DrawTakePath path = DrawTakePath.Other)
        {
            if (_programs is not null && ReferenceEquals(banks, _banks) && inputs.Equals(_inputs))
            {
                programs = _programs;
                _programs = null;
                Taken++;
                return true;
            }

            programs = null!;
            Declined++;
            return false;
        }
    }

    [Fact]
    public void ADrawTakesTheProgramsResolvedAheadFromItsBanks()
    {
        var prefetch = new AheadPrefetch(_executor, _host);
        _executor.Prefetch = prefetch;
        var banks = Banks();
        prefetch.Resolve(banks);
        var resolutions = _pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal));

        _executor.DrawAuto(1, banks, Auto(3));

        Assert.Equal(1, prefetch.Taken);
        Assert.Equal(resolutions, _pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal)));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw ", StringComparison.Ordinal));
    }

    [Fact]
    public void ADrawWithOtherBanksResolvesItsOwnPrograms()
    {
        var prefetch = new AheadPrefetch(_executor, _host);
        _executor.Prefetch = prefetch;
        prefetch.Resolve(Banks());

        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.Equal((0, 1), (prefetch.Taken, prefetch.Declined));
        Assert.Equal(2, _pipelines.Calls.Count(call => call.StartsWith("get_graphics_programs", StringComparison.Ordinal)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void IndexedDrawAcceptsOnlyIndexedPrefetch(bool indexed)
    {
        var prefetch = new AheadPrefetch(_executor, _host);
        _executor.Prefetch = prefetch;
        var banks = Banks();
        prefetch.Resolve(banks, indexed);

        _executor.DrawIndexed(1, banks, Indexed(3));

        Assert.Equal(indexed ? (1, 0) : (0, 1), (prefetch.Taken, prefetch.Declined));
    }
}
