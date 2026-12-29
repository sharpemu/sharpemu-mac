// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Pipelines compiled ahead of their draws while the worker waits (MetalRenderHost.PipelinesAhead, MetalPipelineCompiler.Ahead):
/// the compiler's order, hand-over, failures and teardown on their own, and whole scenes with several new pipelines queued
/// behind a compile the worker waits for, drawn with the look-ahead on and off.
/// </summary>
public sealed class MetalPipelinesAheadTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    private static MetalPipelineCompiler.Result Named(string name) => new(0, name);

    private static bool Soon(Func<bool> condition) => SpinWait.SpinUntil(condition, Patience);

    // A compile leaves the in-flight count just before its result is there to take, so what takes it next waits for the
    // compile itself.
    private static bool Finished(MetalPipelineCompiler compiler, params object[] keys) =>
        Array.TrueForAll(keys, key => compiler.Completion(key) is { } done && done.Wait(Patience));

    [Fact]
    public void WhatADrawAskedForIsBuiltBeforeWhatWasOnlyStartedAhead()
    {
        using var compiler = new MetalPipelineCompiler(static () => { }, 1);
        using var busy = new ManualResetEventSlim();
        using var free = new ManualResetEventSlim();
        var order = new List<string>();
        Func<MetalPipelineCompiler.Result> Build(string name) => () =>
        {
            lock (order) order.Add(name);
            return Named(name);
        };
        Assert.False(compiler.TryTake("busy", () => { busy.Set(); free.Wait(); return Named("busy"); }, out _));
        Assert.True(busy.Wait(Patience));

        Assert.True(compiler.StartAhead("first", Build("first"), null, 1, null));
        Assert.True(compiler.StartAhead("second", Build("second"), null, 2, null));
        Assert.False(compiler.StartAhead("second", Build("again"), null, 2, null));
        Assert.False(compiler.TryTake("asked", Build("asked"), out _));
        // Its draw came: it goes before the other one, and is built once.
        Assert.False(compiler.TryTake("second", Build("again"), out _));
        free.Set();

        Assert.True(Finished(compiler, "asked", "second", "first"));
        Assert.Equal(["asked", "second", "first"], order);
        Assert.True(compiler.TryTake("second", Build("again"), out var second));
        Assert.Equal("second", second!.VertexLayout);
        Assert.Equal((1L, 0L, 0L), compiler.TakeAheadCounters());
    }

    [Fact]
    public void AnAheadCompileTakesNoCompilerThreadUntilItsLibrariesAreThere()
    {
        using var compiler = new MetalPipelineCompiler(static () => { }, 1);
        var libraries = new TaskCompletionSource();
        var builds = 0;
        Assert.True(compiler.StartAhead("ahead", () => { Interlocked.Increment(ref builds); return Named("ahead"); }, null, 1, libraries.Task));

        // The only compiler thread is free for this one.
        Assert.False(compiler.TryTake("asked", () => Named("asked"), out _));
        Assert.True(Finished(compiler, "asked"));
        Assert.True(compiler.TryTake("asked", () => Named("asked"), out _));
        Assert.Equal(0, Volatile.Read(ref builds));

        libraries.SetResult();
        Assert.True(Soon(() => compiler.InFlight == 0));
        Assert.Equal(1, builds);
    }

    [Fact]
    public void ACompileTheWorkerWaitsForIsBuiltElsewhereAtOnceWhenNoCompilerThreadTookIt()
    {
        using var gate = new ManualResetEventSlim(false);
        using var compiler = new MetalPipelineCompiler(static () => { }, 1) { Gate = gate };
        var thread = 0;
        MetalPipelineCompiler.Result Build()
        {
            thread = Environment.CurrentManagedThreadId;
            return Named("needed");
        }

        Assert.Null(compiler.StartNow("needed"));
        Assert.False(compiler.TryTake("held", () => Named("held"), out _));
        Assert.False(compiler.TryTake("needed", Build, out _));
        Assert.True(compiler.StartNow("needed")!.Wait(Patience), "The compile stayed behind the compiler threads.");
        Assert.NotEqual(Environment.CurrentManagedThreadId, thread);
        Assert.True(compiler.TryTake("needed", Build, out var needed));
        Assert.Equal("needed", needed!.VertexLayout);
        Assert.Equal(1, compiler.InFlight);
    }

    [Fact]
    public void AnAheadCompileThatFailedIsCompiledAgainForItsDrawWhichReportsWhatIsReal()
    {
        using var compiler = new MetalPipelineCompiler(static () => { }, 1);
        static MetalPipelineCompiler.Result Fail() => throw new InvalidOperationException("ahead");
        Assert.True(compiler.StartAhead("asked", Fail, null, 1, null));
        Assert.True(compiler.StartAhead("waited", Fail, null, 1, null));
        Assert.True(compiler.StartAhead("never", Fail, null, 1, null));
        Assert.True(Finished(compiler, "asked", "waited", "never"));

        Assert.False(compiler.TryTake("asked", () => Named("again"), out _));
        Assert.True(Finished(compiler, "asked"));
        Assert.True(compiler.TryTake("asked", () => Named("third"), out var asked));
        Assert.Equal("again", asked!.VertexLayout);
        // Nothing to wait for: the caller builds it itself.
        Assert.False(compiler.TryWait("waited", out _));
        Assert.Equal((0L, 0L, 2L), compiler.TakeAheadCounters());
        Assert.Equal(1, compiler.DropAbandoned(long.MaxValue, 2));
        Assert.Equal((0L, 1L, 0L), compiler.TakeAheadCounters());

        // The draw's own compile failing is the draw's failure.
        Assert.False(compiler.TryTake("asked", static () => throw new InvalidOperationException("real"), out _));
        Assert.True(Finished(compiler, "asked"));
        Assert.Equal("real", Assert.Throws<InvalidOperationException>(() => compiler.TryTake("asked", () => Named("late"), out _)).Message);
    }

    [Fact]
    public void AResultStartedAheadIsKeptUntilTheLastDrawExpectingItRan()
    {
        using var compiler = new MetalPipelineCompiler(static () => { }, 1);
        Assert.False(compiler.Expects("a", 10));
        Assert.True(compiler.StartAhead("a", () => Named("a"), null, 10, null));
        Assert.True(Finished(compiler, "a"));

        Assert.Equal(0, compiler.DropAbandoned(long.MaxValue, 10));
        Assert.True(compiler.Expects("a", 12));
        Assert.True(compiler.Expects("a", 11));
        Assert.Equal(0, compiler.DropAbandoned(long.MaxValue, 12));
        Assert.Equal(1, compiler.DropAbandoned(long.MaxValue, 13));
        Assert.Equal((0L, 1L, 0L), compiler.TakeAheadCounters());
        Assert.False(compiler.Expects("a", 14));

        // Nobody took it: it is not started ahead again until something asks for it itself.
        Assert.True(compiler.IsUnwanted("a"));
        Assert.False(compiler.TryTake("a", () => Named("asked"), out _));
        Assert.False(compiler.IsUnwanted("a"));
    }

    [Fact]
    public void TeardownDropsAheadCompilesNotBuiltYetAndWaitsForTheOneNeededNow()
    {
        using var gate = new ManualResetEventSlim(false);
        using var building = new ManualResetEventSlim();
        var compiler = new MetalPipelineCompiler(static () => { }, 1) { Gate = gate };
        var libraries = new TaskCompletionSource();
        var builds = 0;
        var ended = false;
        MetalPipelineCompiler.Result Count()
        {
            Interlocked.Increment(ref builds);
            return Named("ahead");
        }

        Assert.True(compiler.StartAhead("waiting", Count, null, 1, libraries.Task));
        Assert.True(compiler.StartAhead("queued", Count, null, 1, null));
        Assert.False(compiler.TryTake("needed", () => { building.Set(); Thread.Sleep(100); ended = true; return Named("needed"); }, out _));
        var needed = compiler.StartNow("needed")!;
        Assert.True(building.Wait(Patience));

        Assert.True(Task.Run(compiler.Dispose).Wait(Patience), "Teardown hung.");
        Assert.True(needed.IsCompleted);
        Assert.True(ended);
        // The library the last one waited for ends after the teardown.
        libraries.SetResult();
        Assert.Equal(0, builds);
        Assert.False(compiler.StartAhead("late", Count, null, 1, null));
    }

    // What the look-ahead asks the host before it derives anything: a pipeline compiling or once compiled for nobody is left.
    [Fact]
    public void TheHostTellsWhatIsCompilingAndWhatNobodyTook()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var program = new SharpEmu.Libs.Gpu.Rendering.ShaderProgram(0x7A11);
        Assert.Null(rig.Host.KnownComputePipeline(program, 1));
        Assert.True(rig.Host.PipelineCompiler.StartAhead(program.Id, () => Named("ahead"), null, 1, null));
        Assert.Equal(PipelineAheadResult.Compiling, rig.Host.KnownComputePipeline(program, 1));
        Assert.True(Finished(rig.Host.PipelineCompiler, program.Id));
        Assert.Equal(1, rig.Host.PipelineCompiler.DropAbandoned(long.MaxValue));
        Assert.Equal(PipelineAheadResult.Unwanted, rig.Host.KnownComputePipeline(program, 1));
    }

    private const uint Size = 32;
    private const int BlendFunctions = 5;

    // Programs of their own that draw the same: s_nop in front (as in MetalAsyncPipelineTests).
    private static readonly uint[] PaddedColor = [0xBF800000, .. ScenePrograms.InterpolatedColor];
    private static readonly uint[] TwicePaddedColor = [0xBF800000, 0xBF800000, .. ScenePrograms.InterpolatedColor];

    private sealed record SceneResult(byte[] First, byte[] Second, long Waits, long[] Looks, long Taken, long Unused, long Failed)
    {
        public long this[PipelineAheadResult result] => Looks[(int)result];
    }

    // The rig with its pipelines warm for the plain programs and every item of the next stream handed to the worker before
    // the worker runs the first: what the look-ahead can see is then the whole stream.
    private void RunQueued(SceneRig rig, ScenePm4 stream)
    {
        var queued = 0;
        rig.Enqueue(stream.ToArray());
        Assert.True(rig.Host.CommandStream.TryEnqueueControlBarrier(() => Volatile.Write(ref queued, 1), () => Volatile.Write(ref queued, -1)));
        Assert.True(Soon(() => Volatile.Read(ref queued) == 1), "The command thread did not queue the whole stream.");
        rig.Drain();
    }

    private static SceneState State(ulong target, uint size = Size) => new SceneState(size, size).ColorTarget(0, target, size, size);

    // A quarter-height strip per draw, so every draw shows in the picture.
    private static SceneVertex[] Strip(int index, float r, float g, float b)
    {
        var top = 1f - (index * 0.25f);
        return SceneDraws.Quad(0.5f, r, g, b, 0.5f, bottom: top - 0.5f, top: top);
    }

    // What the worker waits for first in the stream: a draw's shader library, a dispatch's, or a dispatch's pipeline.
    public enum Held
    {
        DrawLibrary,
        DispatchLibrary,
        DispatchPipeline,
    }

    // Seven draws with a pipeline each, new blend functions, another colour format and a depth target among them, behind a
    // draw or dispatch whose compile is held until everything started ahead has ended.
    private SceneResult? DrawSevenBehindAHeldCompile(Held held, bool ahead)
    {
        const int draws = BlendFunctions + 2;
        using var rig = CreateRig();
        if (rig is null) return null;
        var host = rig.Host;
        Assert.True(host.UsesCommandThread, "The scene needs the command thread.");
        host.AsynchronousGraphics = true;
        host.PipelinesAhead = ahead;
        var first = rig.ColorTarget(Size, Size);
        var second = rig.ColorTarget(Size, Size, bytesPerPixel: 8);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(first), SceneDraws.Quad(0.5f, 0.25f, 0.5f, 0.75f)));
        var before = host.CompilingDrawCounters.Waits;
        _ = host.PipelineCompiler.TakeCounters();
        _ = host.TakePipelinesAheadCounters();

        var started = 0L;
        // The compile of the held one's own pipeline.
        var own = held == Held.DispatchLibrary ? 0 : 1;
        var everythingEnded = false;
        var backgroundHeld = false;
        var left = string.Empty;
        void Hold()
        {
            if (ahead)
            {
                everythingEnded = Soon(() =>
                {
                    started += host.PipelineCompiler.TakeCounters().Started;
                    // As the draws will find them: without a result, not in flight (see Finished).
                    return started >= draws + own && host.PipelineCompiler.DescribeInFlight(0) == $"n={own} ";
                });
                backgroundHeld |= MetalCompileScheduler.Shared.WorkerWaits;
                left += $"[{Thread.CurrentThread.Name}] {host.PipelineCompiler.DescribeInFlight(12)} looks={string.Join(",", Enum.GetValues<PipelineAheadResult>().Take((int)PipelineAheadResult.Count).Select(result => $"{result}:{host.PeekPipelinesAhead(result)}"))}; ";
            }
        }

        host.BeforeLibraryCompile = held == Held.DispatchPipeline ? null : Hold;
        host.WhileComputePipelineBuilds = held == Held.DispatchPipeline ? Hold : null;

        var stream = new ScenePm4();
        if (held == Held.DrawLibrary)
        {
            rig.DrawMesh(stream, State(first), Strip(7, 1, 0, 0), pixelProgram: PaddedColor);
        }
        else
        {
            var buffer = rig.Memory.Allocate(256 * 4, 256);
            rig.Dispatch(stream, ScenePrograms.StoreGlobalId, Descriptors.Buffer(buffer, 4, 256, format: 20), 4);
        }

        for (var function = 0u; function < BlendFunctions; function++)
        {
            var state = State(first);
            state.Context[Cx.CbBlend0Control] = 1u | (function << 5) | (1u << 8) | (1u << 16) | (1u << 30);
            rig.DrawMesh(stream, state, Strip((int)function, 0.5f, 0.25f, 0.125f));
        }

        SceneState Half() => new SceneState(Size, Size).ColorTarget(0, second, Size, Size, format: 12, numberType: 7);
        rig.DrawMesh(stream, Half(), Strip(1, 1, 0, 1));
        rig.DrawMesh(stream, Half().DepthTarget(depth, Size, Size, 3).DepthControl(true, true, CompareFunc.Always), Strip(3, 0, 1, 1));
        RunQueued(rig, stream);
        host.BeforeLibraryCompile = null;
        host.WhileComputePipelineBuilds = null;

        Assert.Empty(rig.Fatals);
        Assert.True(!ahead || everythingEnded, $"{started} compiles were started while the worker waited, in flight after it: {left}");
        // No background compile starts beside them, until the wait is over.
        Assert.Equal(ahead, backgroundHeld);
        Assert.False(MetalCompileScheduler.Shared.WorkerWaits);
        var waits = host.CompilingDrawCounters.Waits - before;
        var (looks, taken, unused, failed) = host.TakePipelinesAheadCounters();
        return new(rig.ReadImage(first, Size, Size), rig.ReadImage(second, Size, Size, 8), waits, looks, taken, unused, failed);
    }

    [Theory]
    [InlineData(Held.DrawLibrary)]
    [InlineData(Held.DispatchLibrary)]
    [InlineData(Held.DispatchPipeline)]
    public void PipelinesQueuedBehindACompileTheWorkerWaitsForAreBuiltMeanwhile(Held held)
    {
        if (DrawSevenBehindAHeldCompile(held, ahead: true) is not { } on || DrawSevenBehindAHeldCompile(held, ahead: false) is not { } off)
        {
            return;
        }

        // The draw with the held library waits for its own pipeline either way; no other does.
        var own = held == Held.DrawLibrary ? 1 : 0;
        Assert.Equal(7 + own, off.Waits);
        Assert.Equal(own, on.Waits);
        Assert.Equal(7, on[PipelineAheadResult.Started]);
        Assert.Equal((7L, 0L, 0L), (on.Taken, on.Unused, on.Failed));
        Assert.All(off.Looks, count => Assert.Equal(0, count));
        Assert.Equal(0, off.Taken);
        Assert.Equal(off.First, on.First);
        Assert.Equal(off.Second, on.Second);
        // The strips really are there: seven draws that did nothing would also compare equal.
        Assert.True(on.First.Chunk(4).Select(pixel => BitConverter.ToUInt32(pixel)).Distinct().Count() >= 4);
        Assert.Contains(on.Second, value => value != 0);
    }

    // A draw further behind than the command thread usually runs ahead (64 items): the queue is deeper while the worker waits.
    [Fact]
    public void ADrawFarBehindACompileTheWorkerWaitsForIsReachedMeanwhile()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.AsynchronousGraphics = true;
        rig.Host.PipelinesAhead = true;
        var target = rig.ColorTarget(Size, Size);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target), SceneDraws.Quad(0.5f, 0, 0, 1)));
        _ = rig.Host.TakePipelinesAheadCounters();
        var reached = false;
        rig.Host.BeforeLibraryCompile = () => reached = Soon(() => rig.Host.PeekPipelinesAhead(PipelineAheadResult.Started) != 0);

        var stream = rig.DrawMesh(new ScenePm4(), State(target), Strip(0, 1, 0, 0), pixelProgram: PaddedColor);
        for (var index = 0; index < 200; index++)
        {
            stream = rig.DrawMesh(stream, State(target), Strip(4, 0, 0, 1));
        }

        var blended = State(target);
        blended.Context[Cx.CbBlend0Control] = 1u | (1u << 16) | (1u << 30);
        // Not RunQueued: the command thread cannot queue all of it before the worker waits.
        rig.Submit(rig.DrawMesh(stream, blended, Strip(6, 0, 1, 0)));
        rig.Host.BeforeLibraryCompile = null;

        Assert.Empty(rig.Fatals);
        Assert.True(reached);
        Assert.Equal(1, rig.Host.TakePipelinesAheadCounters().Taken);
        var image = rig.ReadImage(target, Size, Size);
        Assert.Equal(0x800000FFu, SceneDraws.Pixel(image, Size, 4, 2));
        Assert.Equal(0x80FF0000u, SceneDraws.Pixel(image, Size, 4, 18));
        Assert.Equal(0x8000FF00u, SceneDraws.Pixel(image, Size, 4, 28));
    }

    // A draw or dispatch with a new program behind a draw with another one: its pipeline is started while its own library
    // still compiles, and built once that is done.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APipelineIsStartedAheadWhileItsOwnLibraryStillCompiles(bool dispatch)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.AsynchronousGraphics = true;
        rig.Host.PipelinesAhead = true;
        var target = rig.ColorTarget(Size, Size);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target), SceneDraws.Quad(0.5f, 0, 0, 1)));
        _ = rig.Host.PipelineCompiler.TakeCounters();
        _ = rig.Host.TakePipelinesAheadCounters();
        var held = 0;
        rig.Host.BeforeLibraryCompile = () =>
        {
            if (Soon(() => rig.Host.PeekPipelinesAhead(PipelineAheadResult.Started) == 1))
            {
                Interlocked.Increment(ref held);
            }
        };

        var stream = rig.DrawMesh(new ScenePm4(), State(target), Strip(0, 1, 0, 0), pixelProgram: PaddedColor);
        var buffer = rig.Memory.Allocate(256 * 4, 256);
        RunQueued(rig, dispatch
            ? rig.Dispatch(stream, ScenePrograms.StoreGlobalId, Descriptors.Buffer(buffer, 4, 256, format: 20), 4)
            : rig.DrawMesh(stream, State(target), Strip(4, 0, 1, 0), pixelProgram: TwicePaddedColor));
        rig.Host.BeforeLibraryCompile = null;

        Assert.Empty(rig.Fatals);
        Assert.Equal(2, held);
        var (looks, taken, unused, failed) = rig.Host.TakePipelinesAheadCounters();
        Assert.Equal(1, looks[(int)PipelineAheadResult.Started]);
        Assert.Equal((1L, 0L, 0L), (taken, unused, failed));
        var image = rig.ReadImage(target, Size, Size);
        Assert.Equal(0x800000FFu, SceneDraws.Pixel(image, Size, 4, 2));
        Assert.Equal(dispatch ? 0xFFFF0000u : 0x8000FF00u, SceneDraws.Pixel(image, Size, 4, 18));
        if (dispatch)
        {
            Assert.Equal(Enumerable.Range(0, 256).Select(index => (uint)index ^ 0x5A5Au), rig.Read<uint>(buffer, 256));
        }
    }

    // An end-of-pipe interrupt between two draws holds the resolution of the second until it ran, and nothing runs while the
    // worker waits for the first one's library. The second's program is new too: it is translated and its library and pipeline
    // start during that wait, which the draw then finds, and without looking past the gate not before the wait is over.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ANewProgramBehindAClosedGateIsStartedWhileTheWorkerWaitsInFrontOfIt(bool pastGates)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.AsynchronousGraphics = true;
        host.PipelinesAhead = true;
        host.LooksPastGates = pastGates;
        var target = rig.ColorTarget(Size, Size);
        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target), SceneDraws.Quad(0.5f, 0, 0, 1)));
        _ = host.TakePipelinesAheadCounters();
        var held = 0;
        var during = -1L;
        host.BeforeLibraryCompile = () =>
        {
            if (Interlocked.Increment(ref held) != 1)
            {
                return;
            }

            _ = SpinWait.SpinUntil(() => host.PeekPipelinesAhead(PipelineAheadResult.Started) != 0, pastGates ? Patience : TimeSpan.FromMilliseconds(300));
            during = host.PeekPipelinesAhead(PipelineAheadResult.Started);
        };

        var stream = rig.DrawMesh(new ScenePm4(), State(target), Strip(0, 1, 0, 0), pixelProgram: PaddedColor);
        stream.Packet(0x49, 0x28u | (5u << 8), 1u << 24, 0, 0, 0, 0, 0);
        RunQueued(rig, rig.DrawMesh(stream, State(target), Strip(4, 0, 1, 0), pixelProgram: TwicePaddedColor));
        host.BeforeLibraryCompile = null;

        Assert.Empty(rig.Fatals);
        Assert.Equal(2, held);
        Assert.Equal(pastGates ? 1 : 0, during);
        var (_, taken, unused, failed) = host.TakePipelinesAheadCounters();
        Assert.Equal((pastGates ? 1L : 0L, 0L, 0L), (taken, unused, failed));
        var image = rig.ReadImage(target, Size, Size);
        Assert.Equal(0x800000FFu, SceneDraws.Pixel(image, Size, 4, 2));
        Assert.Equal(0x8000FF00u, SceneDraws.Pixel(image, Size, 4, 18));
    }

    // The scene of the tests below: a first draw with a held library and, behind it, one draw with a new pipeline.
    private byte[] DrawBehindAHeldLibrary(SceneRig rig, ulong target, SceneState behind)
    {
        rig.Host.BeforeLibraryCompile = () =>
        {
            if (rig.Host.PipelinesAhead)
            {
                Soon(() => rig.Host.PeekPipelinesAhead(PipelineAheadResult.Started) != 0);
            }
        };
        var stream = rig.DrawMesh(new ScenePm4(), State(target), Strip(0, 1, 0, 0), pixelProgram: PaddedColor);
        RunQueued(rig, rig.DrawMesh(stream, behind, SceneDraws.Quad(0.25f, 0, 1, 0, left: 0)));
        rig.Host.BeforeLibraryCompile = null;
        Assert.Empty(rig.Fatals);
        var picture = rig.ReadImage(target, Size, Size);
        Assert.Equal(0xFF00FF00u, SceneDraws.Pixel(picture, Size, 24, 24));
        return picture;
    }

    // A pipeline started ahead for other targets than the draw turns out to have (nothing makes one today: the attachment
    // formats follow from the registers, see the next test). The draw makes its own and draws the same picture; the other is
    // dropped unused. With the compiler threads held, it is still unbuilt when the host goes away.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWrongPredictionCostsOneUnusedCompileAndNothingElse(bool heldThroughTeardown)
    {
        using var gate = new ManualResetEventSlim(!heldThroughTeardown);
        byte[] expected;
        using (var rig = CreateRig())
        {
            if (rig is null) return;
            rig.Host.AsynchronousGraphics = true;
            rig.Host.PipelinesAhead = false;
            var target = rig.ColorTarget(Size, Size);
            rig.Submit(rig.DrawMesh(new ScenePm4(), State(target), SceneDraws.Quad(0.5f, 0, 0, 1)));
            expected = DrawBehindAHeldLibrary(rig, target, Blended(target));
        }

        using var ahead = CreateRig();
        if (ahead is null) return;
        var host = ahead.Host;
        host.AsynchronousGraphics = true;
        host.PipelinesAhead = true;
        host.PipelineCompiler.Gate = gate;
        host.MispredictTargets = static rendering => rendering.ColorFormats[0] = SharpEmu.Libs.Gpu.Abstractions.GpuFormat.R16G16B16A16Sfloat;
        var colour = ahead.ColorTarget(Size, Size);
        ahead.Submit(ahead.DrawMesh(new ScenePm4(), State(colour), SceneDraws.Quad(0.5f, 0, 0, 1)));
        _ = host.TakePipelinesAheadCounters();

        Assert.Equal(expected, DrawBehindAHeldLibrary(ahead, colour, Blended(colour)));
        Assert.Equal(1, host.PeekPipelinesAhead(PipelineAheadResult.Started));
        if (heldThroughTeardown)
        {
            Assert.Equal(1, host.PipelineCompiler.InFlight);
            var disposing = Stopwatch.StartNew();
            host.Dispose();
            Assert.True(disposing.Elapsed < Patience, $"Teardown took {disposing.Elapsed.TotalSeconds:F1} s.");
            Assert.Equal(0, host.PipelineCompiler.InFlight);
            return;
        }

        Assert.True(Soon(() => host.PipelineCompiler.DropAbandoned(long.MaxValue) == 1));
        var (_, taken, unused, failed) = host.TakePipelinesAheadCounters();
        Assert.Equal((0L, 1L, 0L), (taken, unused, failed));

        static SceneState Blended(ulong address)
        {
            var state = State(address);
            state.Context[Cx.CbBlend0Control] = 1u | (1u << 16) | (1u << 30);
            return state;
        }
    }

    // The depth texture a draw finds is the one its registers name, format included: with a texture that has a stencil plane
    // in the cache, registers without one get another texture (MetalImageCache.HasSameBacking), so the pipeline started
    // ahead from the registers alone is the one the draw takes.
    [Theory]
    [InlineData(3u, true)]
    [InlineData(3u, false)]
    [InlineData(1u, true)]
    [InlineData(1u, false)]
    public void ADepthTargetThatGainsOrLosesItsStencilPlaneIsPredictedFromTheRegisters(uint zFormat, bool losesStencil)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.AsynchronousGraphics = true;
        rig.Host.PipelinesAhead = true;
        var target = rig.ColorTarget(Size, Size);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        var stencil = rig.Memory.Allocate(0x100000, 0x10000);
        SceneState Depth(bool withStencil) => State(target).DepthTarget(depth, Size, Size, zFormat, withStencil ? stencil : 0);
        rig.Submit(rig.DrawMesh(new ScenePm4(), Depth(losesStencil).DepthControl(true, true, CompareFunc.Always), SceneDraws.Quad(0.5f, 0, 0, 1)));
        _ = rig.Host.TakePipelinesAheadCounters();

        DrawBehindAHeldLibrary(rig, target, Depth(!losesStencil).DepthControl(true, true, CompareFunc.Less));

        var (looks, taken, unused, failed) = rig.Host.TakePipelinesAheadCounters();
        Assert.Equal(1, looks[(int)PipelineAheadResult.Started]);
        Assert.Equal((1L, 0L, 0L), (taken, unused, failed));
    }

    // One-sample colour over two-sample depth, alone or beside a two-sample id target (a checkerboard G-buffer), drawn through
    // temporaries or against the depth stand-in: the sample counts the draw is recorded with follow from the registers too.
    [Theory]
    [InlineData(false, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void APassWhoseTargetsDifferInSamplesIsPredictedFromTheRegisters(bool idTarget, bool temporaries)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.AsynchronousGraphics = true;
        rig.Host.PipelinesAhead = true;
        rig.Host.MixedColorTemporaries = temporaries;
        var target = rig.ColorTarget(Size, Size);
        var ids = rig.Memory.Allocate(0x40000, 0x10000);
        var depth = rig.Memory.Allocate(0x100000, 0x10000);
        SceneState Pass(CompareFunc compare)
        {
            var state = State(target).DepthTarget(depth, Size, Size, zFormat: 3).DepthControl(true, true, compare);
            state.Context[Cx.DbZInfo] |= 1u << 2;
            state.Context[Cx.PaScAaConfig] = 1u | (1u << 4);
            if (idTarget)
            {
                state.ColorTarget(7, ids, Size, Size, format: 4, numberType: 4, tileMode: 27, samplesLog2: 1);
                state.Context[Cx.CbTargetMask] = 0xF000_000F;
                state.Context[Cx.VgtDrawPayloadCntl] = 1;
                state.Context[Cx.PaClObjPrimIdCntl] = 0;
            }

            return state;
        }

        rig.Submit(rig.DrawMesh(new ScenePm4(), State(target), SceneDraws.Quad(0.5f, 0, 0, 1)));
        _ = rig.Host.TakePipelinesAheadCounters();
        _ = rig.Host.TakeMixedColorPasses();
        _ = rig.Host.TakeMixedDepthPasses();

        DrawBehindAHeldLibrary(rig, target, Pass(CompareFunc.Always));

        var (looks, taken, unused, failed) = rig.Host.TakePipelinesAheadCounters();
        Assert.Equal((1L, 0L), (looks[(int)PipelineAheadResult.Started], looks[(int)PipelineAheadResult.Targets]));
        Assert.Equal((1L, 0L, 0L), (taken, unused, failed));
        // The draw was recorded the way the case names.
        Assert.Equal(temporaries || idTarget, rig.Host.TakeMixedColorPasses() != 0);
        Assert.Equal(!temporaries && !idTarget, rig.Host.TakeMixedDepthPasses() != 0);
    }
}
