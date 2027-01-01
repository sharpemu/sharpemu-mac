// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// While the GPU worker waits for a shader library or a pipeline, it starts the pipeline compiles of the draws and
/// dispatches behind the one it is in. A pipeline's compile otherwise starts when the worker reaches its draw or dispatch, which then waits for all of it:
/// the first visit to a place in Demon's Souls built 390 to 570 pipelines one after another that way, about 70 s of
/// waiting with the driver's compiler service nearly idle.
///
/// The worker looks over what the command thread queued (DeferredCommandThread.VisitQueuedWork) and, for each draw and
/// dispatch whose programs are resolved, derives the pipeline key as it will itself (RenderExecutor.StartPipelineAhead,
/// StartComputePipelineAhead) and hands a pipeline neither built nor compiling to the compiler threads. It looks again every millisecond while the wait lasts,
/// since programs keep resolving meanwhile. The draw finds the compile by its own key; a wrong prediction is a compile
/// nobody takes, made once. The compile the worker waits for runs on a thread of its own, which the worker used to be
/// (MetalPipelineCompiler.StartNow), so the wait itself is not longer.
///
/// Most of the queue is not resolved at that moment: a label or a fill between two passes holds the resolution of every
/// draw behind it, and does not run while the worker waits. The resolving thread goes on past it for the length of the wait,
/// so the programs new to those draws are translated and compile too (ParallelProgramPrefetch.PastGates).
///
/// Nothing runs unless the worker is about to wait: once everything is compiled this costs nothing.
/// SHARPEMU_METAL_V2_PIPELINES_AHEAD=0 waits without looking ahead, as before.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private static readonly bool PipelinesAheadDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_PIPELINES_AHEAD") != "0";

    // How long one look may take before the worker serves its store requests again, and sleeps between two looks.
    private const int LookAheadMilliseconds = 1;

    /// <summary>Whether the worker starts queued draws' pipelines while it waits for a compile; tests set it.</summary>
    internal bool PipelinesAhead { get; set; } = PipelinesAheadDefault;

    /// <summary>Whether the resolver goes on past a closed gate during such a wait; tests set it, once the host has a stream.</summary>
    internal bool LooksPastGates
    {
        set
        {
            if (_translation?.Prefetch is { } prefetch)
            {
                prefetch.PastGates = value;
            }
        }
    }

    // The worker is inside an item of the command thread's queue and its draws' pipelines compile on the compiler threads.
    private bool LooksAhead =>
        PipelinesAhead && WaitsForGraphicsPipelines && _commandThread is { CanVisitQueuedWork: true };

    // All of these are the worker's alone.
    private readonly long[] _aheadResults = new long[(int)PipelineAheadResult.Count];
    private long _aheadLookTicks;
    private long _pipelineWaitTicks;
    private readonly PipelineWaitSplit _pipelineWaitsBy = new();
    private Task? _aheadAwaited;
    private long _aheadDeadline;
    private bool _aheadCutShort;
    private SharpEmu.Libs.Gpu.GpuCommands.DeferredCommandThread.QueuedWorkVisitor? _visitAhead;
    private Func<bool>? _stopLookingAhead;

    // One look over the queued draws. True when it ran out of time before it had asked for every draw.
    private bool LookAhead(Task awaited)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        _aheadAwaited = awaited;
        _aheadDeadline = started + (LookAheadMilliseconds * System.Diagnostics.Stopwatch.Frequency / 1000);
        _aheadCutShort = false;
        _commandThread!.VisitQueuedWork(_visitAhead ??= VisitAhead, _stopLookingAhead ??= StopLookingAhead);
        _aheadAwaited = null;
        _aheadLookTicks += System.Diagnostics.Stopwatch.GetTimestamp() - started;
        return _aheadCutShort;
    }

    private bool StopLookingAhead()
    {
        // What the worker waits for is done: the rest is looked at in the next wait, if there is one.
        if (_aheadAwaited!.IsCompleted)
        {
            return true;
        }

        return _aheadCutShort = System.Diagnostics.Stopwatch.GetTimestamp() >= _aheadDeadline;
    }

    private bool VisitAhead(AgcExports.DeferredWork work, int distance)
    {
        var result = _translation!.StartPipelineAhead(work, distance);
        _aheadResults[(int)result]++;
        return result != PipelineAheadResult.Unresolved;
    }

    // Around every wait that looks ahead: the command thread runs further ahead meanwhile, so there is more to look over,
    // and no background compile starts beside the ones the worker and the draws behind wait for.
    private void BeginLookingAhead()
    {
        _commandThread!.BeginDeepQueue();
        MetalCompileScheduler.Shared.WorkerWaitStarted();
        _translation!.Prefetch?.BeginLookingPastGates();
    }

    private void EndLookingAhead()
    {
        _translation!.Prefetch?.EndLookingPastGates();
        MetalCompileScheduler.Shared.WorkerWaitDone();
        _commandThread!.EndDeepQueue();
    }

    // Waits for the compile, looking ahead meanwhile. LooksAhead holds.
    private void WaitLookingAhead(Task compiling)
    {
        var done = ((IAsyncResult)compiling).AsyncWaitHandle;
        BeginLookingAhead();
        try
        {
            bool more;
            do
            {
                more = LookAhead(compiling);
            }
            while (!done.WaitOne(more ? 0 : LookAheadMilliseconds));
        }
        finally
        {
            EndLookingAhead();
        }
    }

    /// <summary>
    /// A dispatch of the command thread's queue cannot suspend (SupportsPipelineSuspend): the worker waits for its pipeline
    /// here. Looking ahead, it does not leave the compile behind the ones started ahead.
    /// </summary>
    public void WaitForComputePipeline(ShaderProgram program, Task completion)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var asked = Compiler.StartedTicksOf(program.Id);
        if (LooksAhead)
        {
            _ = Compiler.StartNow(program.Id);
            WaitLookingAhead(completion);
        }
        else
        {
            // On the window's thread the window keeps reading its messages meanwhile.
            HostWindowPump.Wait(completion);
        }

        NotePipelineWait("compute", program, default, started, asked);
        SharpEmu.HLE.Diagnostics.FrameTrace.Wait(SharpEmu.HLE.Diagnostics.FrameTraceWait.Pipeline, SharpEmu.HLE.Diagnostics.FrameTrace.On ? started : 0);
    }

    public PipelineAheadResult? KnownGraphicsPipeline(GraphicsPipelineKey key, int distance) => KnownPipeline(key, distance);

    public PipelineAheadResult? KnownComputePipeline(ShaderProgram program, int distance) => KnownPipeline(program.Id, distance);

    private PipelineAheadResult? KnownPipeline(object key, int distance) =>
        Compiler.Expects(key, _replayItemSequence + distance) ? PipelineAheadResult.Compiling
        : Compiler.IsUnwanted(key) ? PipelineAheadResult.Unwanted : null;

    /// <summary>Changes the targets a pipeline is started ahead for, so tests have a wrong prediction.</summary>
    internal Action<PipelineRenderingState>? MispredictTargets { get; set; }

    /// <summary>
    /// The compile TryCreateGraphicsPipeline would start for this description, for the draw <paramref name="distance"/>
    /// items behind the one running now. Speculative: what fails here is dropped and compiled again for its draw, which
    /// reports it (MetalPipelineCompiler.DropFailedAhead). GPU worker.
    /// </summary>
    public bool StartGraphicsPipelineAhead(GraphicsPipelineDescription description, int distance)
    {
        RequireDrawableDescription(description);
        MispredictTargets?.Invoke(description.Rendering);
        return Compiler.StartAhead(
            GraphicsCompileKey(description),
            () => GpuFatal.Speculatively(() => BuildGraphicsPipelineStates(description, onWorker: false)),
            $"ahead vs=0x{description.VertexStage.Hash:X16}",
            _replayItemSequence + distance,
            LibrariesCompiling(description));
    }

    /// <summary>
    /// The same for a dispatch. TryStartComputePipeline starts from a ResolvedDispatch, which nothing makes ahead of a
    /// dispatch the command thread leaves whole to the worker, as it does on this host (CommandStreamTranslation, PendingDispatch).
    /// </summary>
    public bool StartComputePipelineAhead(ComputePipelineDescription description, int distance)
    {
        if (SynchronousPipelines)
        {
            return false;
        }

        var hash = description.Stage.Hash;
        var build = ComputePipelineBuild(description.Program, hash);
        return Compiler.StartAhead(
            description.Program.Id,
            () => GpuFatal.Speculatively(build),
            $"ahead cs=0x{hash:X16}",
            _replayItemSequence + distance,
            LibraryCompiling(description.Program));
    }

    // The library compiles a pipeline build of this description still has to wait for; null when there are none. A module
    // whose compile waits to be asked for (DeferLibraryCompiles) is not one: the build starts it.
    private Task? LibrariesCompiling(GraphicsPipelineDescription description)
    {
        var vertex = LibraryCompiling(description.VertexProgram);
        var pixel = description.PixelStage is not null ? LibraryCompiling(description.PixelProgram) : null;
        return vertex is null ? pixel : pixel is null ? vertex : Task.WhenAll(vertex, pixel);
    }

    private Task? LibraryCompiling(ShaderProgram program) =>
        CompilingModule(program) is { Deferred: false } module ? module.Compiling : null;

    // Pipeline states being built, by what makes them equal (_states). Compiles that differ only in state Metal sets at
    // encode time build the same one; built one after another the second found the first's, and side by side it waits for it.
    private readonly Dictionary<MetalPipelineStateKey, ManualResetEventSlim> _statesBuilding = new();

    // The finished state of this key, or 0 when the caller has to build it and then calls EndStateBuild. Any thread that
    // builds pipelines; none builds a second state while it holds the first.
    private nint AcquireStateOrBeginBuild(MetalPipelineStateKey key)
    {
        while (true)
        {
            ManualResetEventSlim? building;
            lock (_statesBuilding)
            {
                if (_states.TryAcquire(key, out var shared, out _))
                {
                    return shared;
                }

                if (!_statesBuilding.TryGetValue(key, out building))
                {
                    _statesBuilding.Add(key, new ManualResetEventSlim(false));
                    return 0;
                }
            }

            building.Wait();
        }
    }

    private void EndStateBuild(MetalPipelineStateKey key)
    {
        lock (_statesBuilding)
        {
            if (_statesBuilding.Remove(key, out var building))
            {
                building.Set();
            }
        }
    }

    // One wait of the worker for a pipeline: a dispatch's, or a draw's with the reason it was not left out.
    private void NotePipelineWait(string cause, in ShaderProgram first, in ShaderProgram second, long started, long asked)
    {
        var ticks = System.Diagnostics.Stopwatch.GetTimestamp() - started;
        _pipelineWaitTicks += ticks;
        _pipelineWaitsBy.Add(
            cause, ticks, asked == 0 ? 0 : started - asked,
            first.IsValid ? LookupModule(first).Hash : 0, second.IsValid ? LookupModule(second).Hash : 0);
    }

    private double TakePipelineWaitMilliseconds()
    {
        var milliseconds = _pipelineWaitTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _pipelineWaitTicks = 0;
        return milliseconds;
    }

    /// <summary>What the looks came to since the last take, without taking it; tests read it from any thread.</summary>
    internal long PeekPipelinesAhead(PipelineAheadResult result) => Volatile.Read(ref _aheadResults[(int)result]);

    /// <summary>What the looks came to and the pipelines started since the last call; tests read it.</summary>
    internal (long[] Results, long Taken, long Unused, long Failed) TakePipelinesAheadCounters()
    {
        var results = (long[])_aheadResults.Clone();
        Array.Clear(_aheadResults);
        var (taken, unused, failed) = _compiler?.TakeAheadCounters() ?? default;
        return (results, taken, unused, failed);
    }

    private string FormatPipelinesAheadCounters()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var (results, taken, unused, failed) = TakePipelinesAheadCounters();
        long Of(PipelineAheadResult result) => results[(int)result];
        var scanned = results.Sum() - Of(PipelineAheadResult.Unresolved);
        var milliseconds = _aheadLookTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _aheadLookTicks = 0;
        return $"scanned={scanned} started={Of(PipelineAheadResult.Started)} taken={taken} unused={unused} failed={failed} " +
            $"built={Of(PipelineAheadResult.Built)} compiling={Of(PipelineAheadResult.Compiling)} " +
            $"skipped=(unresolved_looks={Of(PipelineAheadResult.Unresolved)} repeat={Of(PipelineAheadResult.Repeat)} " +
            $"no_programs={Of(PipelineAheadResult.NoPrograms)} inputs={Of(PipelineAheadResult.Inputs)} kind={Of(PipelineAheadResult.Kind)} " +
            $"targets={Of(PipelineAheadResult.Targets)} unwanted={Of(PipelineAheadResult.Unwanted)} refused={Of(PipelineAheadResult.Refused)}) " +
            $"look_ms={milliseconds.ToString("F1", culture)}";
    }
}
