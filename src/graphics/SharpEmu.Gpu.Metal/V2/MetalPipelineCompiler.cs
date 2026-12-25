// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Pipeline states built off the command-stream thread.
///
/// The driver turns a function into a GPU binary when a pipeline state is created,
/// and it does that on whichever thread asks. Asking from the GPU worker made the
/// guest's dispatch packet wait for it: measured on Demon's Souls' load phase,
/// DISPATCH_DIRECT was ninety-five per cent of the worker's packet time at eighty-
/// eight to four hundred and ninety-seven milliseconds each.
///
/// A request now starts a compile on the compiler's own threads and the caller is told
/// the pipeline is not ready: a dispatch suspends its packet and the command stream serves
/// its other queues, a draw that may be left out is left out (RenderExecutor), and the
/// compile's completion wakes the stream. Two requests for the same key share one compile;
/// a compute key is its program id and a graphics key its GraphicsPipelineKey, which never
/// compare equal. The threads are the compiler's own rather than the .NET pool's: a burst
/// queues hundreds of compiles, and a pool thread parked on each would starve the pool.
/// </summary>
internal sealed partial class MetalPipelineCompiler : IDisposable
{
    /// <summary>The states one compile made: the pipeline, a rectangle list's per index type,
    /// and the vertex layout report.</summary>
    internal sealed class Result(
        nint state, nint[]? rectangleStates = null, string? vertexLayout = null, Action<nint>? release = null)
    {
        public nint State { get; } = state;

        // The first is State itself.
        public nint[]? RectangleStates { get; } = rectangleStates;

        public string? VertexLayout { get; } = vertexLayout;

        // A result nobody took, at teardown or abandoned: every state it holds goes, through
        // the host's release when it has one (a state shared by pipeline entries is counted).
        public void Release()
        {
            if (State != 0)
            {
                ReleaseOne(State);
            }

            for (var index = 1; index < (RectangleStates?.Length ?? 0); index++)
            {
                if (RectangleStates![index] != 0)
                {
                    ReleaseOne(RectangleStates[index]);
                }
            }
        }

        private void ReleaseOne(nint handle)
        {
            if (release is not null)
            {
                release(handle);
            }
            else
            {
                MetalNative.SendVoid(handle, SelRelease);
            }
        }
    }

    internal sealed class Pending(Func<Result> build)
    {
        public readonly Func<Result> Build = build;
        public readonly TaskCompletionSource<Result> Done = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public long StartedTicks;
        public long CompileTicks;

        // What the compile builds, for a stalled queue's report (DescribeInFlight).
        public string? Label;
        public long FinishedTicks;

        // Set by whichever thread builds it: a compiler thread, or a caller that cannot wait
        // behind the queue (TryWait).
        public int Claimed;

        // Started for a draw still in the queue (StartAhead); behind every compile a draw or dispatch asked for itself.
        public bool Ahead;

        // Set once its draw asked for it after all (Promote).
        public int Asked;

        // The last queue item expecting an ahead compile: its result is kept until that one ran. The worker's alone.
        public long ExpectedAt;

        public Task<Result> Work => Done.Task;
    }

    private static readonly nint SelRelease = MetalNative.Selector("release");

    // SHARPEMU_METAL_SLOW_COMPILE_MS (default 20000): a pipeline build at least this long is logged with its label.
    private static readonly double SlowCompileMilliseconds =
        double.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_SLOW_COMPILE_MS"), out var slow) && slow > 0 ? slow : 20000;

    private readonly ConcurrentDictionary<object, Pending> _pending = new();
    private readonly BlockingCollection<Pending> _queue = new(new CompileQueue());
    private readonly MetalCompileThread[] _threads;
    private readonly Action _onCompleted;
    private int _running;
    private long _started;
    private long _finished;
    private long _compileTicks;
    private long _deduped;
    private long _abandoned;
    private volatile bool _disposed;

    public MetalPipelineCompiler(Action onCompleted, int parallelism)
    {
        _onCompleted = onCompleted;
        _threads = new MetalCompileThread[Math.Max(1, parallelism)];
        for (var index = 0; index < _threads.Length; index++)
        {
            // A suspended packet or a waiting draw needs these: below the worker, above the background prewarm.
            _threads[index] = MetalCompileThread.Start(
                $"SharpEmu Metal v2 pipeline compile {index}", SharpEmu.HLE.Host.HostThreadQos.UserInitiated, Run);
        }
    }

    /// <summary>Held by tests to keep compiles in flight; null runs them at once.</summary>
    internal ManualResetEventSlim? Gate { get; set; }

    /// <summary>The compiles still unfinished, oldest first, with how long since each was
    /// queued: what a queue suspended on a pipeline is waiting behind.</summary>
    public string DescribeInFlight(int max = 4)
    {
        var now = Stopwatch.GetTimestamp();
        var waiting = _pending
            .Where(pair => !pair.Value.Work.IsCompleted)
            .OrderBy(pair => pair.Value.StartedTicks)
            .ToList();
        var shown = waiting.Take(max).Select(pair =>
            $"{pair.Value.Label ?? pair.Key.ToString()} queued_ms={(now - pair.Value.StartedTicks) * 1000.0 / Stopwatch.Frequency:F0}" +
            (pair.Value.CompileTicks == 0 && Volatile.Read(ref pair.Value.Claimed) != 0 ? " building" : string.Empty));
        return $"n={waiting.Count} " + string.Join("; ", shown);
    }

    /// <summary>How long the oldest unfinished compile has been queued, in milliseconds (0 when none).</summary>
    public double OldestInFlightMilliseconds()
    {
        var now = Stopwatch.GetTimestamp();
        var oldest = 0L;
        foreach (var pair in _pending)
        {
            if (!pair.Value.Work.IsCompleted && (oldest == 0 || pair.Value.StartedTicks < oldest))
            {
                oldest = pair.Value.StartedTicks;
            }
        }

        return oldest == 0 ? 0 : (now - oldest) * 1000.0 / Stopwatch.Frequency;
    }

    /// <summary>How many compiles have been started, finished, and shared.</summary>
    public (long Started, long Finished, long Deduped, double Milliseconds) TakeCounters() =>
        (Interlocked.Exchange(ref _started, 0), Interlocked.Exchange(ref _finished, 0),
            Interlocked.Exchange(ref _deduped, 0),
            Interlocked.Exchange(ref _compileTicks, 0) * 1000.0 / Stopwatch.Frequency);

    /// <summary>
    /// Compiles queued or running right now: these read their modules' functions, so the
    /// shader cache bound releases no module while there are any. A finished one nobody has
    /// taken yet holds only its states and is not counted.
    /// </summary>
    public int InFlight => Volatile.Read(ref _running);

    /// <summary>Finished compiles whose result nobody took before it was dropped.</summary>
    public long Abandoned => Interlocked.Read(ref _abandoned);

    /// <summary>
    /// The finished pipeline states for this key, or null while they are still being built.
    /// <paramref name="build"/> runs on a compiler thread and must be safe to call from any
    /// thread; creating a pipeline state from a device and a function is. A compile finished
    /// out of order with the requests waits here for its own key, so the order in which
    /// compiles end does not matter.
    /// </summary>
    public bool TryTake(object key, Func<Result> build, out Result? result) => TryTake(key, build, out result, null);

    public bool TryTake(object key, Func<Result> build, out Result? result, string? label)
    {
        result = null;
        if (_disposed)
        {
            result = build();
            return true;
        }

        if (_pending.TryGetValue(key, out var pending))
        {
            if (!pending.Work.IsCompleted)
            {
                Interlocked.Increment(ref _deduped);
                Promote(pending);
                return false;
            }

            // Dropped as abandoned between the look-up and here, or failed ahead of its draw: it is started again.
            if (!DropFailedAhead(key, pending) && TryTakeFinished(key, pending, out result))
            {
                return true;
            }
        }

        if (!_unwanted.IsEmpty)
        {
            _unwanted.TryRemove(key, out _);
        }

        var started = new Pending(build) { StartedTicks = Stopwatch.GetTimestamp(), Label = label };
        if (!_pending.TryAdd(key, started))
        {
            return false;
        }

        Interlocked.Increment(ref _started);
        Interlocked.Increment(ref _running);
        _queue.Add(started);
        return false;
    }

    /// <summary>
    /// Starts the compile for this key unless one is already pending (queued, running, or
    /// finished and not taken yet), and never takes a result: the next TryTake for the key
    /// finds it. Any thread. False after disposal, when nothing is started.
    /// </summary>
    public bool Start(object key, Func<Result> build, string? label)
    {
        if (_disposed)
        {
            return false;
        }

        var started = new Pending(build) { StartedTicks = Stopwatch.GetTimestamp(), Label = label };
        if (!_pending.TryAdd(key, started))
        {
            Interlocked.Increment(ref _deduped);
            return true;
        }

        Interlocked.Increment(ref _started);
        Interlocked.Increment(ref _running);
        try
        {
            _queue.Add(started);
        }
        catch (Exception exception) when (exception is InvalidOperationException or ObjectDisposedException)
        {
            // Disposed meanwhile (teardown): nothing is started, and nobody asks for it again.
            _pending.TryRemove(new KeyValuePair<object, Pending>(key, started));
            Interlocked.Decrement(ref _running);
            return false;
        }

        return true;
    }

    /// <summary>
    /// The result of a compile already started for this key, for a request that may not be
    /// left out: built here and now when no compiler thread has started it (it would otherwise
    /// wait behind the whole queue), waited for when one has. False when there is none.
    /// </summary>
    public bool TryWait(object key, out Result? result)
    {
        result = null;
        if (!_pending.TryGetValue(key, out var pending))
        {
            return false;
        }

        if (Interlocked.CompareExchange(ref pending.Claimed, 1, 0) == 0)
        {
            Build(pending);
        }
        else
        {
            ((IAsyncResult)pending.Work).AsyncWaitHandle.WaitOne();
        }

        // One that failed ahead of its draw: the draw's own build reports why.
        return !DropFailedAhead(key, pending) && TryTakeFinished(key, pending, out result);
    }

    /// <summary>
    /// Completes when the compile started for this key has finished, or null when none is in flight. It never
    /// faults: the caller asks TryTake again, which reports a failed compile the way it always does (a dispatch
    /// that waits on an abandoned speculative compile then starts its own instead of throwing here).
    /// </summary>
    public bool BuildNowIfQueued(object key)
    {
        // A held Gate keeps every compile in flight, this one too: the caller waits for the compile threads as it did.
        if (Gate is { IsSet: false } ||
            !_pending.TryGetValue(key, out var pending) || Interlocked.CompareExchange(ref pending.Claimed, 1, 0) != 0)
        {
            return false;
        }

        Interlocked.Increment(ref _builtNow);
        // The caller is the stream's worker, which cannot report while it builds: the watch names a long build as it runs.
        using var watch = MetalCompileWatch.Begin($"the stream is building {pending.Label ?? "a pipeline"} itself");
        Build(pending);
        return true;
    }

    /// <summary>Compiles a waiting caller took from the queue and built itself (BuildNowIfQueued).</summary>
    public long BuiltNow => Interlocked.Read(ref _builtNow);

    private long _builtNow;

    public Task? Completion(object key) =>
        _pending.TryGetValue(key, out var pending)
            ? pending.Work.ContinueWith(static _ => { }, CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default)
            : null;

    /// <summary>
    /// Blocks until the compile started for this key is done, leaving its result for TryTake: built here and now
    /// when no compiler thread has started it, waited for when one has. Nothing to wait for when there is none.
    /// The pipeline cache waits here outside its lock and then asks again (IShaderPipelineHost.WaitForGraphicsPipeline).
    /// </summary>
    public void WaitFor(object key)
    {
        if (!_pending.TryGetValue(key, out var pending))
        {
            return;
        }

        if (Interlocked.CompareExchange(ref pending.Claimed, 1, 0) == 0)
        {
            Build(pending);
            return;
        }

        ((IAsyncResult)pending.Work).AsyncWaitHandle.WaitOne();
    }

    // The finished result, if this caller removed it: one dropped as abandoned meanwhile was
    // released and is not handed out.
    private bool TryTakeFinished(object key, Pending pending, out Result? result)
    {
        result = null;
        if (!_pending.TryRemove(new KeyValuePair<object, Pending>(key, pending)))
        {
            return false;
        }

        Interlocked.Increment(ref _finished);
        Interlocked.Add(ref _compileTicks, pending.CompileTicks);
        if (pending.Ahead)
        {
            _aheadTaken++;
        }

        // A failed compile is reported by the caller, which knows the shader.
        result = pending.Work.GetAwaiter().GetResult();
        return true;
    }

    /// <summary>
    /// Drops the results finished before <paramref name="finishedBefore"/> that nobody took:
    /// a draw left out while it compiled and never drawn again (its key changed) would keep
    /// them for ever. A later request for the key compiles again, a cache hit in the driver.
    /// A compile started ahead of its draw is kept until the last queue item expecting it has run:
    /// <paramref name="item"/> is the one running now.
    /// </summary>
    public int DropAbandoned(long finishedBefore, long item = long.MaxValue)
    {
        var dropped = 0;
        foreach (var (key, pending) in _pending)
        {
            if (!pending.Work.IsCompleted || Volatile.Read(ref pending.FinishedTicks) > finishedBefore ||
                (pending.Ahead && pending.ExpectedAt >= item) ||
                !_pending.TryRemove(new KeyValuePair<object, Pending>(key, pending)))
            {
                continue;
            }

            if (pending.Work.IsCompletedSuccessfully)
            {
                pending.Work.Result.Release();
            }
            else
            {
                // Nobody asked for it: its failure is nobody's.
                _ = pending.Work.Exception;
            }

            if (pending.Ahead)
            {
                NoteUnused(key);
            }

            dropped++;
        }

        Interlocked.Add(ref _abandoned, dropped);
        return dropped;
    }

    private void Run()
    {
        foreach (var pending in _queue.GetConsumingEnumerable())
        {
            Gate?.Wait();
            // A caller that took it to build itself (TryWait) has it.
            if (Interlocked.CompareExchange(ref pending.Claimed, 1, 0) == 0)
            {
                Build(pending);
            }
        }
    }

    private void Build(Pending pending)
    {
        Result? result = null;
        Exception? failure = null;
        var compileStarted = Stopwatch.GetTimestamp();
        try
        {
            // Teardown: a compile nobody started is not started.
            if (!_disposed)
            {
                // A compiler thread has no autorelease pool, and building a pipeline
                // autoreleases strings and descriptors: the build frees its own. The states
                // it returns are owned (new*), not autoreleased, so they outlive the pool.
                using (MetalAutoreleasePool.Enter())
                {
                    result = pending.Build();
                }
            }
        }
        catch (Exception exception)
        {
            failure = exception;
        }

        pending.CompileTicks = Stopwatch.GetTimestamp() - compileStarted;
        // A compile long enough to hold a frame back names itself: which shader the stream waited behind.
        var compileMs = pending.CompileTicks * 1000.0 / Stopwatch.Frequency;
        if (compileMs >= SlowCompileMilliseconds)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][SLOW-COMPILE] {pending.Label ?? "pipeline"} build_ms={compileMs:F0} " +
                $"queued_ms={(compileStarted - pending.StartedTicks) * 1000.0 / Stopwatch.Frequency:F0} " +
                $"thread={Thread.CurrentThread.Name ?? Environment.CurrentManagedThreadId.ToString()}");
        }
        Volatile.Write(ref pending.FinishedTicks, Stopwatch.GetTimestamp());
        Interlocked.Decrement(ref _running);
        if (failure is null)
        {
            pending.Done.SetResult(result ?? new Result(0));
        }
        else
        {
            pending.Done.SetException(failure);
        }

        // The command stream may be parked on this pipeline; wake it.
        try
        {
            _onCompleted();
        }
        catch
        {
            // Waking is best effort: the blocked-retry fallback still runs.
        }
    }

    public void Dispose() => _ = Stop();

    private bool _ended = true;

    /// <summary>
    /// Compiles already in the driver finish; queued ones are skipped; then every result nobody took is released,
    /// before the device and the functions go. Returns whether every compile thread ended: one that did not still
    /// reads the functions it compiles, so the owner keeps them (and this keeps the results). A second call
    /// returns the first one's answer.
    /// </summary>
    public bool Stop()
    {
        if (_disposed)
        {
            return _ended;
        }

        _disposed = true;
        _queue.CompleteAdding();
        _needed.CompleteAdding();
        Gate?.Set();
        // Bounded: a compile the driver never returns is reported and left, with what it may still touch.
        var ended = true;
        foreach (var thread in _threads)
        {
            ended &= thread.JoinOrReport(TimeSpan.FromSeconds(30));
        }

        ended &= _neededThread?.JoinOrReport(TimeSpan.FromSeconds(30)) ?? true;
        _ended = ended;
        if (!ended)
        {
            return false;
        }

        foreach (var pending in _pending.Values)
        {
            if (pending.Work.IsCompletedSuccessfully)
            {
                pending.Work.Result.Release();
            }
        }

        _pending.Clear();
        _queue.Dispose();
        _needed.Dispose();
        return true;
    }
}
