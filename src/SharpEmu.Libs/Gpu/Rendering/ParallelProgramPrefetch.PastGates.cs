// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using WorkerScratch = SharpEmu.ShaderCompiler.WorkerScratch;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Looking past closed gates while the GPU worker waits for a compile. A job behind a label, a fill or a host call does
/// not resolve before that item ran, and while the worker waits for a shader library or a pipeline no item runs: the
/// resolving thread slept through the wait, and the programs new to the draws behind the gate were translated and compiled
/// one wait later each. Walking into a new area of an open-world title, a frame of ~6000 items met two or three such
/// programs one after another, and 42 of 58 seconds went into those waits with the compiler nearly idle.
///
/// So the resolving thread goes on past its gate for as long as the wait lasts, only to have the programs made: resolving a
/// job translates a program not met before and starts its library (IShaderPipelineHost.CreateShaderModule), and the worker's
/// look over the queue starts the pipeline from what the job is expected to resolve to (Job.Expected). That is all it is
/// for. The job stays queued, resolves again once its gate opens, and only that resolution can be taken, so an expectation
/// that turns out wrong costs a compile and never another picture. A read that an item still queued ahead of the job will
/// change gives the look up (DeferredCommandThread.NamedStoreHolds); what a dispatch in front will store is not known, as
/// for the look-ahead over dispatches (SubmitDrawAhead).
///
/// The item that holds the gate runs only once such a look is over, as it always ran beside no resolution of the draws
/// after it; so does host work that pauses the resolver.
/// SHARPEMU_PREFETCH_PAST_GATES=0 sleeps at the gate through the wait, as before.
/// </summary>
public sealed partial class ParallelProgramPrefetch
{
    private static readonly bool LooksPastGatesDefault = Environment.GetEnvironmentVariable("SHARPEMU_PREFETCH_PAST_GATES") != "0";

    /// <summary>Whether the resolver looks past closed gates during such a wait; tests set it on one instance.</summary>
    public bool PastGates { get; set; } = LooksPastGatesDefault;

    // The worker waits for a compile now.
    private volatile bool _looksPastGates;

    // Looks running now, over the shards; written under _lock.
    private int _looksRunning;

    [ThreadStatic]
    private static bool _lookingPastGate;

    /// <summary>
    /// This thread resolves a job past its closed gate: nothing it reads may be bytes that an item still queued ahead of
    /// that job (<see cref="ResolvingJob"/>) will change.
    /// </summary>
    public static bool LookingPastGate => _lookingPastGate;

    private long _pastGateFound, _pastGateAbandoned, _pastGateStarted, _pastGateTicks, _pastGateWaitTicks;

    /// <summary>The worker starts to wait for a compile inside an item: until <see cref="EndLookingPastGates"/> no gate opens.</summary>
    public void BeginLookingPastGates()
    {
        if (!PastGates)
        {
            return;
        }

        _looksPastGates = true;
        // The resolver names its gate before it looks at the flag.
        Interlocked.MemoryBarrier();
        foreach (var shard in _shards)
        {
            if (Volatile.Read(ref shard.SleepingOnGate) != long.MaxValue)
            {
                lock (_lock)
                {
                    Monitor.PulseAll(_lock);
                }

                return;
            }
        }
    }

    public void EndLookingPastGates() => _looksPastGates = false;

    /// <summary>A pipeline was started from what a job is expected to resolve to.</summary>
    public void NoteStartedPastGate() => Interlocked.Increment(ref _pastGateStarted);

    /// <summary>Returns once no look past a gate runs. On the worker, before an item that holds the draws after it.</summary>
    public void WaitForLookPastGate()
    {
        if (Volatile.Read(ref _looksRunning) == 0)
        {
            return;
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        lock (_lock)
        {
            while (_looksRunning != 0 && !_stopped)
            {
                _waiters++;
                Monitor.Wait(_lock);
                _waiters--;
            }
        }

        Interlocked.Add(ref _pastGateWaitTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
    }

    // Under _lock, on the shard's thread at its closed gate: looks at the next job behind it, with the lock released meanwhile.
    // False when there is none.
    private bool TryLookPastGate(ResolverShard shard)
    {
        if (TakePastGate(shard) is not { } next)
        {
            return false;
        }

        shard.LooksPastGate = true;
        Volatile.Write(ref _looksRunning, _looksRunning + 1);
        // No gate it could be woken for: it looks at its own again when it comes back.
        Volatile.Write(ref shard.SleepingOnGate, long.MaxValue);
        Monitor.Exit(_lock);
        try
        {
            ResolvePastGate(next.Job, next.Index);
        }
        finally
        {
            Monitor.Enter(_lock);
            shard.LooksPastGate = false;
            Volatile.Write(ref _looksRunning, _looksRunning - 1);
            if (_waiters != 0)
            {
                Monitor.PulseAll(_lock);
            }
        }

        return true;
    }

    // Under _lock. Each job once, in order. The list is refilled from the queue when it runs out, so a look costs no walk
    // over the jobs before it.
    private (Job Job, long Index)? TakePastGate(ResolverShard shard)
    {
        while (true)
        {
            while (shard.NextPastGate < shard.PastGate.Count)
            {
                var next = shard.PastGate[shard.NextPastGate++];
                // Resolved since, and perhaps used again for a later draw.
                if (next.Job.Index == next.Index && next.Job is { State: 0, Started: false })
                {
                    return next;
                }
            }

            shard.PastGate.Clear();
            shard.NextPastGate = 0;
            foreach (var job in shard.Queue)
            {
                if (job.Index >= shard.PastGateListed)
                {
                    shard.PastGate.Add((job, job.Index));
                }
            }

            if (shard.PastGate.Count == 0)
            {
                return null;
            }

            shard.PastGateListed = shard.PastGate[^1].Index + 1;
        }
    }

    // Without the lock. The job cannot be taken meanwhile: its shard's thread is here, and no caller resolves on a shard that
    // looks past its gate (TryResolveOnCaller).
    private void ResolvePastGate(Job job, long index)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        _lookingPastGate = true;
        _resolvingJob = index + 1;
        _concurrent.BeginConcurrentResolve();
        try
        {
            if (job.Compute is { } compute)
            {
                if (_executor.ResolveComputeProgramAhead(job.Banks, compute.DispatchInitiator, compute.GroupsX, compute.GroupsY,
                        compute.GroupsZ, compute.Indirect, out _) is { Available: true } program)
                {
                    Volatile.Write(ref job.ExpectedCompute, program);
                }
            }
            else
            {
                var inputs = InputsOf(job);
                if (_executor.ResolveGraphicsPrograms(job.Banks, in inputs) is { Available: true } programs)
                {
                    job.ExpectedBaseVertexUserData = inputs.BaseVertexUserData;
                    Volatile.Write(ref job.Expected, programs);
                }
            }

            Interlocked.Increment(ref _pastGateFound);
        }
        catch (Exception)
        {
            // Bytes something ahead of the job still changes, or registers that are not what the draw will have: the job's
            // own resolution, or its draw, reports what is real.
            Interlocked.Increment(ref _pastGateAbandoned);
        }
        finally
        {
            _concurrent.ReleaseAssumptions(_concurrent.EndConcurrentResolve());
            _resolvingJob = 0;
            _lookingPastGate = false;
            Interlocked.Add(ref _pastGateTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        }
    }

    /// <summary>
    /// Since the last call: jobs looked at past their gate, those given up, the pipelines started from them, the time the looks
    /// took, and the worker's wait for one to end.
    /// </summary>
    internal (long Found, long Abandoned, long Started, double Milliseconds, double WaitMilliseconds) TakePastGateCounters()
    {
        static double Milliseconds(ref long ticks) =>
            Interlocked.Exchange(ref ticks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        return (Interlocked.Exchange(ref _pastGateFound, 0), Interlocked.Exchange(ref _pastGateAbandoned, 0),
            Interlocked.Exchange(ref _pastGateStarted, 0), Milliseconds(ref _pastGateTicks), Milliseconds(ref _pastGateWaitTicks));
    }

    private string TakePastGateReport()
    {
        var (found, abandoned, started, milliseconds, waited) = TakePastGateCounters();
        return FormattableString.Invariant(
            $"past_gates=(found={found},abandoned={abandoned},started={started},look_ms={milliseconds:F1},wait_ms={waited:F1})");
    }
}
