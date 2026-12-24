// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;

namespace SharpEmu.Gpu.Metal.V2;

// Compiles started for draws still in the queue (MetalRenderHost.PipelinesAhead), and the thread that builds what the
// GPU worker waits for while the worker looks for more of them.
internal sealed partial class MetalPipelineCompiler
{
    // What a draw or dispatch asked for itself runs before what was only started ahead. First come, first served in each,
    // so without ahead compiles this is the plain queue.
    private sealed class CompileQueue : IProducerConsumerCollection<Pending>
    {
        private readonly ConcurrentQueue<Pending> _asked = new();
        private readonly ConcurrentQueue<Pending> _ahead = new();

        public int Count => _asked.Count + _ahead.Count;
        public bool IsSynchronized => false;
        public object SyncRoot => throw new NotSupportedException();

        public bool TryAdd(Pending item)
        {
            (Volatile.Read(ref item.Asked) != 0 || !item.Ahead ? _asked : _ahead).Enqueue(item);
            return true;
        }

        public bool TryTake([MaybeNullWhen(false)] out Pending item) => _asked.TryDequeue(out item) || _ahead.TryDequeue(out item);

        public Pending[] ToArray() => [.. _asked, .. _ahead];
        public void CopyTo(Pending[] array, int index) => ToArray().CopyTo(array, index);
        void ICollection.CopyTo(Array array, int index) => ToArray().CopyTo(array, index);
        public IEnumerator<Pending> GetEnumerator() => ((IEnumerable<Pending>)ToArray()).GetEnumerator();
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }

    private readonly BlockingCollection<Pending> _needed = new();
    private MetalCompileThread? _neededThread;

    // Keys compiled ahead that no draw or dispatch took: the draw looked at does not make that pipeline after all, and every
    // later look would start it again. Forgotten once one asks for it (TryTake).
    private readonly ConcurrentDictionary<object, byte> _unwanted = new();
    private const int MaxUnwanted = 4096;

    /// <summary>Whether a compile started ahead for this key ended up unused, and nothing has asked for it since.</summary>
    public bool IsUnwanted(object key) => _unwanted.ContainsKey(key);

    private void NoteUnused(object key)
    {
        _aheadUnused++;
        if (_unwanted.Count >= MaxUnwanted)
        {
            _unwanted.Clear();
        }

        _unwanted.TryAdd(key, 0);
    }

    // The worker's counters: every caller of the paths that count is on it.
    private long _aheadTaken;
    private long _aheadUnused;
    private long _aheadFailed;

    /// <summary>
    /// Since the last call: ahead compiles their draw took, ones dropped with no draw asking for them, and ones that failed
    /// before their draw asked (the draw compiled again itself). GPU worker.
    /// </summary>
    public (long Taken, long Unused, long Failed) TakeAheadCounters()
    {
        var counters = (_aheadTaken, _aheadUnused, _aheadFailed);
        _aheadTaken = _aheadUnused = _aheadFailed = 0;
        return counters;
    }

    /// <summary>
    /// Whether a compile for this key is pending (queued, running, or finished and not taken); the queue item
    /// <paramref name="item"/> then expects it. GPU worker.
    /// </summary>
    public bool Expects(object key, long item)
    {
        if (!_pending.TryGetValue(key, out var pending))
        {
            return false;
        }

        pending.ExpectedAt = Math.Max(pending.ExpectedAt, item);
        return true;
    }

    /// <summary>
    /// Starts the compile for this key for the draw in queue item <paramref name="item"/>, behind every compile a draw or
    /// dispatch asked for itself. It takes a compiler thread only once <paramref name="after"/> (the library compiles it
    /// reads, null when they are done) has completed: a thread would otherwise sleep through them. False when one is
    /// pending already or the compiler stopped. GPU worker.
    /// </summary>
    public bool StartAhead(object key, Func<Result> build, string? label, long item, Task? after)
    {
        if (_disposed)
        {
            return false;
        }

        var started = new Pending(build) { StartedTicks = Stopwatch.GetTimestamp(), Label = label, Ahead = true, ExpectedAt = item };
        if (!_pending.TryAdd(key, started))
        {
            return false;
        }

        Interlocked.Increment(ref _started);
        Interlocked.Increment(ref _running);
        if (after is null || after.IsCompleted)
        {
            Queue(started);
        }
        else
        {
            _ = after.ContinueWith(
                static (_, state) =>
                {
                    var (compiler, pending) = ((MetalPipelineCompiler, Pending))state!;
                    compiler.Queue(pending);
                },
                (this, started), CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        }

        return true;
    }

    // Any thread. After the teardown began nothing runs it: Stop drops what nobody built.
    private void Queue(Pending pending)
    {
        try
        {
            _queue.Add(pending);
        }
        catch (Exception exception) when (exception is InvalidOperationException or ObjectDisposedException)
        {
        }
    }

    // The draw itself asks for a compile started ahead that no thread has taken: it goes before the others started ahead.
    // Its second place in the queue finds it claimed.
    private void Promote(Pending pending)
    {
        if (pending.Ahead && Volatile.Read(ref pending.Claimed) == 0 && Interlocked.Exchange(ref pending.Asked, 1) == 0)
        {
            Queue(pending);
        }
    }

    /// <summary>
    /// The compile pending for this key, built on a thread of its own at once when no compiler thread has taken it, as
    /// <see cref="WaitFor"/> builds it on the caller: the caller waits for the task and has its own thread free meanwhile.
    /// Null when nothing is pending. The task may fault: TryTake reports it. GPU worker.
    /// </summary>
    public Task? StartNow(object key)
    {
        if (!_pending.TryGetValue(key, out var pending))
        {
            return null;
        }

        if (Volatile.Read(ref pending.Claimed) == 0)
        {
            // The worker's own class: it waits for this one (MetalCompileThread). It has at most one compile at a time.
            _neededThread ??= MetalCompileThread.Start(
                "SharpEmu Metal v2 pipeline compile (needed now)", SharpEmu.HLE.Host.HostThreadQos.UserInteractive, RunNeeded);
            try
            {
                _needed.Add(pending);
            }
            catch (Exception exception) when (exception is InvalidOperationException or ObjectDisposedException)
            {
                // Stopped: the caller must still not wait for ever.
                if (Interlocked.CompareExchange(ref pending.Claimed, 1, 0) == 0)
                {
                    Build(pending);
                }
            }
        }

        return pending.Work;
    }

    private void RunNeeded()
    {
        foreach (var pending in _needed.GetConsumingEnumerable())
        {
            if (Interlocked.CompareExchange(ref pending.Claimed, 1, 0) == 0)
            {
                Build(pending);
            }
        }
    }

    // A compile that failed before its draw asked for it is not the draw's result: registers may have named a pipeline
    // no draw makes, and a real failure is for the draw's own build to report.
    private bool DropFailedAhead(object key, Pending pending)
    {
        if (!pending.Ahead || !pending.Work.IsFaulted)
        {
            return false;
        }

        _ = pending.Work.Exception;
        if (_pending.TryRemove(new KeyValuePair<object, Pending>(key, pending)))
        {
            _aheadFailed++;
        }

        return true;
    }
}
