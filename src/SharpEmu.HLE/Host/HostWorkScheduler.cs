// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

/// <summary>
/// Runs short jobs that a frame-deadline thread or the guest waits for, on threads of its own at a scheduling class.
/// </summary>
/// <remarks>
/// The .NET thread pool cannot take that class: its threads run at the default one, and beside a title whose threads fill
/// every core a job of 8 ms then took 100 while the raised thread that needed it stood still. Raising a pool thread from
/// inside the job comes too late, since the job has to be started first.
/// A thread starts when a job finds none waiting, up to the limit, and ends after a while without work. A thread that waits
/// for a job not started yet runs it itself (<see cref="TryExecuteTaskInline"/>), so jobs that wait for other jobs cannot
/// use up the limit.
/// </remarks>
public sealed class HostWorkScheduler : TaskScheduler
{
    private const int StackBytes = 16 * 1024 * 1024;

    private readonly object _gate = new();
    private readonly Queue<Task> _queue = new();
    private readonly string _name;
    private readonly HostThreadQos _qos;
    private readonly TimeSpan _idleLimit;
    private int _threads;
    private int _waiting;
    private int _started;

    /// <param name="name">The threads' name, followed by an index.</param>
    /// <param name="maximumThreads">How many jobs may run at once.</param>
    /// <param name="idleLimit">How long a thread without work stays; ten seconds when null.</param>
    public HostWorkScheduler(string name, int maximumThreads, HostThreadQos qos = HostThreadQos.UserInitiated, TimeSpan? idleLimit = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentOutOfRangeException.ThrowIfLessThan(maximumThreads, 1);
        _name = name;
        MaximumConcurrencyLevel = maximumThreads;
        _qos = qos;
        _idleLimit = idleLimit ?? TimeSpan.FromSeconds(10);
    }

    /// <summary>
    /// For jobs of any part of the emulator. The limit leaves room for a shader beside a loop that takes a thread per core.
    /// </summary>
    public static HostWorkScheduler Shared { get; } = new("SharpEmu work", 2 * Environment.ProcessorCount);

    public override int MaximumConcurrencyLevel { get; }

    /// <summary>For tests: how many threads it has now.</summary>
    internal int ThreadCount
    {
        get
        {
            lock (_gate)
            {
                return _threads;
            }
        }
    }

    /// <summary>What <see cref="Task.Run(Action)"/> does, on these threads.</summary>
    public Task Run(Action work) => Task.Factory.StartNew(work, CancellationToken.None,
        TaskCreationOptions.DenyChildAttach | TaskCreationOptions.HideScheduler, this);

    /// <inheritdoc cref="Run(Action)"/>
    public Task<T> Run<T>(Func<T> work) => Task.Factory.StartNew(work, CancellationToken.None,
        TaskCreationOptions.DenyChildAttach | TaskCreationOptions.HideScheduler, this);

    protected override void QueueTask(Task task)
    {
        int index;
        lock (_gate)
        {
            _queue.Enqueue(task);
            // A woken thread counts as waiting until it holds the lock again, as its job still counts as queued.
            if (_waiting >= _queue.Count || _threads >= MaximumConcurrencyLevel)
            {
                Monitor.Pulse(_gate);
                return;
            }

            _threads++;
            index = _started++;
        }

        try
        {
            _ = HostHelperThread.Start($"{_name} {index}", StackBytes, Work, _qos);
        }
        catch
        {
            // The task fails with this exception. Its entry in the queue is skipped, since it has ended.
            lock (_gate)
            {
                _threads--;
            }

            throw;
        }
    }

    protected override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued) => TryExecuteTask(task);

    protected override IEnumerable<Task> GetScheduledTasks()
    {
        if (!Monitor.TryEnter(_gate))
        {
            throw new NotSupportedException();
        }

        try
        {
            return _queue.ToArray();
        }
        finally
        {
            Monitor.Exit(_gate);
        }
    }

    private void Work()
    {
        while (true)
        {
            Task? task;
            lock (_gate)
            {
                while (!_queue.TryDequeue(out task))
                {
                    _waiting++;
                    var woken = Monitor.Wait(_gate, _idleLimit);
                    _waiting--;
                    if (!woken && _queue.Count == 0)
                    {
                        _threads--;
                        return;
                    }
                }
            }

            // False when a thread that waited for it has run it.
            _ = TryExecuteTask(task);
        }
    }
}
