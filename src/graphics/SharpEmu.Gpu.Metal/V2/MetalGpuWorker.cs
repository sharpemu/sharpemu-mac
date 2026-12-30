// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.DsTrace;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Runs work other threads post to the GPU worker before the next submission; the
/// twin of the Vulkan <c>GpuWorkerRelay</c>. The relay never waits for the GPU — it
/// only orders managed work against the recording thread.
/// </summary>
internal sealed class MetalGpuWorkerRelay : IGpuQueueRelay
{
    [ThreadStatic]
    private static MetalGpuWorkerRelay? _boundWorker;

    private readonly object _gate = new();
    private readonly Queue<Action> _commands = new();
    private readonly Action _wake;
    private readonly Func<Action, Action, bool>? _tryEnqueueAfterPendingWork;
    private int _pendingCount;
    private bool _accepting = true;

    public MetalGpuWorkerRelay(Action wake, Func<Action, Action, bool>? tryEnqueueAfterPendingWork = null)
    {
        _wake = wake;
        _tryEnqueueAfterPendingWork = tryEnqueueAfterPendingWork;
    }

    public bool IsGpuQueueThread => _boundWorker == this;

    public bool HasPendingCommands => Volatile.Read(ref _pendingCount) != 0;

    // The thread that records, once there is one.
    private Thread? _worker;

    public void BindCurrentThread()
    {
        _boundWorker = this;
        Volatile.Write(ref _worker, Thread.CurrentThread);
    }

    /// <summary>Whether the caller is not the worker while there is one, so what it does to the recorded work races with it.</summary>
    internal bool IsBesideTheWorker => !IsGpuQueueThread && Volatile.Read(ref _worker) is { IsAlive: true };

    public bool TryRunAfterPendingWork(Action work) => TryRunOnGpuQueue(work);

    // An ordered video-out change must land behind the command streams already accepted.
    public bool TryRunAfterAcceptedCommandStreams(Action work)
    {
        ArgumentNullException.ThrowIfNull(work);
        if (IsGpuQueueThread || _tryEnqueueAfterPendingWork is null)
        {
            return TryRunOnGpuQueue(work);
        }

        using var done = new SemaphoreSlim(0);
        System.Runtime.ExceptionServices.ExceptionDispatchInfo? failure = null;
        if (!_tryEnqueueAfterPendingWork(
                () =>
                {
                    try
                    {
                        work();
                    }
                    catch (Exception exception)
                    {
                        failure = System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(exception);
                    }
                    finally
                    {
                        done.Release();
                    }
                },
                () =>
                {
                    failure = System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(
                        new OperationCanceledException(
                            "The command stream stopped before the ordered GPU worker action could run."));
                    done.Release();
                }))
        {
            return false;
        }

        done.Wait();
        failure?.Throw();
        return true;
    }

    public void Post(Action work)
    {
        if (!TryPost(work))
        {
            throw GpuFatal.Fatal("The Metal GPU worker relay is closed.");
        }
    }

    public bool TryPost(Action work)
    {
        if (IsGpuQueueThread)
        {
            work();
            return true;
        }

        lock (_gate)
        {
            if (!_accepting)
            {
                return false;
            }

            _commands.Enqueue(work);
            Interlocked.Increment(ref _pendingCount);
        }

        _wake();
        return true;
    }

    private long _commandsRun;

    /// <summary>
    /// Relay commands the worker has run so far. Read on the worker: a command that ran between two items breaks
    /// draw and dispatch replay's item chain (MetalRenderHost.Replay.cs).
    /// </summary>
    internal long CommandsRun => _commandsRun;

    public void RunPendingCommands()
    {
        if (!IsGpuQueueThread)
        {
            throw GpuFatal.Fatal("Only the Metal GPU worker can run relay commands.");
        }

        while (HasPendingCommands)
        {
            Action command;
            lock (_gate)
            {
                command = _commands.Dequeue();
                Interlocked.Decrement(ref _pendingCount);
            }

            _commandsRun++;
            command();
        }
    }

    public void RunOnGpuQueue(Action work)
    {
        if (!TryRunOnGpuQueue(work))
        {
            throw GpuFatal.Fatal("The Metal GPU worker relay is closed.");
        }
    }

    public bool TryRunOnGpuQueue(Action work)
    {
        if (IsGpuQueueThread)
        {
            work();
            return true;
        }

        using var done = new SemaphoreSlim(0);
        if (!TryPost(() =>
            {
                work();
                done.Release();
            }))
        {
            return false;
        }

        done.Wait();
        return true;
    }

    // Reject new work from other threads; the worker still runs what it accepted.
    public void StopAcceptingWork()
    {
        lock (_gate)
        {
            _accepting = false;
        }
    }
}

/// <summary>
/// Completion of submitted command buffers, through one MTLSharedEvent with a
/// monotonically increasing value per submission. A single thread waits with
/// <c>waitUntilSignaledValue:timeoutMS:</c> and runs the end-of-pipe work of each
/// submission in order — no Objective-C blocks and no per-buffer callback object.
/// </summary>
internal sealed class MetalCompletionQueue : IDisposable
{
    /// <summary>The queue thread's name (and its HostThreadLifetime kind).</summary>
    internal const string ThreadName = "SharpEmu Metal completion";

    private const ulong WaitTimeoutMilliseconds = 50;

    // The safety net behind a completion handler: a missed wakeup costs this much
    // latency instead of hanging. With the handler bound it is never reached.
    private const int HandlerWaitMilliseconds = 4;

    private static readonly nint SelSignaledValue = MetalNative.Selector("signaledValue");
    private static readonly nint SelWaitUntilSignaledValue = MetalNative.Selector("waitUntilSignaledValue:timeoutMS:");

    private static readonly bool PollCompletions =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_POLL_COMPLETIONS") == "1";

    private readonly nint _sharedEvent;
    private readonly object _gate = new();
    private readonly object _wakeGate = new();
    private readonly List<(ulong Serial, Action Work)> _pending = new();
    private readonly SharpEmu.HLE.Host.HostHelperThread _thread;
    private readonly Action<MetalCommandBuffer> _wakeHandler;
    private readonly bool _handlerBound;
    private ulong _publishedSerial;
    private ulong _drainedSerial;
    private long _gpuWaitTicks;
    private long _gpuWaitSamples;
    private long _gpuReadySamples;
    private long _wakeWaitTicks;
    private long _handlerWakeups;
    private volatile bool _stopping;

    // Above zero while the presenter stops the worker: a wait the worker is in returns, so the
    // join does not sit out a GPU that is seconds behind (or a serial nothing will signal). A
    // count, not a flag: the stop is asked for from two threads (the window closing and the
    // guest's last submit), and the one that finds no worker left returns first. Its resume
    // must not make the worker's waits block again under the other one's join.
    private int _waitCancellations;

    // Submissions committed with the handler, in serial order, each with its outcome, until the
    // worker has settled the labels they carried: a submission's status is known only once its
    // handler ran, and a failed one never signals the shared event. One lock and one state per
    // serial: the handler turns a serial from pending to completed or failed in one step, so the
    // worker never sees it as neither (a failed serial's labels were dropped when the handler ran
    // between the worker taking the failures and settling the labels).
    private readonly object _trackGate = new();
    private TrackedSubmission[] _tracked = new TrackedSubmission[128];
    private int _trackedHead;
    private int _trackedCount;
    private readonly System.Collections.Concurrent.ConcurrentQueue<MetalSubmissionFailure> _failures = new();
    // Failed serials the handler recorded (ReleaseFailedThrough) and the end of the chain they
    // form: _failedThrough is the newest failed serial whose every predecessor signalled or failed.
    // A failed buffer never signals the event, so without the chain its completion work - and that
    // of every serial before it the event has not passed - would wait for a later submission to
    // signal, which only a worker that may be the one waiting can make.
    private readonly object _failedGate = new();
    private readonly SortedSet<ulong> _failed = new();
    private ulong _failedThrough;
    private int _failedCount;
    private long _failedSubmissions;

    // bindHandler=false: a second queue (SHARPEMU_GATE_HOIST_PROBE) polls its event and leaves the one
    // global completed-handler binding with the host's queue.
    public MetalCompletionQueue(nint sharedEvent, bool bindHandler = true)
    {
        _sharedEvent = sharedEvent;
        _wakeHandler = OnGpuCompleted;
        _handlerBound = bindHandler && !PollCompletions && MetalCompletionSignal.TryBind(_wakeHandler);
        Console.Error.WriteLine(
            _handlerBound
                ? "[METAL-V2][INFO] Submission completions wake the host through a command-buffer handler."
                : "[METAL-V2][INFO] Submission completions are polled on the shared event.");
        // TryApplyToCurrentThread in Run cannot raise a thread CoreCLR created: the class is set
        // when the thread is made.
        _thread = SharpEmu.HLE.Host.HostHelperThread.Start(ThreadName, 4 * 1024 * 1024, Run);
    }

    /// <summary>
    /// Runs on a thread about to wait for the GPU: what it waits for may be committed by the caller and not by the encoder
    /// ring yet.
    /// </summary>
    public Action? BeforeWait { get; set; }

    /// <summary>Whether a committed command buffer should carry the wakeup handler.</summary>
    public bool WantsCompletionHandler => _handlerBound;

    public long HandlerWakeups => Interlocked.Read(ref _handlerWakeups);

    // Metal finished a command buffer: everyone watching the shared event looks again.
    private void OnGpuCompleted(MetalCommandBuffer commandBuffer)
    {
        Interlocked.Increment(ref _handlerWakeups);
        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        if (!commandBuffer.IsNull && TryFindPending(commandBuffer, out var serial))
        {
            var status = commandBuffer.Status();
            if (status == CommandBufferStatusError)
            {
                var error = commandBuffer.Error();
                var code = commandBuffer.ErrorCode();
                RecordFinished(serial, code == 0 ? -1 : code,
                    $"{MetalNative.DescribeError(error)}{MetalRenderHost.DescribeEncoderStatus(error)}");
            }
            else
            {
                RecordFinished(serial, 0, null);
            }

            MetalFrameTrace.Handler(commandBuffer, serial, traced);
            return;
        }

        WakeWaiters();
    }

    private const nuint CommandBufferStatusError = 5;

    /// <summary>MTLCommandBufferErrorOutOfMemory.</summary>
    public const long OutOfMemoryErrorCode = 8;

    /// <summary>
    /// The command buffer about to be committed carries the handler: its serial is settled
    /// only once the handler has read its status.
    /// </summary>
    /// <paramref name="htileSlices"/>: HTile slices whose words the buffer generates (MetalRenderHost.Htile.cs); a failure
    /// carries them to the worker (<see cref="MetalSubmissionFailure.HtileSlicesDropped"/>).
    public void Track(MetalCommandBuffer commandBuffer, ulong serial, int htileSlices = 0)
    {
        lock (_trackGate)
        {
            if (_trackedCount == _tracked.Length)
            {
                var grown = new TrackedSubmission[_tracked.Length * 2];
                for (var index = 0; index < _trackedCount; index++)
                {
                    grown[index] = _tracked[(_trackedHead + index) % _tracked.Length];
                }

                _tracked = grown;
                _trackedHead = 0;
            }

            _tracked[(_trackedHead + _trackedCount) % _tracked.Length] =
                new TrackedSubmission(commandBuffer, serial, MetalSubmissionOutcome.Pending, HtileSlices: htileSlices);
            _trackedCount++;
        }
    }

    /// <summary>
    /// What became of a submission: pending while it was committed with the handler and the
    /// handler has not run, then completed or failed. A serial committed without the handler, or
    /// one already settled, reads as completed.
    /// </summary>
    public MetalSubmissionOutcome OutcomeOf(ulong serial)
    {
        lock (_trackGate)
        {
            var index = IndexOfLocked(serial);
            return index < 0 ? MetalSubmissionOutcome.Completed : _tracked[index].Outcome;
        }
    }

    /// <summary>The worker settled every submission through this serial: those whose outcome is known go.</summary>
    public void ForgetSettledThrough(ulong serial)
    {
        lock (_trackGate)
        {
            while (_trackedCount != 0)
            {
                ref var head = ref _tracked[_trackedHead];
                if (head.Serial > serial || head.Outcome == MetalSubmissionOutcome.Pending)
                {
                    return;
                }

                head = default;
                _trackedHead = (_trackedHead + 1) % _tracked.Length;
                _trackedCount--;
            }
        }
    }

    /// <summary>Submissions whose outcome the worker has not forgotten yet (tests).</summary>
    internal int TrackedCount
    {
        get
        {
            lock (_trackGate)
            {
                return _trackedCount;
            }
        }
    }

    private bool TryFindPending(MetalCommandBuffer commandBuffer, out ulong serial)
    {
        lock (_trackGate)
        {
            for (var offset = 0; offset < _trackedCount; offset++)
            {
                ref var entry = ref _tracked[(_trackedHead + offset) % _tracked.Length];
                if (entry.Buffer == commandBuffer && entry.Outcome == MetalSubmissionOutcome.Pending)
                {
                    serial = entry.Serial;
                    return true;
                }
            }
        }

        serial = 0;
        return false;
    }

    private int IndexOfLocked(ulong serial)
    {
        for (var offset = 0; offset < _trackedCount; offset++)
        {
            var index = (_trackedHead + offset) % _tracked.Length;
            if (_tracked[index].Serial == serial)
            {
                return index;
            }
        }

        return -1;
    }

    // LandedStores: completion-landed stores of the serial that landed while its outcome was still pending (the event
    // passed it before its handler ran); a failure carries them to the worker's count (MetalSubmissionFailure).
    // HtileSlices: HTile slices whose words the submission generates; a failure carries them too.
    private record struct TrackedSubmission(MetalCommandBuffer Buffer, ulong Serial, MetalSubmissionOutcome Outcome, int LandedStores = 0,
        int HtileSlices = 0);

    /// <summary>
    /// On the completion thread, as a completion-landed store of the work it runs lands: whether that serial failed.
    /// Failed when the work runs because a failure released it (<see cref="RunningReleasedWork"/>) or the handler already
    /// said so; while the handler has not run yet the store is counted on the serial, and a failure the handler records
    /// later carries the count (<see cref="MetalSubmissionFailure.StoresLandedFirst"/>). One lock with the handler's
    /// outcome, so a store is counted once either way.
    /// </summary>
    public bool NoteStoreLandingOfFailedSubmission()
    {
        if (!_thread.IsCurrentThread)
        {
            // A completion run inline on the worker (nothing pending, its serial already completed): no failure behind it.
            return false;
        }

        if (_runningReleasedWork)
        {
            return true;
        }

        lock (_trackGate)
        {
            var index = IndexOfLocked(Volatile.Read(ref _runningSerial));
            if (index < 0)
            {
                return false;
            }

            ref var entry = ref _tracked[index];
            if (entry.Outcome == MetalSubmissionOutcome.Pending)
            {
                entry.LandedStores++;
                return false;
            }

            return entry.Outcome == MetalSubmissionOutcome.Failed;
        }
    }

    /// <summary>Runs on the thread that recorded a failure: the host wakes its worker to act on it.</summary>
    public Action? FailureRecorded { get; set; }

    /// <summary>A <see cref="WaitFor"/> has lasted <see cref="StallSeconds"/> and goes on; on the waiting thread, with the serial.</summary>
    public Action<ulong>? WaitStalled { get; set; }

    /// <summary>Whether the handler recorded a failure the worker has not taken yet.</summary>
    public bool HasFailuresToTake => !_failures.IsEmpty;


    /// <summary>Called for every submission the handler saw finish, completed or failed, on the handler's thread.</summary>
    public Action<ulong>? SubmissionFinished { get; set; }

    /// <summary>
    /// A submission finished: errorCode zero when it completed, otherwise the NSError code
    /// (-1 when Metal gave none). A failed one never signals the shared event, so its serial
    /// counts as signalled once every serial before it has been: the end-of-pipe work behind it
    /// runs and a host wait for it returns. The handler calls this; so does a test that
    /// stands in for a command buffer the GPU discarded.
    /// </summary>
    public void RecordFinished(ulong serial, long errorCode, string? description)
    {
        lock (_trackGate)
        {
            // Outcome first, in the one step the worker reads: by the time the serial can count
            // as done below, its labels are known to need writing.
            var index = IndexOfLocked(serial);
            var landedFirst = 0;
            var htileSlices = 0;
            if (index >= 0)
            {
                landedFirst = _tracked[index].Outcome == MetalSubmissionOutcome.Pending ? _tracked[index].LandedStores : 0;
                htileSlices = _tracked[index].Outcome == MetalSubmissionOutcome.Pending ? _tracked[index].HtileSlices : 0;
                _tracked[index] = _tracked[index] with
                {
                    Buffer = default,
                    Outcome = errorCode != 0 ? MetalSubmissionOutcome.Failed : MetalSubmissionOutcome.Completed,
                    LandedStores = 0,
                    HtileSlices = 0,
                };
            }

            if (errorCode != 0)
            {
                Interlocked.Increment(ref _failedSubmissions);
                _failures.Enqueue(new MetalSubmissionFailure(serial, errorCode, description ?? $"code {errorCode}", landedFirst,
                    htileSlices));
            }
        }

        if (errorCode != 0)
        {
            // The one place a failure reaches the completion work: after the outcome, so the
            // completion thread that runs this serial's work finds it failed.
            ReleaseFailedThrough(serial);
        }

        WakeWaiters();
        // After the wakes: nobody waits for what it does unless this submission failed.
        SubmissionFinished?.Invoke(serial);
        if (errorCode != 0)
        {
            // An idle worker would otherwise not look again until the guest submits, and a guest
            // waiting on this submission's label never does.
            FailureRecorded?.Invoke();
        }
    }

    /// <summary>Submissions the handler saw fail since startup.</summary>
    public long FailedSubmissions => Interlocked.Read(ref _failedSubmissions);

    /// <summary>The next failure the handler recorded, oldest first, for the worker to act on.</summary>
    public bool TryTakeFailure(out MetalSubmissionFailure failure) => _failures.TryDequeue(out failure);

    /// <summary>
    /// The shared event's value with failed submissions counted as done: the newest serial
    /// such that every serial up to it either signalled or failed.
    /// </summary>
    public ulong ResolveSignaled(ulong signaled)
    {
        if (Volatile.Read(ref _failedCount) == 0)
        {
            return Math.Max(signaled, Volatile.Read(ref _failedThrough));
        }

        lock (_failedGate)
        {
            // Only failed serials go into _failedThrough, never the event's own value: it is the
            // end of the failure chain, which the completion work and every wait read with the event.
            var value = Math.Max(signaled, _failedThrough);
            while (_failed.Count != 0 && _failed.Min <= value + 1)
            {
                var next = _failed.Min;
                _failed.Remove(next);
                if (next > _failedThrough)
                {
                    Volatile.Write(ref _failedThrough, next);
                }

                value = Math.Max(value, next);
            }

            Volatile.Write(ref _failedCount, _failed.Count);
            return value;
        }
    }

    /// <summary>Makes every wait return at once, for the worker's shutdown; <see cref="ResumeWaits"/> undoes it.</summary>
    public void CancelWaits()
    {
        Interlocked.Increment(ref _waitCancellations);
        WakeWaiters();
        lock (_gate)
        {
            Monitor.PulseAll(_gate);
        }
    }

    /// <summary>Ends one <see cref="CancelWaits"/>: waits block again once every caller that cancelled them has resumed.</summary>
    public void ResumeWaits()
    {
        if (Interlocked.Decrement(ref _waitCancellations) < 0)
        {
            Interlocked.Increment(ref _waitCancellations);
            throw new InvalidOperationException("ResumeWaits without a CancelWaits.");
        }
    }

    // Zero outside a teardown; otherwise the timestamp past which every wait returns.
    private long _teardownDeadline;

    /// <summary>The completion worker is stopping: no wait for a serial blocks any more.</summary>
    public bool IsStopping => _stopping;

    /// <summary>
    /// True when a wait has to return before the GPU got there: the presenter cancelled the
    /// waits to make the worker notice the stop, or the worker's teardown ran out of time.
    /// Inside a teardown a cancellation does not count: its waits are for the GPU to finish
    /// with what the teardown is about to free.
    /// </summary>
    public bool WaitsCancelled
    {
        get
        {
            var deadline = Volatile.Read(ref _teardownDeadline);
            return deadline != 0 ? System.Diagnostics.Stopwatch.GetTimestamp() >= deadline : Volatile.Read(ref _waitCancellations) > 0;
        }
    }

    /// <summary>
    /// The worker's teardown begins: until it is disposed, waits ignore <see cref="CancelWaits"/>
    /// and all of them together end at <paramref name="timeoutMilliseconds"/>. Disposing restores
    /// the ordinary waits.
    /// </summary>
    public TeardownScope BeginTeardown(int timeoutMilliseconds)
    {
        var deadline = System.Diagnostics.Stopwatch.GetTimestamp() +
            (System.Diagnostics.Stopwatch.Frequency * Math.Max(1, timeoutMilliseconds) / 1000);
        Volatile.Write(ref _teardownDeadline, deadline);
        return new TeardownScope(this);
    }

    public readonly struct TeardownScope(MetalCompletionQueue queue) : IDisposable
    {
        public void Dispose() => Volatile.Write(ref queue._teardownDeadline, 0);
    }

    private void WakeWaiters()
    {
        // The submission that woke us has completed: publish it for the hint readers.
        _ = SignaledValue;
        lock (_wakeGate)
        {
            Monitor.PulseAll(_wakeGate);
        }

        // A frame waiting for this submission can be promoted now; the pacer used to
        // find out by polling every millisecond.
        MetalV2Presenter.SignalFlipPacer();
    }

    public ulong SignaledValue
    {
        get
        {
            var signaled = ResolveSignaled(MetalV2Native.SendValue64(_sharedEvent, SelSignaledValue));
            NoteSignaled(signaled);
            return signaled;
        }
    }

    private ulong _completedHint;

    // What the completion work runs up to (SignaledValue: the event, carried past the failed serials the handler recorded,
    // ReleaseFailedThrough), and the event's own value: work of a serial above it runs only because a failure released
    // it (RunningReleasedWork).
    private (ulong Reached, ulong Event) ReachedValueAndEvent
    {
        get
        {
            var raw = MetalV2Native.SendValue64(_sharedEvent, SelSignaledValue);
            var reached = ResolveSignaled(raw);
            NoteSignaled(reached);
            return (reached, raw);
        }
    }

    /// <summary>Whether the calling thread is this queue's, which runs the completion work.</summary>
    public bool IsCompletionThread => _thread.IsCurrentThread;

    /// <summary>
    /// True on the completion thread while it runs the work of a serial the event has not passed: a failed submission
    /// the handler recorded, or one before it, released by <see cref="ReleaseFailedThrough"/>.
    /// </summary>
    public bool RunningReleasedWork => _runningReleasedWork;

    private volatile bool _runningReleasedWork;

    // The serial whose completion work the completion thread runs (zero between works).
    private ulong _runningSerial;

    /// <summary>
    /// The newest serial through which every completion work queued here has run: one below the lowest serial still
    /// pending (its work queued or running), or <paramref name="reached"/> when none is. A worker that writes what a
    /// serial's completion work would (a failed submission's label replays) bounds itself by this, so it never writes
    /// ahead of an earlier serial's work still on the completion thread.
    /// </summary>
    public ulong CompletionWorkRanThrough(ulong reached)
    {
        lock (_gate)
        {
            var lowest = MinimumPendingSerial();
            return lowest == ulong.MaxValue || lowest > reached ? reached : lowest - 1;
        }
    }

    // The command buffer of serial finished with an error and will never signal it (RecordFinished, the one caller): it
    // counts as reached once every serial before it signalled or failed, and then its completion work and every earlier
    // serial's runs, in serial order on the completion thread, as if the event had passed it. The stores, labels and
    // interrupts it carries then land in the order the guest made them, after the earlier submissions' and before the
    // later ones', and a wait for it (WaitFor, Run, the worker's waits) returns.
    private void ReleaseFailedThrough(ulong serial)
    {
        lock (_failedGate)
        {
            if (serial > Volatile.Read(ref _failedThrough))
            {
                _failed.Add(serial);
                Volatile.Write(ref _failedCount, _failed.Count);
            }
        }

        lock (_gate)
        {
            Monitor.PulseAll(_gate);
        }

        lock (_wakeGate)
        {
            Monitor.PulseAll(_wakeGate);
        }
    }

    /// <summary>
    /// The newest <see cref="SignaledValue"/> any reader has seen: the event's value carried past the failed serials the
    /// handler recorded (<see cref="ResolveSignaled"/>), so it can be above the event's own value, never above a serial
    /// that has not signalled or failed. It only grows. Read without a message send.
    /// </summary>
    public ulong CompletedHint => Volatile.Read(ref _completedHint);

    public void NoteSignaled(ulong value)
    {
        var seen = Volatile.Read(ref _completedHint);
        while (value > seen)
        {
            var before = Interlocked.CompareExchange(ref _completedHint, value, seen);
            if (before == seen)
            {
                if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
                {
                    SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.OnCompleted(value);
                }

                return;
            }

            seen = before;
        }
    }

    /// <summary>Runs the work once the submission with this serial completes.</summary>
    public void Enqueue(ulong serial, Action work)
    {
        // SHARPEMU_GATE_HOIST_PROBE=1: the work of a command buffer committed on the second queue runs when
        // that buffer completes, not when everything before it has.
        if (Route is { } route && route(serial) is { } other && !ReferenceEquals(other, this))
        {
            other.Enqueue(serial, work);
            return;
        }

        lock (_gate)
        {
            _pending.Add((serial, work));
            Monitor.PulseAll(_gate);
        }
    }

    /// <summary>Another queue that takes the completion work of some serials (null: none).</summary>
    public Func<ulong, MetalCompletionQueue?>? Route { get; set; }

    private long _lastSignalObserved;

    /// <summary>When the completion thread last saw the event reach a new value.</summary>
    public long LastSignalObservedTimestamp => Interlocked.Read(ref _lastSignalObserved);

    /// <summary>How many completions are queued or executing their host work.</summary>
    public int PendingCount
    {
        get
        {
            lock (_gate)
            {
                return _pending.Count;
            }
        }
    }

    /// <summary>A command buffer was committed; its completion work may now run.</summary>
    public void Publish(ulong serial)
    {
        lock (_gate)
        {
            if (serial > _publishedSerial)
            {
                _publishedSerial = serial;
            }

            Monitor.PulseAll(_gate);
        }
    }

    /// <summary>
    /// How this thread spent its time since the last read: how often a submission was
    /// already signalled when it looked, how long it waited on the event otherwise,
    /// and how long it waited to be told a submission had been committed.
    /// </summary>
    public (long Ready, long Waited, double WaitMilliseconds, double WakeMilliseconds) TakeWaitProfile()
    {
        var ready = Interlocked.Exchange(ref _gpuReadySamples, 0);
        var waited = Interlocked.Exchange(ref _gpuWaitSamples, 0);
        var waitTicks = Interlocked.Exchange(ref _gpuWaitTicks, 0);
        var wakeTicks = Interlocked.Exchange(ref _wakeWaitTicks, 0);
        var frequency = (double)System.Diagnostics.Stopwatch.Frequency;
        return (ready, waited, waitTicks * 1000.0 / frequency, wakeTicks * 1000.0 / frequency);
    }

    /// <summary>Blocks until the GPU finished the serial and its completions ran.</summary>
    public MetalCompletionWait WaitFor(ulong serial)
    {
        if (serial == 0)
        {
            return default;
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        // WaitForSignal returns as soon as the queue is stopping, so without the
        // same test here the wait becomes a hot spin that never ends: the worker
        // then misses its five-second shutdown deadline.
        var complainAfter = started + (System.Diagnostics.Stopwatch.Frequency * StallSeconds);
        if (SignaledValue < serial)
        {
            BeforeWait?.Invoke();
        }

        while (SignaledValue < serial && !_stopping && !WaitsCancelled)
        {
            WaitForSignal(serial, honourCancellation: true);
            if (System.Diagnostics.Stopwatch.GetTimestamp() < complainAfter)
            {
                continue;
            }

            // A serial nothing will ever signal stops this thread for good, and
            // the guest then waits on a submitDone that never returns. From
            // outside that is indistinguishable from a slow GPU, so say which
            // serial is missing and how far the event actually got.
            complainAfter = long.MaxValue;
            MetalV2Diagnostics.WarnOnce(
                "completion-stall",
                $"A completion has not arrived in {StallSeconds}s and the wait is still running: " +
                $"serial={serial} signalled={SignaledValue} published={Volatile.Read(ref _publishedSerial)} " +
                $"pending={PendingCount}.");
            WaitStalled?.Invoke(serial);
        }

        var signalled = System.Diagnostics.Stopwatch.GetTimestamp();
        bool workLeft;
        lock (_gate)
        {
            while (!_stopping && !WaitsCancelled && HasWorkAtOrBefore(serial))
            {
                Monitor.Wait(_gate, 2);
            }

            workLeft = HasWorkAtOrBefore(serial);
        }

        // Left by the stop or the cancellation with the serial unsignalled or its completion work still to run. The event
        // is read outside _gate (ResolveSignaled takes the failure lock).
        var cutShort = workLeft || SignaledValue < serial;

        return new MetalCompletionWait(
            signalled - started, System.Diagnostics.Stopwatch.GetTimestamp() - signalled, cutShort);
    }

    // How long a completion may be outstanding before the wait says so once.
    private const int StallSeconds = 5;

    private bool HasWorkAtOrBefore(ulong serial)
    {
        foreach (var (pendingSerial, _) in _pending)
        {
            if (pendingSerial <= serial)
            {
                return true;
            }
        }

        return false;
    }

    private void Run()
    {
        // A completion carries a flip and an interrupt the guest is waiting on, so
        // the thread is a frame-deadline thread like the worker and the presenter.
        var qosApplied = SharpEmu.HLE.Host.HostThreadQualityOfService.TryApplyToCurrentThread(
            SharpEmu.HLE.Host.HostThreadQos.UserInteractive);
        if (DsTrace.On)
        {
            DsTrace.RegisterThread(3, 0, Thread.CurrentThread.Name ?? "MetalCompletion", qosApplied ? 1 : 0);
        }
        while (true)
        {
            ulong target;
            var wakeStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            lock (_gate)
            {
                while (!_stopping && (_pending.Count == 0 || MinimumPendingSerial() > _publishedSerial))
                {
                    Monitor.Wait(_gate, 20);
                }

                if (_stopping && _pending.Count == 0)
                {
                    return;
                }

                target = MinimumPendingSerial();
                if (target == ulong.MaxValue || target > _publishedSerial)
                {
                    if (GiveUpAfterStopLocked())
                    {
                        return;
                    }

                    continue;
                }
            }

            Interlocked.Add(ref _wakeWaitTicks, System.Diagnostics.Stopwatch.GetTimestamp() - wakeStarted);
            // This thread has no pool, and the completions it runs call into Metal: each
            // pass frees what the event reads and the completion work autorelease.
            using var pool = MetalAutoreleasePool.Enter();
            if (SignaledValue < target)
            {
                var waitStarted = System.Diagnostics.Stopwatch.GetTimestamp();
                // The completion thread is not the worker: CancelWaits is there to let the worker see a stop, and this
                // thread honouring it only turned its park into a hot spin for as long as the waits stayed cancelled.
                WaitForSignal(target, honourCancellation: false);
                Interlocked.Add(ref _gpuWaitTicks, System.Diagnostics.Stopwatch.GetTimestamp() - waitStarted);
                Interlocked.Increment(ref _gpuWaitSamples);
            }
            else
            {
                Interlocked.Increment(ref _gpuReadySamples);
            }

            Interlocked.Exchange(ref _lastSignalObserved, System.Diagnostics.Stopwatch.GetTimestamp());
            var (reached, eventValue) = ReachedValueAndEvent;
            Drain(reached, eventValue);
            if (_stopping && SignaledValue < target)
            {
                lock (_gate)
                {
                    if (GiveUpAfterStopLocked())
                    {
                        return;
                    }
                }
            }
        }
    }

    /// <summary>How long a stopped queue still waits for the GPU to reach the work it holds. Less than Dispose's join.</summary>
    internal const int StopGraceMilliseconds = 1000;

    private long _stopGraceDeadline;
    private int _droppedAtStop;

    internal bool ThreadIsAliveForTest => !_thread.Join(TimeSpan.Zero);

    /// <summary>The completion work a stopped queue gave up on: its serial was never published or never reached.</summary>
    internal int DroppedAtStop => Volatile.Read(ref _droppedAtStop);

    // After Dispose the thread still runs the work the GPU reaches, but the waits above return at once when the queue
    // is stopping, so work nothing will reach (a serial never published, a discarded command buffer) made this loop
    // spin on a core for the rest of the process. It waits without spinning for a bounded time (parked on _gate, which a
    // failure the handler records still pulses: ReleaseFailedThrough lets that serial's work run), then drops that work
    // and ends. Called with _gate held; true when the thread must end.
    private bool GiveUpAfterStopLocked()
    {
        if (!_stopping)
        {
            return false;
        }

        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_stopGraceDeadline == 0)
        {
            _stopGraceDeadline = now + (System.Diagnostics.Stopwatch.Frequency * StopGraceMilliseconds / 1000);
        }

        if (now < _stopGraceDeadline)
        {
            Monitor.Wait(_gate, 1);
            return false;
        }

        var dropped = _pending.Count;
        var lowest = MinimumPendingSerial();
        _pending.Clear();
        Volatile.Write(ref _droppedAtStop, dropped);
        Monitor.PulseAll(_gate);
        if (dropped != 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] The completion queue stopped with {dropped} completion(s) the GPU never reached; they are dropped: " +
                $"lowest_serial={lowest} event={MetalV2Native.SendValue64(_sharedEvent, SelSignaledValue)} " +
                $"published={_publishedSerial}.");
        }

        return true;
    }

    // The event carries a flip and the interrupts the guest is waiting on, so the
    // wait is latency-critical. waitUntilSignaledValue:timeoutMS: measured about
    // forty-five milliseconds per completion on this host — its full timeout — even
    // though the value had arrived: it does not wake this process on a GPU signal.
    // A command-buffer completion handler does wake it, so the wait is a short spin
    // and then a park that the handler ends; the timeout is only a safety net.
    // honourCancellation: false on the completion thread, which parks through a CancelWaits (only the worker has to see it).
    private void WaitForSignal(ulong target, bool honourCancellation)
    {
        var frequency = System.Diagnostics.Stopwatch.Frequency;
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var spinDeadline = started + (frequency / 20000);
        if (!_handlerBound)
        {
            PollForSignal(target, started + (frequency / 2000), started + (frequency / 4), honourCancellation);
            return;
        }

        while (SignaledValue < target)
        {
            if (System.Diagnostics.Stopwatch.GetTimestamp() < spinDeadline)
            {
                Thread.SpinWait(32);
                continue;
            }

            lock (_wakeGate)
            {
                // Inside the lock the handler cannot pulse between the test and the
                // wait, so a completion is never missed.
                if (SignaledValue >= target || _stopping || (honourCancellation && WaitsCancelled))
                {
                    return;
                }

                _ = Monitor.Wait(_wakeGate, HandlerWaitMilliseconds);
            }
        }
    }

    /// <summary>
    /// Blocks until <paramref name="done"/> holds or the timeout passes, woken by every command-buffer
    /// completion and every shared-event notification that runs the completion block. False on timeout.
    /// </summary>
    public bool WaitUntil(Func<bool> done, int timeoutMilliseconds)
    {
        var frequency = System.Diagnostics.Stopwatch.Frequency;
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var spinDeadline = started + (frequency / 20000);
        var deadline = started + (frequency * timeoutMilliseconds / 1000);
        if (!done())
        {
            BeforeWait?.Invoke();
        }

        while (!done())
        {
            // Stopping or cancelled: the caller reads done() again and finds it false.
            if (_stopping || WaitsCancelled)
            {
                return true;
            }

            var now = System.Diagnostics.Stopwatch.GetTimestamp();
            if (now >= deadline)
            {
                return false;
            }

            if (now < spinDeadline)
            {
                Thread.SpinWait(32);
                continue;
            }

            lock (_wakeGate)
            {
                // Inside the lock a wakeup cannot fall between the test and the wait.
                if (done() || _stopping || WaitsCancelled)
                {
                    return true;
                }

                _ = Monitor.Wait(_wakeGate, _handlerBound ? HandlerWaitMilliseconds : 1);
            }
        }

        return true;
    }

    /// <summary>
    /// Blocks any thread until the GPU has signalled the serial or the timeout passes. Only
    /// the signal: unlike <see cref="WaitFor"/> it does not wait for the completions to run,
    /// so it never waits on the completion thread.
    /// </summary>
    public bool WaitForSignalled(ulong target, int timeoutMilliseconds)
    {
        if (SignaledValue >= target)
        {
            return true;
        }

        BeforeWait?.Invoke();
        var frequency = System.Diagnostics.Stopwatch.Frequency;
        var deadline = System.Diagnostics.Stopwatch.GetTimestamp() + frequency * timeoutMilliseconds / 1000;
        while (!_stopping && !WaitsCancelled)
        {
            lock (_wakeGate)
            {
                // Inside the lock the handler cannot pulse between the test and the wait.
                if (SignaledValue >= target)
                {
                    return true;
                }

                var remaining = deadline - System.Diagnostics.Stopwatch.GetTimestamp();
                if (remaining <= 0)
                {
                    return false;
                }

                // Polled as well as woken: without the completion handler nothing pulses.
                var milliseconds = (int)Math.Clamp(remaining * 1000 / frequency, 1, HandlerWaitMilliseconds);
                _ = Monitor.Wait(_wakeGate, milliseconds);
            }
        }

        return SignaledValue >= target;
    }

    // The original path, kept for A/B measurement under
    // SHARPEMU_METAL_V2_POLL_COMPLETIONS=1 and as the fallback when the completion
    // block could not be built.
    private void PollForSignal(ulong target, long spinDeadline, long pollDeadline, bool honourCancellation)
    {
        while (SignaledValue < target && !_stopping && !(honourCancellation && WaitsCancelled))
        {
            var now = System.Diagnostics.Stopwatch.GetTimestamp();
            if (now < spinDeadline)
            {
                Thread.SpinWait(32);
                continue;
            }

            if (now >= pollDeadline)
            {
                // The submission is far later than any frame; let the thread park so
                // a stuck queue costs nothing, and re-check on the next round.
                _ = MetalV2Native.SendWaitUntilSignaledValue(
                    _sharedEvent, SelWaitUntilSignaledValue, target, WaitTimeoutMilliseconds);
                return;
            }

            Thread.Sleep(1);
        }
    }

    private ulong MinimumPendingSerial()
    {
        var minimum = ulong.MaxValue;
        foreach (var (serial, _) in _pending)
        {
            if (serial < minimum)
            {
                minimum = serial;
            }
        }

        return minimum;
    }

    // Runs completed work in submission order; a failure never stops the queue.
    private void Drain(ulong signaled, ulong eventValue)
    {
        while (true)
        {
            Action? work = null;
            ulong serial = 0;
            var index = -1;
            lock (_gate)
            {
                var best = ulong.MaxValue;
                for (var candidate = 0; candidate < _pending.Count; candidate++)
                {
                    if (_pending[candidate].Serial <= signaled && _pending[candidate].Serial < best)
                    {
                        best = _pending[candidate].Serial;
                        index = candidate;
                    }
                }

                if (index >= 0)
                {
                    (serial, work) = _pending[index];
                    // Keep it visible to PendingCount and WaitFor until its label writes,
                    // interrupts and other host work finish. Only this thread removes entries;
                    // concurrent enqueues append, so the index stays valid during the action.
                }
                else
                {
                    if (signaled > _drainedSerial)
                    {
                        _drainedSerial = signaled;
                    }

                    Monitor.PulseAll(_gate);
                    return;
                }
            }

            var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
            try
            {
                _runningReleasedWork = serial > eventValue;
                Volatile.Write(ref _runningSerial, serial);
                work();
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][ERROR] An end-of-pipe completion failed: serial={serial} {exception}");
            }
            finally
            {
                _runningReleasedWork = false;
                Volatile.Write(ref _runningSerial, 0);
                SharpEmu.HLE.Diagnostics.FrameTrace.Span(SharpEmu.HLE.Diagnostics.FrameTraceKind.Completion, traced, serial);
            }

            lock (_gate)
            {
                _pending.RemoveAt(index);
                if (serial > _drainedSerial)
                {
                    _drainedSerial = serial;
                }

                Monitor.PulseAll(_gate);
            }
        }
    }

    public void Dispose() => _ = Stop();

    private int _stopRequested;
    private bool _ended = true;

    /// <summary>
    /// Ends the queue's thread (a bounded wait: one still waiting on the event or running completion work is reported
    /// and left). Returns whether it ended: one left running still reads the shared event, which this queue does not
    /// retain, and runs completion work that may touch any of the host's state. A second call returns the first
    /// one's answer.
    /// </summary>
    public bool Stop()
    {
        if (Interlocked.Exchange(ref _stopRequested, 1) != 0)
        {
            return Volatile.Read(ref _ended);
        }

        MetalCompletionSignal.Unbind(_wakeHandler);
        lock (_gate)
        {
            _stopping = true;
            Monitor.PulseAll(_gate);
        }

        lock (_wakeGate)
        {
            Monitor.PulseAll(_wakeGate);
        }

        var ended = _thread.JoinOrReport(TimeSpan.FromSeconds(2)) && !_thread.IsCurrentThread;
        Volatile.Write(ref _ended, ended);
        return ended;
    }
}

/// <summary>What became of a submission committed with the completion handler.</summary>
internal enum MetalSubmissionOutcome : byte
{
    Pending,
    Completed,
    Failed,
}

/// <summary>
/// A submission whose command buffer failed: its serial, the NSError code and Metal's description, and its
/// completion-landed stores that landed before the handler said it failed (the event had passed its serial), which the
/// completion thread could not count as a failed submission's.
/// </summary>
// HtileSlicesDropped: HTile slices whose generated words the failed submission carried (MetalRenderHost.Htile.cs).
internal readonly record struct MetalSubmissionFailure(ulong Serial, long ErrorCode, string Description, int StoresLandedFirst = 0,
    int HtileSlicesDropped = 0)
{
    public bool OutOfMemory => ErrorCode == MetalCompletionQueue.OutOfMemoryErrorCode;
}

/// <summary>How a host wait for one submission spent its time.</summary>
/// <param name="CutShort">
/// The wait returned before the GPU signalled the serial or before the serial's completion work ran: the queue is stopping,
/// its waits are cancelled, or a teardown ran out of time.
/// </param>
internal readonly record struct MetalCompletionWait(long SignalTicks, long DrainTicks, bool CutShort = false);
