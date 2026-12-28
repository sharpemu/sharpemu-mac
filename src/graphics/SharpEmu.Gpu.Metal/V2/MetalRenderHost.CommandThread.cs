// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The command stream is interpreted on a thread of its own
/// (DeferredCommandThread, the Vulkan presenter's command thread), and the GPU worker runs what it
/// hands over in stream order - the translation's deferred draws and dispatches, and the host calls
/// the stream makes. The worker no longer reads packets or writes registers: Grand Theft Auto V spent
/// about 5 us of its 23 us draw there. Program resolution stays on the prefetch thread
/// (ParallelResolve), so the stream runs on three threads as on Vulkan.
///
/// A host call made on the command thread either changes what only the worker owns and is queued
/// behind the work before it (Post), or needs an answer and waits for the worker to run everything
/// before it (Run). Command memory is read on the command thread itself unless something the worker
/// records may own the bytes. A deferred dispatch cannot suspend its packet, so the worker waits for
/// a compute pipeline's compile in this mode (SupportsPipelineSuspend).
///
/// On by default: in Silent Hill's first room the worker sheds the packets and register writes and
/// the title runs at about 25 fps instead of 23. SHARPEMU_METAL_V2_COMMAND_THREAD=0 interprets the
/// stream on the worker again.
/// </summary>
internal sealed partial class MetalRenderHost
{
    internal static readonly bool CommandThreadEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_COMMAND_THREAD") != "0";

    // The GPU worker waits for what this thread interprets. At the default class it queued behind the game's threads.
    private static readonly bool CommandThreadQosEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_COMMAND_THREAD_QOS") != "0";

    // Items run in batches; completions and relay commands are taken between them.
    private const int CommandItemBatch = 256;

    private DeferredCommandThread? _commandThread;
    private readonly AutoResetEvent _workerWake = new(false);
    private Action? _betweenCommandItems;

    private bool OnCommandThread => _commandThread is { IsProducerThread: true };

    /// <summary>Whether the worker runs the command thread's items instead of interpreting slices.</summary>
    internal bool UsesCommandThread => CommandThreadEnabled && _translation is not null;

    /// <summary>Items are queued for the worker or the command thread failed.</summary>
    internal bool CommandThreadHasWork => _commandThread is { HasWork: true };

    /// <summary>Wakes the worker parked for the command thread's items (a relay command, a completion).</summary>
    internal void WakeWorker()
    {
        FrameTrace.Signal(FrameTraceWait.WorkerIdle);
        _workerWake.Set();
    }

    // The worker's share of the stream for one step: the queued items until the budget ends.
    private void RunCommandThreadBatch()
    {
        if (_commandThread is null)
        {
            lock (_commandThreadStart)
            {
                // A host whose stream was shut down (Dispose, or the presenter's shutdown) starts no command thread: one
                // started now would have nobody to stop it, and would run against a host releasing what it uses.
                if (Volatile.Read(ref _commandThreadStopped) != 0)
                {
                    throw new ObjectDisposedException(nameof(MetalRenderHost),
                        "The render host's command stream was shut down: no command thread starts after it.");
                }

                _commandThread = new DeferredCommandThread(CommandStream, _memory, RunDeferredWork, _translation!.Prefetch, WakeWorker,
                    useHostQos: CommandThreadQosEnabled)
                {
                    ProducerIdle = RequestIdleCommit,
                    SlicePrologue = BeginSliceOnWorker,
                };
                _betweenCommandItems = RunRelayBetweenCommandItems;
                _translation.Sink = _commandThread;
                _commandThread.Start();
                if (CommandThreadQosEnabled)
                    Console.Error.WriteLine($"[METAL-V2][QOS] command_stream requested=UserInteractive applied={_commandThread.HasHostQos}.");
                StartFramePacer(_commandThread);
            }
        }

        var deadline = System.Diagnostics.Stopwatch.GetTimestamp() + System.Diagnostics.Stopwatch.Frequency / 100;
        int ran;
        using (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Measure(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandStream))
        {
            ran = _commandThread.RunBatch(deadline, CommandItemBatch, _betweenCommandItems!);
        }

        FinishCommandThreadBatch(ran);
    }

    // The worker running out of items says nothing about the stream: the command thread is usually
    // still interpreting. The open buffer goes out when the stream has nothing runnable
    // (RequestIdleCommit), when it holds enough, or when its first deferred flush is overdue.
    // Held label copies go out with that commit too: flushing them after every batch committed the
    // buffer some 2500 times a second, a batch being a handful of items.
    // The overdue check runs after every pass, also one that ran nothing: with the lazy slice prologue a producer busy
    // with slices that post nothing (blocked heads re-run by wakes, yield checks) no longer wakes the worker, so the
    // pass that follows a timed park (WaitForCommandThreadWork) or a completion's wake is the only one that would see
    // the age limit or the queued-GPU hold run out. It costs one field read while no commit is owed.
    internal void FinishCommandThreadBatch(int ran)
    {
        if (ran != 0)
        {
            _lastProgressTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        }

        CommitCoalescedIfOverdue();
    }

    private string FormatCommandThreadCounters()
    {
        if (_commandThread is not { } thread)
        {
            return "off";
        }

        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var (runs, runWaitMs, spaceWaitMs, items) = thread.TakeCounters();
        var (slices, prologues, prologuesSkipped) = thread.TakeSliceCounters();
        var (parks, lostWakes) = thread.TakeParkCounters();
        var (ordering, orderingElided) = TakeOrderingCounts();
        return $"runs={runs} run_wait_ms={runWaitMs.ToString("F1", culture)} space_wait_ms={spaceWaitMs.ToString("F1", culture)} items={items} " +
            $"slices=[begun:{slices},prologues:{prologues},empty:{prologuesSkipped}] ordering=[posted:{ordering},elided:{orderingElided}] " +
            $"parks=[{parks},timeouts_with_work:{lostWakes}] " +
            $"sites=({TakeSyncSites()}) {TakeCallReadCounters()} fill_reads={Interlocked.Exchange(ref _queuedFillReads, 0)} fill_image_refusals={Interlocked.Exchange(ref _queuedFillImageRefusals, 0)} indirect_settle_waits={TakeIndirectSettleWaits()}{thread.TakeItemSites()}";
    }

    private int _idleCommitQueued;

    // On the command thread, about to wait with nothing runnable: what the worker recorded goes out,
    // as when the slices run dry, or a wait on a label in an unsubmitted buffer would never end.
    private void RequestIdleCommit()
    {
        if (Interlocked.Exchange(ref _idleCommitQueued, 1) != 0)
        {
            return;
        }

        _commandThread!.Post(() =>
        {
            Volatile.Write(ref _idleCommitQueued, 0);
            CommitCoalescedFlush();
            FlushPendingLabelWrites();
        }, SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.GateItemKind.Flush);
    }

    private void RunDeferredWork(AgcExports.DeferredWork work) => _translation!.RunDeferred(work);

    // Commands other threads posted to the worker run between items, with the prefetch thread
    // held: they change the caches it reads.
    private void RunRelayBetweenCommandItems()
    {
        // An item ended (MetalRenderHost.Replay.cs: CurrentItemSequence).
        _replayItemSequence++;
        if (!_relay.HasPendingCommands)
        {
            return;
        }

        var prefetch = _translation?.Prefetch;
        prefetch?.Pause();
        try
        {
            _relay.RunPendingCommands();
        }
        finally
        {
            prefetch?.Resume();
        }
    }

    /// <summary>Parks the worker until the command thread queues an item, or the timeout.</summary>
    internal void WaitForCommandThreadWork(int milliseconds)
    {
        if (_commandThread is not { } thread)
        {
            _ = _workerWake.WaitOne(milliseconds);
            return;
        }

        // The idle flag, a full fence, then the check: the command thread reads the flag after it queues
        // (DeferredCommandThread.ParkConsumer). A wake from elsewhere (a relay command, a completion) sets the event.
        _ = thread.ParkConsumer(_workerWake, CommandThreadParkMilliseconds(milliseconds));
    }

    /// <summary>
    /// How long the worker may park for the command thread's next item. While a deferred Stream flush owes a commit,
    /// at most until its age limit runs out (at least 1 ms), and 1 ms once it is past the limit but held (an open
    /// pass, a buffer queued on the GPU): no item may come to end the park, so the next pass's overdue check
    /// (<see cref="FinishCommandThreadBatch"/>) is what bounds the commit's delay.
    /// </summary>
    internal int CommandThreadParkMilliseconds(int requested)
    {
        var since = _commitWantedSince;
        if (since == 0 || requested <= 1)
        {
            return requested;
        }

        var remaining = CoalesceMaxTicks - (System.Diagnostics.Stopwatch.GetTimestamp() - since);
        if (remaining <= 0)
        {
            return 1;
        }

        var milliseconds = Math.Ceiling(remaining * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
        return milliseconds >= requested ? requested : Math.Max(1, (int)milliseconds);
    }

    /// <summary>
    /// A video-out change ordered behind the command streams (MetalV2Presenter's control barriers):
    /// the queue runs it where it interprets, and it belongs to the worker.
    /// </summary>
    internal void RunControlBarrier(Action work)
    {
        if (!RunOnWorker(work))
        {
            work();
        }
    }

    /// <summary>
    /// The worker's shutdown of the stream (MetalV2Presenter.Shutdown, and Dispose for a host nobody shut down):
    /// no new submissions, the queued ones discarded, then the command thread ended with the items it already
    /// handed over run (StopCommandThread).
    /// </summary>
    /// <returns>Whether the command thread has ended (or never started).</returns>
    internal bool ShutdownCommandStream()
    {
        if (_commandStream is { } stream)
        {
            stream.StopAccepting();
            stream.DiscardAll();
        }

        return StopCommandThread();
    }

    // Set (0 to 1) by the first StopCommandThread, under _commandThreadStart: no command thread starts after it. Read
    // and written across threads (the worker's shutdown, a Dispose on another thread), so only through Interlocked.
    private int _commandThreadStopped;
    private readonly object _commandThreadStart = new();

    // A frame pacer StopCommandThread stopped was left running (reported): it still polls the shared event.
    private bool _framePacerLeft;

    // Whether the command thread has ended, or never started.
    private bool CommandThreadEnded => _commandThread is not { IsAlive: true };

    /// <summary>
    /// Ends the command thread, running its items until it has; returns whether it ended (or never started). Runs
    /// once: a second call (the presenter's shutdown, then Dispose) answers from the thread's state. After the first,
    /// no command thread starts.
    /// </summary>
    internal bool StopCommandThread()
    {
        DeferredCommandThread? thread;
        lock (_commandThreadStart)
        {
            if (Interlocked.Exchange(ref _commandThreadStopped, 1) != 0)
            {
                return CommandThreadEnded;
            }

            thread = _commandThread;
        }

        if (thread is null)
        {
            return true;
        }

        bool ended;
        try
        {
            ended = thread.Stop(() => thread.RunBatch(long.MaxValue, int.MaxValue, _betweenCommandItems ?? (() => { })));
        }
        finally
        {
            // The pacer's hold ends with the stream that produced the frame (GuestFramePacer.Stop resumes the clock),
            // even when the stream failed.
            if (Interlocked.Exchange(ref _framePacer, null) is { } pacer && !pacer.Stop())
            {
                _framePacerLeft = true;
            }
        }

        CancelUncapturedFlips("the command thread stopped");
        return ended;
    }

    // SHARPEMU_MIN_GUEST_FPS (upstream's GuestFramePacer, default 4): the guest clock holds while a frame overruns its budget
    // and it is still being made: by the stream, by the worker that runs what the stream queued, or by the GPU work the blocked
    // stream waits on. Under the GPU process the hold reaches the guest process's clock through GuestClockHold.Forward (split
    // protocol 19).
    private SharpEmu.Libs.VideoOut.GuestFramePacer? _framePacer;

    /// <summary>Whether the frame pacer runs (tests).</summary>
    internal bool FramePacerRunning => Volatile.Read(ref _framePacer) is not null;

    private void StartFramePacer(DeferredCommandThread producer)
    {
        if (SharpEmu.Libs.VideoOut.GuestFramePacer.MinGuestFps <= 0 || _framePacer is not null)
        {
            return;
        }

        _framePacer = SharpEmu.Libs.VideoOut.GuestFramePacer.ForStream(producer,
            SharpEmu.Libs.VideoOut.GuestFramePacer.MinGuestFps, GpuWorkOutstanding);
        Console.Error.WriteLine(FormattableString.Invariant(
            $"[LOADER][INFO] Guest frame pacer: the guest clock holds once a frame takes longer than {1000 / SharpEmu.Libs.VideoOut.GuestFramePacer.MinGuestFps:F0} ms (SHARPEMU_MIN_GUEST_FPS={SharpEmu.Libs.VideoOut.GuestFramePacer.MinGuestFps})"));
    }

    // Committed GPU work not finished yet (read on the pacer's thread: the shared event and the published serial only).
    private bool GpuWorkOutstanding() => !_disposed && SignaledSerial() < Volatile.Read(ref _submittedSerial);

    // Host work for the worker, queued behind the work before it when called on the command thread.
    private bool PostToWorker(Action action,
        SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.GateItemKind kind = SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.GateItemKind.Call)
    {
        if (!OnCommandThread)
        {
            return false;
        }

        _commandThread!.Post(action, kind);
        return true;
    }

    // Host work that only orders GPU commands, queued like PostToWorker without holding the program
    // resolutions of the draws after it. Every non-draw item held them: in Silent Hill's first room
    // two in five items are a barrier or a fragment-write release, and the worker waited about 13% of
    // its time for resolutions the gates kept from starting.
    // SHARPEMU_METAL_V2_UNGATED_BARRIERS=0 holds the resolutions behind them again.
    private static readonly bool UngatedBarriers =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_UNGATED_BARRIERS") != "0";

    // A write the command thread queues (a command-processor write, a fill or copy, an occlusion dump,
    // an end-of-pipe label) names the only bytes it writes, so the draws after it resolve their
    // programs without waiting for it either; a resolution that reads those bytes while the write is
    // still queued is abandoned and done again on the worker (IsOwnedConcurrent).
    // SHARPEMU_METAL_V2_UNGATED_WRITES=0 holds the resolutions behind them again.
    private static readonly bool UngatedWrites =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_UNGATED_WRITES") != "0";

    private bool PostOrderingToWorker(Action action)
    {
        if (!OnCommandThread)
        {
            return false;
        }

        if (UngatedBarriers)
        {
            _commandThread!.PostOrdering(action);
        }
        else
        {
            _commandThread!.Post(action);
        }

        return true;
    }

    // Host work whose result the stream needs: on the command thread it waits for the worker.
    private bool RunOnWorker(Action action,
        [System.Runtime.CompilerServices.CallerMemberName] string member = "",
        [System.Runtime.CompilerServices.CallerLineNumber] int line = 0)
    {
        if (!OnCommandThread)
        {
            return false;
        }

        RunTagged(action, member, line);
        return true;
    }

    // A read the worker answers after everything queued before it.
    private bool ReadOnWorker(ulong address, Span<byte> destination, Func<ulong, byte[], bool> read,
        [System.Runtime.CompilerServices.CallerMemberName] string member = "",
        [System.Runtime.CompilerServices.CallerLineNumber] int line = 0)
    {
        var buffer = new byte[destination.Length];
        var result = false;
        RunTagged(() => result = read(address, buffer), member, line);
        buffer.CopyTo(destination);
        return result;
    }

    // What the called buffers waited for (the command thread's alone, taken by the PERF line).
    private long _callReads;
    private long _callReadQueued;
    private long _callReadLead;
    private long _callReadWaits;
    private long _callReadNamed;
    private long _callReadImages;
    private readonly long[] _callReadHeldBy = new long[4];
    private long _callReadVerified;
    private long _callReadDiffered;
    private int _callReadReports;
    private const int MaxCallReadReports = 8;

    // The first read of a called buffer (SHARPEMU_METAL_V2_CALL_READ_POSITION). The packets are read one by one after it, and
    // each such read finds what the GPU still has to write of its bytes (ReadOnCommandThread), but only once the work that
    // writes them is recorded: a store still in the queue shows nowhere, and the stream would execute what the buffer held
    // before it. So everything queued runs first; it left the worker and the resolving threads without work while this
    // thread read the buffer, and nearly all of it are draws that store nothing.
    //
    // With the switch on, the queue runs up to the last item that may store at an address it does not name (a dispatch, a draw
    // not known to store nothing, a host call; DeferredCommandThread.StorePosition), and as far as before when an item that
    // names its range (a fill, a copy, a command-processor write, a label) touches the buffer, or an image owns its pages,
    // which a queued draw may draw into. What stays queued then can have written none of the buffer, whatever order the
    // stream's own packets ask for. =verify reads the buffer at that point, runs the rest as before and compares.
    bool SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost.TryReadCalledCommands(ulong address, Span<byte> destination, ulong spanBytes, ulong bufferBytes)
    {
        if (!OnCommandThread)
        {
            return ((SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost)this).TryReadGuestOperand(address, destination);
        }

        // Counted with the switch off too: how much would have stayed queued.
        var position = _commandThread!.StorePosition;
        var (queued, behind) = _commandThread.Queued(position);
        var named = _commandThread.HoldsNamedStore(address, bufferBytes);
        var image = !named && _imageCache.MayOwn(address, bufferBytes);
        _callReads++;
        _callReadQueued += queued;
        if (named) _callReadNamed++;
        else if (image) _callReadImages++;
        else
        {
            _callReadLead += behind;
            if (behind != queued)
            {
                _callReadWaits++;
                _callReadHeldBy[(int)_commandThread.LastStoreSource]++;
            }
        }

        var mode = LiveSwitches.CallReadPosition.Value;
        if (mode == 0 || named || image)
        {
            return ((SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost)this).TryReadGuestOperand(address, destination);
        }

        using (SharpEmu.HLE.HostCompileStall.Shared.BeginWorkerWait())
        {
            _commandThread.WaitForPosition(position);
        }

        return mode == 2
            ? VerifyCalledCommands(address, destination, bufferBytes, behind)
            : ReadOnCommandThread(address, destination, wait: true);
    }

    private bool VerifyCalledCommands(ulong address, Span<byte> destination, ulong bufferBytes, long behind)
    {
        // Bytes the recorded work still owes are waited for either way, so only those it does not are compared.
        var early = GC.AllocateUninitializedArray<byte>(checked((int)bufferBytes));
        var readable = !IsOwnedConcurrent(ConcurrentQuery.Word, address, bufferBytes, MetalHostRead.Commands) && _memory.TryRead(address, early);
        var result = ((SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost)this).TryReadGuestOperand(address, destination);
        if (!readable)
        {
            return result;
        }

        _callReadVerified++;
        var owned = IsOwnedConcurrent(ConcurrentQuery.Word, address, bufferBytes, MetalHostRead.Commands);
        var late = GC.AllocateUninitializedArray<byte>(early.Length);
        var at = owned || !_memory.TryRead(address, late) ? -1 : early.AsSpan().CommonPrefixLength(late);
        if (!owned && at == early.Length)
        {
            return result;
        }

        // Owned now and not before: a queued item stored into the buffer. Other bytes: it did and is done, or the guest's
        // CPU wrote them in between, which the report cannot tell apart.
        _callReadDiffered++;
        if (_callReadReports++ < MaxCallReadReports)
        {
            Console.Error.WriteLine(FormattableString.Invariant(
                $"[METAL-V2][CALL-READ-DIFFERED] buffer=0x{address:X}+0x{bufferBytes:X} owned_now={(owned ? 1 : 0)} first_difference={at} left_queued={behind}"));
        }

        return result;
    }

    // behind: called buffers read behind earlier work. queued: the items not run then, all of which the old rule runs first.
    // left: those of them the new rule leaves queued. waits: reads that still wait, by the item they wait for. named, images:
    // reads that run everything because of an item's range or an image's pages.
    internal string TakeCallReadCounters()
    {
        var held = _callReadHeldBy;
        return $"call_reads=[behind:{Interlocked.Exchange(ref _callReads, 0)},queued:{Interlocked.Exchange(ref _callReadQueued, 0)}," +
            $"left:{Interlocked.Exchange(ref _callReadLead, 0)},waits:{Interlocked.Exchange(ref _callReadWaits, 0)}" +
            $"(dispatch:{Interlocked.Exchange(ref held[1], 0)},draw:{Interlocked.Exchange(ref held[2], 0)},call:{Interlocked.Exchange(ref held[3], 0)})," +
            $"named:{Interlocked.Exchange(ref _callReadNamed, 0)},images:{Interlocked.Exchange(ref _callReadImages, 0)}," +
            $"verified:{Interlocked.Exchange(ref _callReadVerified, 0)},differed:{Interlocked.Read(ref _callReadDiffered)}] " +
            SharpEmu.Libs.Gpu.GpuCommands.GpuCommandInterpreter.TakeCallReadOrders();
    }

    // Where the command thread waited for the worker, by caller, for the PERF line.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, long> _syncSites = new();

    private void RunTagged(Action action,
        [System.Runtime.CompilerServices.CallerMemberName] string member = "",
        [System.Runtime.CompilerServices.CallerLineNumber] int line = 0)
    {
        _syncSites.AddOrUpdate($"{member}:{line}", 1, static (_, count) => count + 1);
        // The frame waits for everything queued before the call, as it waits for a pipeline compile (upstream's
        // Vulkan CommandThread.Run scope): a scene that creates and uploads thousands of images keeps it for seconds.
        using var stall = SharpEmu.HLE.HostCompileStall.Shared.BeginWorkerWait();
        _commandThread!.Run(action);
    }

    private string TakeSyncSites()
    {
        var top = _syncSites.ToArray().OrderByDescending(pair => pair.Value).Take(4).ToArray();
        _syncSites.Clear();
        return string.Join(",", top.Select(pair => $"{pair.Key}={pair.Value}"));
    }

    // A polled word a queued DMA fill writes is the fill's word: the fill lands as a command-processor
    // write, which is what the stream reads after it. Silent Hill fills a word and waits on it some
    // 4000 times a second, and each wait ran the whole queue on the worker first, leaving the worker
    // idle until the stream queued again. SHARPEMU_METAL_V2_QUEUED_FILL_READS=0 runs the queue first again.
    private long _queuedFillReads;
    private long _queuedFillImageRefusals;

    private static readonly bool QueuedFillReads =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_QUEUED_FILL_READS") != "0";

    // A polled word (WAIT_REG_MEM) on the command thread, read here: as the stream wrote it when a
    // command-processor write still owes it, else from memory. A label still in flight reads as it was,
    // the wait fails and parks, and lands with the commit the idle stream asks for (RequestIdleCommit)
    // and the completion that wakes the queue. Only bytes an image the GPU drew into owns, whose
    // writeback has to be asked for, go to the worker.
    private bool ReadWaitOperandOnCommandThread(ulong address, Span<byte> destination, bool commitPendingWrite)
    {
        var size = (ulong)destination.Length;
        if (QueuedFillReads && !_imageCache.MayOwn(address, size) && _commandThread!.TryReadQueuedFill(address, destination))
        {
            Interlocked.Increment(ref _queuedFillReads);
            return true;
        }

        if (QueuedFillReads && _imageCache.MayOwn(address, size))
        {
            Interlocked.Increment(ref _queuedFillImageRefusals);
        }

        _commandThread!.WaitForPendingRange(address, size);
        if (_imageCache.MayOwn(address, size) && _imageCache.HasGpuModifiedImageBytes(address, size))
        {
            return ReadOnWorker(address, destination, (at, bytes) => TryReadGuestWaitOperand(at, bytes, commitPendingWrite));
        }

        if (!_memory.TryRead(address, destination))
        {
            return false;
        }

        if (_cpOverlay.Count != 0 &&
            _cpOverlay.Coverage(address, size, _signaledSerialReader ??= SignaledSerial) != MetalOverlayCoverage.None)
        {
            _cpOverlay.Apply(address, destination);
            NotePendingAnswer(address, destination.Length);
        }

        return true;
    }

    // Command memory and polled words on the command thread: bytes a queued fill or copy writes wait
    // for it; bytes an image the GPU drew into, a pending GPU write or a command-processor or label
    // write owns are read by the worker; the rest are read here.
    // SHARPEMU_METAL_V2_CT_READ_REASONS=1 (diagnostic): every two seconds, why the command thread's reads went to
    // the worker: GPU-drawn image bytes, a pending shader store, a pending command-processor write, a pending label.
    private static readonly bool CommandThreadReadReasons =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CT_READ_REASONS") == "1";

    private readonly long[] _ctReadReasons = new long[5];
    private long _ctReadReasonsReported;

    private void NoteCommandThreadReadReason(ulong address, ulong size)
    {
        var image = _imageCache.MayOwn(address, size) && _imageCache.HasGpuModifiedImageBytes(address, size);
        var store = IsGpuWritePendingConcurrent(address, size, read: MetalHostRead.Commands);
        var cp = _cpOverlay.Count != 0 &&
            _cpOverlay.Coverage(address, size, _signaledSerialReader ??= SignaledSerial) != MetalOverlayCoverage.None;
        var label = _labelOverlay.Count != 0 &&
            _labelOverlay.Coverage(address, size, _signaledSerialReader ??= SignaledSerial) != MetalOverlayCoverage.None;
        _ctReadReasons[0]++;
        if (image) _ctReadReasons[1]++;
        if (store) _ctReadReasons[2]++;
        if (cp) _ctReadReasons[3]++;
        if (label) _ctReadReasons[4]++;
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (now - _ctReadReasonsReported >= 2 * System.Diagnostics.Stopwatch.Frequency)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][CT-READS] to_worker={_ctReadReasons[0]} image={_ctReadReasons[1]} store={_ctReadReasons[2]} " +
                $"cp_write={_ctReadReasons[3]} label={_ctReadReasons[4]} last=0x{address:X}+0x{size:X}");
            Array.Clear(_ctReadReasons);
            _ctReadReasonsReported = now;
        }
    }

    private bool ReadOnCommandThread(ulong address, Span<byte> destination, bool wait)
    {
        var size = (ulong)destination.Length;
        _commandThread!.WaitForPendingRange(address, size);
        // The items that wrote the range have run, so a command-processor store among them that lands at completion is
        // owed by now: the worker's read waits for it (TryReadGuest).
        var storeOwed = Volatile.Read(ref _imageCache.PendingCompletionStores) != 0 && CompletionStoresMayOverlap(address, size);
        if (storeOwed || IsOwnedConcurrent(ConcurrentQuery.Word, address, size, MetalHostRead.Commands) || _imageCache.HasStaleHtile(address, size))
        {
            if (CommandThreadReadReasons)
            {
                NoteCommandThreadReadReason(address, size);
            }

            return ReadOnWorker(address, destination, wait
                ? (at, bytes) => TryReadGuest(at, bytes)
                : (at, bytes) => TryReadGuestIfLanded(at, bytes));
        }

        return _memory.TryRead(address, destination);
    }
}
