// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.DsTrace;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The command-stream half of the render host: the packet interpreter's view of the
/// backend. The command translation layer builds its RenderExecutor and
/// ShaderPipelineCache only when one object implements ICommandStreamHost,
/// IRenderHost and IShaderPipelineHost at once, which is why this is a partial of
/// MetalRenderHost rather than a type of its own.
///
/// Everything here runs on the GPU worker thread. Completion is a shared event:
/// a committed command buffer signals its serial, and the completion thread runs
/// the interrupts and flip completions of that submission in order.
/// </summary>
internal sealed partial class MetalRenderHost : ICommandStreamHost
{
    private CommandStreamQueue? _commandStream;
    private AgcExports.CommandStreamTranslation? _translation;
    private IMetalFlipTarget? _flipTarget;
    private long _lastProgressTicks;
    private ulong _submissionsStarted;
    private ulong _endOfPipeRecords;
    private ulong _frameBoundaries;

    private static readonly long _blockedRetryTicks =
        CommandStreamQueue.AllBlockedRetryMilliseconds * System.Diagnostics.Stopwatch.Frequency / 1000L;

    public CommandStreamQueue CommandStream =>
        _commandStream ?? throw Fatal("The Metal command stream has not been created.");

    /// <summary>Creates the interpreter queue and the draw translation over this host.</summary>
    public void InitializeCommandStream(IMetalFlipTarget flipTarget)
    {
        _flipTarget = flipTarget;
        ApplyTranslationSwitches();
        _commandStream = new CommandStreamQueue(this);
        _translation = AgcBackendServices.CreateCommandStreamTranslation(_memory, this);
        _lastProgressTicks = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    ICpuMemory ICommandStreamHost.Memory => _memory;

    public void RunPendingCommands()
    {
        // With the stream on its own thread the worker runs them between its items.
        if (OnCommandThread)
        {
            return;
        }

        if (_relay.HasPendingCommands)
        {
            DrainDraws();
        }

        _relay.RunPendingCommands();
    }

    public void BeginSubmission(int queueId, ulong submissionId, object? geometrySnapshots)
    {
        NoteCommandMemory(queueId, submissionId);
        WalkSubmission(queueId, submissionId);
        if (OnCommandThread)
        {
            // The translation state belongs to the interpreting thread; the command buffer to the worker.
            _submissionsStarted++;
            _translation!.BeginSubmission(queueId, submissionId, geometrySnapshots, CommandStream.GetInterpreter(queueId));
            // A commit and a command buffer: nothing a program resolution reads, so the draws after it do not wait
            // for it (Demon's Souls begins ~190 submissions a frame). Posted in front of the slice's first item, or
            // not at all when the slice posts nothing (DeferredCommandThread.BeginSlice).
            if (LazySliceBegin)
            {
                _commandThread!.BeginSlice(queueId, submissionId);
            }
            else
            {
                PostOrderingToWorker(() => BeginSliceOnWorker(queueId, submissionId));
            }

            return;
        }

        DrainDraws();
        _submissionsStarted++;
        BeginSliceOnWorker(queueId, submissionId);
        _translation!.BeginSubmission(queueId, submissionId, geometrySnapshots, CommandStream.GetInterpreter(queueId));
    }

    // SHARPEMU_METAL_V2_LAZY_SLICE_BEGIN=0 posts every slice's beginning to the worker as it begins, as before. Otherwise
    // the beginning goes in front of the slice's first item, and a slice that posts nothing (a head re-reading a wait
    // that is still unmet: Demon's Souls runs ~750 of ~790 slices a frame that way) costs the worker nothing. What the
    // beginning does only matters to work the slice posts after it: the epochs it bumps are read by later draws and
    // dispatches, the occlusion queue by later draws, the command buffer is opened by any work that needs one, and the
    // overdue commit is checked again after every worker batch and when the stream goes idle (RequestIdleCommit).
    internal static readonly bool LazySliceBegin =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LAZY_SLICE_BEGIN") != "0";

    // A slice's beginning on the worker (DeferredCommandThread.SlicePrologue): the guest CPU's stores before it are new
    // to the bindless heap and the label-staged views, its queue counts the occlusion queries that follow, and an
    // overdue coalesced commit goes out before its work.
    internal void BeginSliceOnWorker(int queueId, ulong submissionId)
    {
        NoteHeapMemoryChanged();
        NoteLabelStagedReadsSubmission();
        NativeOcclusionBeginQueue(queueId);
        var ownBuffer = BeginsItsOwnBuffer(queueId, submissionId);
        NoteStreamSubmission(queueId, submissionId);
        EnterCommandMemory(queueId, submissionId);
        if (ownBuffer)
        {
            CommitSubmissionAfterPresent();
        }
        else
        {
            CommitCoalescedIfOverdue();
        }

        _ = EnsureCommandBuffer();
    }

    // A slice that made progress ends. One that posted nothing has nothing to submit: its flush would only have counted
    // toward the coalescing limits and re-checked the deadline, which the next worker batch checks anyway.
    void ICommandStreamHost.FlushSlice()
    {
        if (LazySliceBegin && OnCommandThread && _commandThread!.SlicePrologueOwed)
        {
            Interlocked.Increment(ref _emptySliceFlushes);
            return;
        }

        ((ICommandStreamHost)this).Flush();
    }

    void ICommandStreamHost.EndSlice()
    {
        if (OnCommandThread)
        {
            _ = _commandThread!.EndSlice();
        }
    }

    private long _emptySliceFlushes;

    // ---- ordering items (SHARPEMU_METAL_V2_MERGE_ORDERING) ----
    //
    // Every acquire (Demon's Souls: ~437 a frame, every one with a cache action) asked the worker for a global barrier
    // and a shader-write release, as two items, one with a delegate made for it. They are one item now, with a cached
    // delegate, and run as before: the barrier, then the release, behind the same work. An acquire, release or cache
    // event whose item would follow one that did at least as much, with nothing posted between them (PostSequence), is
    // left out: the barrier then orders no work the one before it did not, and the release finds no fragment stores
    // pending (RenderRecorder.ReleaseFragmentWrites clears them, and only a draw sets them again). The interpreter's own
    // state (the causal mark of later command-processor writes, the indirect arguments) is set as before either way.
    // SHARPEMU_METAL_V2_MERGE_ORDERING=0 posts the two items again; SHARPEMU_METAL_V2_ELIDE_REPEAT_ORDERING=0 keeps
    // the merge and posts every repeat.
    internal static readonly bool MergeOrderingItems =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_MERGE_ORDERING") != "0";

    internal static readonly bool ElideRepeatOrdering =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ELIDE_REPEAT_ORDERING") != "0";

    private const int OrderBarrier = 1;
    private const int OrderRelease = 2;

    // The PostSequence right after the last ordering item, and what it did; -1 when none.
    private long _orderingPostedAt = -1;
    private int _orderingPostedKind;
    private Action? _orderBarrierAndRelease;
    private long _orderingItems;
    private long _orderingRepeatsElided;

    /// <summary>Ordering items posted and repeats left out (command thread), since the last take.</summary>
    internal (long Posted, long Elided) TakeOrderingCounts() =>
        (Interlocked.Exchange(ref _orderingItems, 0), Interlocked.Exchange(ref _orderingRepeatsElided, 0));

    void ICommandStreamHost.OrderShaderWrites(bool barrier, bool release)
    {
        if (!MergeOrderingItems || !OnCommandThread)
        {
            if (barrier)
            {
                EmitGlobalBarrier();
            }

            if (release)
            {
                ReleaseShaderWrites();
            }

            return;
        }

        var kind = (barrier ? OrderBarrier : 0) | (release ? OrderRelease : 0);
        if (kind == 0)
        {
            return;
        }

        var thread = _commandThread!;
        if (ElidesRepeatOrdering(ElideRepeatOrdering, thread.PostSequence, _orderingPostedAt, kind, _orderingPostedKind,
                thread.SlicePrologueOwed))
        {
            _orderingRepeatsElided++;
            return;
        }

        _ = PostOrderingToWorker(kind switch
        {
            OrderBarrier => _emitGlobalBarrier ??= EmitGlobalBarrier,
            OrderRelease => _releaseShaderWrites ??= ReleaseShaderWrites,
            _ => _orderBarrierAndRelease ??= OrderBarrierAndRelease,
        });
        _orderingItems++;
        _orderingPostedAt = thread.PostSequence;
        _orderingPostedKind = kind;
    }

    private Action? _emitGlobalBarrier;

    /// <summary>
    /// Whether an ordering item (kind: 1 barrier, 2 release, 3 both) is left out: the last item posted was an ordering
    /// item that did at least as much, and nothing was posted since. A slice whose prologue is still owed posts it ahead
    /// of the item, which is something between the two. Pure, so the rule is testable without a command thread.
    /// </summary>
    internal static bool ElidesRepeatOrdering(bool elide, long postSequence, long postedAt, int kind, int postedKind, bool prologueOwed) =>
        elide && postedAt >= 0 && postSequence == postedAt && (kind & ~postedKind) == 0 && !prologueOwed;

    // On the worker: what the two items did, in their order. A release the open pass can hold needs no barrier either:
    // both are decided at one point behind the deferred draws, so the barrier is not recorded for stores the release holds.
    private void OrderBarrierAndRelease()
    {
        if (TryDeferBehindDraws(_orderBarrierAndReleaseNow ??= OrderBarrierAndReleaseNow))
        {
            return;
        }

        DrainDraws();
        OrderBarrierAndReleaseNow();
    }

    private Action? _orderBarrierAndReleaseNow;

    private void OrderBarrierAndReleaseNow()
    {
        if (!_renderEncoder.IsNull && MetalV2Diagnostics.ElideGlobalBarriers && _translation is { } translation && translation.TryHoldRelease())
        {
            _globalBarriersElided++;
            return;
        }

        // The release first: a pass it ends needs no barrier any more. One it leaves open has only vertex stores to order.
        _translation?.ReleaseShaderWrites();
        EmitOrderedGlobalBarrier();
    }

    private Action? _noteHeapMemoryChanged;

    // A label wait or rewind the guest CPU orders its stores against: heap records it wrote before are compared again at
    // the next draw that names their view.
    void ICommandStreamHost.NoteGuestOrderPoint()
    {
        if (OnCommandThread)
        {
            PostOrderingToWorker(_noteHeapMemoryChanged ??= NoteHeapMemoryChanged);
            return;
        }

        NoteHeapMemoryChanged();
    }

    // Nothing to do: the rule that lets dispatches share buffers without an order acts here on the stream's overlap mark
    // alone (DispatchChain.KeepsOverlap), and every packet that counts as a guest sync clears the mark
    // (DispatchOverlap.Keeps). The dispatch behind it takes a barrier against everything before it (OrderGuestDispatch).
    // DispatchChain.NeedsHazardBarrier, which reads the count, decides nothing here: a serial encoder orders its
    // dispatches itself, and in a concurrent one its barrier is the pending one. A rule that did use the count would have
    // to take it when the dispatch is queued, not when it resolves.
    void ICommandStreamHost.NoteGuestSync()
    {
    }

    void ICommandStreamHost.Flush()
    {
        // A commit orders GPU work only: the resolutions of the draws after it are not held for it.
        if (PostOrderingToWorker(() => ((ICommandStreamHost)this).Flush()))
        {
            return;
        }

        DrainDraws();
        _frameBoundaries++;
        FlushStream();
    }

    // A frame boundary is the guest's own suspend point: what the frame recorded goes
    // out now, whatever the coalescing limits say. It is at most one commit a frame.
    void ICommandStreamHost.FlushFrame()
    {
        // The guest reuses the frame's memory once the boundary returns: the frame is recorded first.
        if (RunOnWorker(() => ((ICommandStreamHost)this).FlushFrame()))
        {
            return;
        }

        FlushFrameOnWorker();
    }

    // SHARPEMU_METAL_V2_ASYNC_FLIP (MetalRenderHost.FlipCopy.cs): the boundary's commit is queued behind the
    // frame's work and the queue acknowledges the boundary from the worker once the frame is recorded, so the
    // guest's Done still returns only after it (CommandStreamQueue.WaitDone) while the parser reads on.
    bool ICommandStreamHost.TryDeferFrameBoundary(Action acknowledge)
    {
        if (!AsyncFlip || !OnCommandThread)
        {
            return false;
        }

        _commandThread!.Post(() =>
        {
            FlushFrameOnWorker();
            acknowledge();
        });
        Interlocked.Increment(ref _deferredFrameBoundaries);
        return true;
    }

    void ICommandStreamHost.WaitForPendingFlipCapture() => WaitForPostedFlipCaptures();

    private void FlushFrameOnWorker()
    {
        DrainDraws();
        _frameBoundaries++;
        CommitStream("stream-frame");
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            // Everything the frame recorded is committed: this serial finishes it.
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.OnFrameCommitted(Volatile.Read(ref _submittedSerial));
        }

    }

    // ---- command-buffer coalescing (SHARPEMU_METAL_V2_FLUSH_COALESCE) ----
    //
    // The stream asks for a flush at the end of every guest submission that made progress.
    // Committing there costs the GPU an idle gap per submission (commit-to-schedule latency
    // plus however long the worker takes to record the next buffer), so a Stream flush only
    // marks the buffer as wanting a commit and the commit happens at the first of:
    //  - the stream has nothing else runnable (the worker is about to park anyway);
    //  - the buffer holds enough work (submissions or encoders over the limit);
    //  - the first deferred submission is older than the time limit, checked at every
    //    submission start and at draw/dispatch preparations outside a render pass as well,
    //    so a label a guest spins on is never held for long while the worker keeps recording;
    //  - any other commit cause (present, budget, host wait, completion, poll, labels),
    //    which commits the same buffer and clears the request.

    // When the first deferred Stream flush of the open buffer happened; 0 when none is owed.
    private long _commitWantedSince;
    private int _coalescedSubmissions;
    private long _deferredStreamFlushes;

    /// <summary>The coalescing time limit, in stopwatch ticks (settable for tests, like the hold limits).</summary>
    internal long CoalesceMaxTicks { get; set; } =
        MetalV2Diagnostics.CoalesceMaxMicroseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000L;

    /// <summary>Stream flushes that left the buffer open instead of committing it.</summary>
    public long TakeDeferredStreamFlushes() => Interlocked.Exchange(ref _deferredStreamFlushes, 0);

    /// <summary>
    /// Whether a Stream flush commits now. Pure, so the policy is testable without a device.
    /// </summary>
    internal static bool ShouldCommitStreamFlush(
        bool coalesce,
        bool streamIdle,
        int submissions,
        int encoders,
        long wantedTicks,
        int maxSubmissions,
        int maxEncoders,
        long maxTicks) =>
        !coalesce || streamIdle || submissions >= maxSubmissions || encoders >= maxEncoders ||
        wantedTicks >= maxTicks;

    // ---- holding a coalesced commit for the open render pass (SHARPEMU_METAL_V2_FLUSH_HOLD_PASS) ----
    //
    // A commit ends the open render pass: Metal passes do not span command buffers. Demon's
    // Souls keeps drawing into the same targets across submissions, and a commit made only
    // because a coalescing limit was reached stored and reloaded the whole attachment set there
    // (~0.64 ms of GPU a frame). Such a commit is held while a pass is open and made at the
    // first commit point with none open, or once the first deferred flush is older than the
    // hold limit. Only the limits are held: a stream with nothing runnable, labels owed to a
    // polling guest, completions, host waits and flips commit as before.
    //
    // Demon's Souls records its G-buffer pass for longer than the hold limit, so nearly every
    // flush that still ended a pass there was a capped hold (flush_hold capped 47 of end_flush
    // 48), and the union passes those ends cut short missed (union_miss flush). The limit is
    // there so the GPU does not run dry while the worker records: while it still runs a buffer
    // committed earlier, holding longer leaves it no idler, so the hold lasts past the limit
    // until that buffer completes, up to SHARPEMU_METAL_V2_FLUSH_HOLD_BUSY_US
    // (flush_hold=[busy]; SHARPEMU_METAL_V2_FLUSH_HOLD_BUSY=0 commits at the limit again). The
    // TBDR line's end_flush_by=[...] says which commits ended passes, and union_miss names the
    // same causes for the union passes they ended (flush-stream-capped and so on).

    /// <summary>Whether limit-reached Stream commits wait for the open pass to end.</summary>
    internal bool HoldFlushForPass { get; set; } = MetalV2Diagnostics.HoldFlushForPass;

    /// <summary>Whether a held commit outlasts the hold limit while the GPU runs earlier work.</summary>
    internal bool HoldFlushWhileGpuBusy { get; set; } = MetalV2Diagnostics.HoldFlushWhileGpuBusy;

    /// <summary>Test seam: the stream always has more runnable work (as with a command thread).</summary>
    internal bool AssumeStreamBusy { get; set; }

    /// <summary>Test seam: what the busy-GPU hold reads instead of the shared event.</summary>
    internal bool? AssumeGpuBusy { get; set; }

    /// <summary>The hold limit and the busy-GPU limit, in stopwatch ticks (settable for tests).</summary>
    internal long HoldFlushTicks { get; set; } =
        MetalV2Diagnostics.HoldFlushMaxMicroseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000L;

    internal long HoldFlushBusyTicks { get; set; } =
        MetalV2Diagnostics.HoldFlushBusyMaxMicroseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000L;

    private long _commitsHeldForPass;
    private long _heldCommitsCapped;
    private long _commitsHeldForBusyGpu;

    // Why the commit being made was made, when a Stream flush made it; FlushCommandBuffer takes it.
    private string? _streamCommitReason;

    // The flush that is ending encoders, for the pass-end breakdown; null outside FlushCommandBuffer.
    private string? _passEndFlushReason;
    private readonly Dictionary<string, long> _passEndFlushReasons = new();

    private string FormatHeldCommits()
    {
        var (held, capped) = TakeHeldCommits();
        return $"held:{held},capped:{capped},busy:{TakeBusyHeldCommits()},queued:{TakeQueuedGpuHeldCommits()}";
    }

    internal (long Held, long Capped) TakeHeldCommits() =>
        (Interlocked.Exchange(ref _commitsHeldForPass, 0), Interlocked.Exchange(ref _heldCommitsCapped, 0));

    /// <summary>Commits held past the hold limit because the GPU still ran earlier work.</summary>
    internal long TakeBusyHeldCommits() => Interlocked.Exchange(ref _commitsHeldForBusyGpu, 0);

    /// <summary>Which commits ended a render pass: reason:count, most first.</summary>
    internal string TakePassEndFlushReasons()
    {
        if (_passEndFlushReasons.Count == 0)
        {
            return string.Empty;
        }

        var text = string.Join(",", _passEndFlushReasons.OrderByDescending(pair => pair.Value).Select(pair => $"{pair.Key}:{pair.Value}"));
        _passEndFlushReasons.Clear();
        return text;
    }

    // A commit is ending the open pass: counted under the reason FlushCommandBuffer was given.
    private void NotePassEndFlush()
    {
        ref var count = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(
            _passEndFlushReasons, _passEndFlushReason ?? "other", out _);
        count++;
    }

    private static string FlushReasonName(MetalFlushCause why) => why switch
    {
        MetalFlushCause.Stream => "stream",
        MetalFlushCause.Labels => "labels",
        MetalFlushCause.Completion => "completion",
        MetalFlushCause.Present => "present",
        MetalFlushCause.Budget => "budget",
        MetalFlushCause.WaitGpu => "wait-gpu",
        MetalFlushCause.WaitUncommitted => "wait-uncommitted",
        MetalFlushCause.Poll => "poll",
        MetalFlushCause.Transient => "transient",
        MetalFlushCause.GpuDry => "gpu-dry",
        _ => "other",
    };

    // A Stream flush commits, for this reason (detail: which limit, for stream_by; the reason when null).
    private void CommitStream(string reason, string? detail = null)
    {
        _streamCommitReason = reason;
        NoteStreamCommit(detail ?? reason);
        FlushCommandBuffer(MetalFlushCause.Stream);
    }

    private readonly Dictionary<string, long> _streamCommitReasons = new();

    private void NoteStreamCommit(string reason)
    {
        ref var count = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(
            _streamCommitReasons, reason, out _);
        count++;
    }

    /// <summary>
    /// Every Stream commit by what made it, most first: stream-submissions, stream-encoders and stream-age (the limit
    /// reached with no pass open), stream-overdue, stream-dry (CommitWantedWhenGpuDry), stream-after-present (SubmissionBuffersAfterPresent), stream-capped, stream-idle, stream-frame. Worker thread.
    /// </summary>
    internal string TakeStreamCommitReasons()
    {
        if (_streamCommitReasons.Count == 0)
        {
            return string.Empty;
        }

        var text = string.Join(",", _streamCommitReasons.OrderByDescending(pair => pair.Value).Select(pair => $"{pair.Key}:{pair.Value}"));
        _streamCommitReasons.Clear();
        return text;
    }

    // ---- what counts toward the submission limit (SHARPEMU_METAL_V2_FLUSH_COUNT_SUBMISSIONS) ----
    //
    // The stream flushes at the end of every slice that made progress, and a guest submission that waits on labels runs
    // as several slices: Demon's Souls made ~184 Stream flushes a frame for 39 guest submissions, so the limit of 8
    // "submissions" was ~1.6 guest submissions, and the buffer was committed ~21 times a frame. A flush now counts once
    // per guest submission (queue and submission id) in the open buffer; a resumed slice of one already counted does
    // not count again. SHARPEMU_METAL_V2_FLUSH_COALESCE_SUBMISSIONS keeps its default of 8 and now means guest
    // submissions, as its name says. SHARPEMU_METAL_V2_FLUSH_COUNT_SUBMISSIONS=0 counts every flush again. A flush with
    // no slice begun (a host that does not call BeginSubmission, a test) counts as before.
    internal static readonly bool CountGuestSubmissions =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_FLUSH_COUNT_SUBMISSIONS") != "0";

    internal bool CountsGuestSubmissions { get; set; } = CountGuestSubmissions;

    // The slice the worker is in (BeginSliceOnWorker), and per queue the submission counted last in the open buffer
    // (valid while its stamp is the buffer's).
    private int _streamQueue = -1;
    private ulong _streamSubmission;
    private readonly ulong[] _countedSubmission = new ulong[CommandStreamQueue.QueueCount];
    private readonly ulong[] _countedStamp = new ulong[CommandStreamQueue.QueueCount];
    private ulong _countStamp = 1;
    private long _sliceFlushesNotCounted;

    /// <summary>Stream flushes of a guest submission the open buffer had counted already, since the last take.</summary>
    internal long TakeSliceFlushesNotCounted() => Interlocked.Exchange(ref _sliceFlushesNotCounted, 0);

    // Worker: a slice of this submission begins.
    internal void NoteStreamSubmission(int queueId, ulong submissionId)
    {
        _streamQueue = queueId;
        _streamSubmission = submissionId;
    }

    // Worker: whether this Stream flush adds a submission to the open buffer's count.
    private bool CountsTowardSubmissionLimit()
    {
        var queue = _streamQueue;
        if (!CountsGuestSubmissions || (uint)queue >= (uint)_countedSubmission.Length)
        {
            return true;
        }

        if (_countedStamp[queue] == _countStamp && _countedSubmission[queue] == _streamSubmission)
        {
            _sliceFlushesNotCounted++;
            return false;
        }

        _countedStamp[queue] = _countStamp;
        _countedSubmission[queue] = _streamSubmission;
        return true;
    }

    // Worker: the open buffer was committed (whatever the cause); the next one counts from zero.
    private void ResetSubmissionCount()
    {
        _coalescedSubmissions = 0;
        _countStamp++;
    }

    // ---- the age limit while the GPU has a buffer queued (SHARPEMU_METAL_V2_FLUSH_HOLD_QUEUED) ----
    //
    // The age limit (SHARPEMU_METAL_V2_FLUSH_COALESCE_US) is there so the GPU does not run dry while the worker records
    // and a label is not held long. While two or more committed buffers have not completed, the GPU has one running and
    // at least one more queued behind it: a commit now would only join the queue, its work starts no sooner, and the
    // GPU cannot run dry before the queued buffer completes. So an age-limit commit with no pass open waits while that
    // holds, up to SHARPEMU_METAL_V2_FLUSH_HOLD_BUSY_US after the first deferred flush, and is made at the first check
    // after the GPU is down to its last buffer (every flush, every slice's beginning, every worker batch, the idle stream).
    // A pass open is the pass hold's case (HoldForOpenPass). The submission and encoder limits commit as before.
    // flush_hold=[queued:N] counts the holds. SHARPEMU_METAL_V2_FLUSH_HOLD_QUEUED=0 commits at the age limit again.
    internal static readonly bool DefaultHoldAgeWhileGpuQueued =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_FLUSH_HOLD_QUEUED") != "0";

    internal bool HoldAgeWhileGpuQueued { get; set; } = DefaultHoldAgeWhileGpuQueued;

    /// <summary>Test seam: committed buffers not completed yet, instead of the serials.</summary>
    internal ulong? AssumeBuffersInFlight { get; set; }

    private long _commitsHeldForQueuedGpu;

    internal long TakeQueuedGpuHeldCommits() => Interlocked.Exchange(ref _commitsHeldForQueuedGpu, 0);

    /// <summary>
    /// Whether an age-limit commit with no pass open waits because the GPU has a buffer queued behind the one it runs.
    /// Pure, so the policy is testable without a device.
    /// </summary>
    internal static bool HoldsAgeCommitForQueuedGpu(bool hold, ulong buffersInFlight, long wantedTicks, long maxTicks) =>
        hold && buffersInFlight >= 2 && wantedTicks < maxTicks;

    private ulong BuffersInFlight()
    {
        if (AssumeBuffersInFlight is { } assumed)
        {
            return assumed;
        }

        var submitted = Volatile.Read(ref _submittedSerial);
        var completed = CompletedSerial;
        return submitted > completed ? submitted - completed : 0;
    }

    // Which limit a Stream flush reached, for stream_by; null when none.
    private static string? LimitReached(int submissions, int encoders, long wantedTicks, int maxSubmissions, int maxEncoders, long maxTicks) =>
        submissions >= maxSubmissions ? "stream-submissions"
        : encoders >= maxEncoders ? "stream-encoders"
        : wantedTicks >= maxTicks ? "stream-age"
        : null;

    /// <summary>
    /// Whether a commit a coalescing limit asks for waits for the open render pass. Pure, so the
    /// policy is testable without a device.
    /// </summary>
    internal static bool HoldsCommitForPass(bool hold, bool coalesce, bool passOpen, long wantedTicks, long maxTicks) =>
        hold && coalesce && passOpen && wantedTicks < maxTicks;

    /// <summary>
    /// Whether a commit past the hold limit still waits for the open pass because the GPU runs a
    /// buffer committed earlier. Pure, like HoldsCommitForPass.
    /// </summary>
    internal static bool HoldsCommitForBusyGpu(bool holdBusy, bool gpuBusy, long wantedTicks, long busyMaxTicks) =>
        holdBusy && gpuBusy && wantedTicks < busyMaxTicks;

    private enum PassHold
    {
        None,     // no pass open, or holding is off: commit
        Held,     // within the hold limit
        HeldBusy, // past it, while the GPU runs earlier work
        Capped,   // past every limit: commit, ending the pass
    }

    // A limit was reached with the first deferred flush this old: whether the commit waits.
    private PassHold HoldForOpenPass(bool coalesce, long wantedTicks)
    {
        var passOpen = !_renderEncoder.IsNull;
        if (!HoldFlushForPass || !coalesce || !passOpen)
        {
            return PassHold.None;
        }

        if (HoldsCommitForPass(HoldFlushForPass, coalesce, passOpen, wantedTicks, HoldFlushTicks))
        {
            return PassHold.Held;
        }

        // Read last: past the hold limit only, and it may ask the shared event.
        return HoldFlushWhileGpuBusy && wantedTicks < HoldFlushBusyTicks &&
            HoldsCommitForBusyGpu(HoldFlushWhileGpuBusy, GpuRunsEarlierWork(), wantedTicks, HoldFlushBusyTicks)
            ? PassHold.HeldBusy
            : PassHold.Capped;
    }

    // Whether a committed buffer has not completed yet.
    private bool GpuRunsEarlierWork() =>
        AssumeGpuBusy ?? Volatile.Read(ref _submittedSerial) > CompletedSerial;

    private void NoteHeld(PassHold hold)
    {
        if (hold == PassHold.Held)
        {
            _commitsHeldForPass++;
        }
        else
        {
            _commitsHeldForBusyGpu++;
        }
    }

    private void FlushStream()
    {
        if (_commandBuffer.IsNull)
        {
            // Nothing is open, so there is nothing to commit or to owe.
            return;
        }

        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_commitWantedSince == 0)
        {
            _commitWantedSince = now;
        }

        if (CountsTowardSubmissionLimit())
        {
            _coalescedSubmissions++;
        }

        var coalesce = MetalV2Diagnostics.CoalesceFlushes;
        var limits = ShouldCommitStreamFlush(
            coalesce, streamIdle: false, _coalescedSubmissions, _encodersInBuffer, now - _commitWantedSince,
            MetalV2Diagnostics.CoalesceMaxSubmissions, MetalV2Diagnostics.CoalesceMaxEncoders, CoalesceMaxTicks);
        string? detail = null;
        // Read only when the cheaper limits leave the decision open, or a limit would end the
        // open pass: it takes the queue lock. With a producer, an empty packet queue can still
        // have many worker items behind this flush. Its ordered idle callback commits after
        // those items; testing the producer queue here would commit each parsed submission.
        bool StreamIdle() => !UsesCommandThread && !AssumeStreamBusy && !(_commandStream?.HasUnblockedPending ?? false);
        string? reason = null;
        if (!limits)
        {
            reason = StreamIdle() ? "stream-idle" : null;
        }
        else
        {
            var hold = HoldForOpenPass(coalesce, now - _commitWantedSince);
            switch (hold)
            {
                case PassHold.Held or PassHold.HeldBusy:
                    reason = StreamIdle() ? "stream-idle" : null;
                    if (reason is null)
                    {
                        NoteHeld(hold);
                    }

                    break;
                case PassHold.Capped:
                    _heldCommitsCapped++;
                    reason = "stream-capped";
                    break;
                default:
                    detail = !coalesce ? "stream-uncoalesced" : LimitReached(
                        _coalescedSubmissions, _encodersInBuffer, now - _commitWantedSince,
                        MetalV2Diagnostics.CoalesceMaxSubmissions, MetalV2Diagnostics.CoalesceMaxEncoders, CoalesceMaxTicks);
                    if (detail == "stream-age" &&
                        HoldsAgeCommitForQueuedGpu(HoldAgeWhileGpuQueued, BuffersInFlight(), now - _commitWantedSince, HoldFlushBusyTicks))
                    {
                        reason = StreamIdle() ? "stream-idle" : null;
                        detail = null;
                        if (reason is null)
                        {
                            _commitsHeldForQueuedGpu++;
                        }

                        break;
                    }

                    reason = "stream-limit";
                    break;
            }
        }

        if (reason is not null)
        {
            CommitStream(reason, detail);
            return;
        }

        // A commit would have been legal here, so a write fence covers everything recorded.
        PlantWriteFenceIfWanted();
        Interlocked.Increment(ref _deferredStreamFlushes);
    }

    /// <summary>Commits the buffer a deferred Stream flush left open, if one is owed.</summary>
    internal void CommitCoalescedFlush()
    {
        if (_commitWantedSince != 0)
        {
            CommitStream("stream-idle");
        }
    }

    // The time limit, checked where the worker is between packets and outside a resource
    // preparation: a submission start and a draw or dispatch about to prepare.
    private void CommitCoalescedIfOverdue()
    {
        if (_commitWantedSince == 0)
        {
            return;
        }

        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        var wanted = now - _commitWantedSince;
        if (wanted < CoalesceMaxTicks)
        {
            if (WantedCommitGoesToDryGpu(CommitWantedWhenGpuDry, !_renderEncoder.IsNull, _recordedCommands) &&
                GpuRanDry(now, Volatile.Read(ref _submittedSerial)))
            {
                CommitStream("stream-dry");
            }

            return;
        }

        var hold = HoldForOpenPass(MetalV2Diagnostics.CoalesceFlushes, wanted);
        if (hold is PassHold.Held or PassHold.HeldBusy)
        {
            NoteHeld(hold);
            return;
        }

        if (hold == PassHold.Capped)
        {
            _heldCommitsCapped++;
        }
        else if (HoldsAgeCommitForQueuedGpu(HoldAgeWhileGpuQueued, BuffersInFlight(), wanted, HoldFlushBusyTicks))
        {
            _commitsHeldForQueuedGpu++;
            return;
        }

        CommitStream(hold == PassHold.Capped ? "stream-capped" : "stream-overdue");
    }

    // The time limit is there to gather work while the GPU has some. A GPU that has finished everything committed waits out
    // the limit with nothing to do: in a large game, whose guest flushes thousands of times a second and whose worker takes
    // long over a few dozen dispatches, a fifth of the frame. So a buffer the guest has flushed goes to such a GPU at the
    // next look, unless a pass is open (the hold and the dry bars below are for that). How often that can happen is
    // bounded by the GPU: it is dry again only once the buffer has run.

    /// <summary>
    /// Whether a commit the guest's flush asked for goes to a GPU that has run dry before the time limit: 0 never, 1 with
    /// a draw or dispatch in the buffer, 2 whatever it holds (labels, copies). Pure, so testable without a device.
    /// </summary>
    internal static bool WantedCommitGoesToDryGpu(int mode, bool passOpen, long recordedCommands) =>
        !passOpen && (mode == 2 || mode == 1 && recordedCommands > 0);

    internal int CommitWantedWhenGpuDry { get; set; } = SharpEmu.HLE.Diagnostics.LiveSwitches.CommitWantedWhenGpuDry.Value;

    // ---- committing when the GPU has run dry (SHARPEMU_METAL_V2_COMMIT_WHEN_GPU_DRY) ----
    //
    // A commit is wanted only once the guest flushes, so between two guest flushes the open buffer
    // just grows, even with the GPU idle. Demon's Souls records its G-buffer pass from ~14 to ~33 ms
    // into the frame and the guest flushes inside it rarely: the GPU finished the depth prepass at
    // 18.4 ms and sat idle until 23.1 with ~4 ms of G-buffer draws recorded, and again from 31.8 to
    // 33.9, and from the G-buffer on it works without a gap up to the label that releases the next
    // frame, so that idle time is frame time. So a draw or dispatch about to prepare (where the
    // Budget commit already ends an open pass) commits the open buffer when the GPU has finished
    // everything committed and the buffer holds enough work to pay for the split: the open pass,
    // ended there, resumes in the next buffer with its attachments loaded, as after a capped commit.
    //
    // The bars (GpuDryVerdict): a floor of draws and dispatches since the last commit, so a dry GPU
    // does not turn into a command buffer every few draws; and recording time since the buffer's
    // first command (the proxy for the GPU work it holds: in that trace the first G-buffer part took
    // 8.4 ms to record and 8.7 ms of GPU) of at least a floor plus a share of what the split costs,
    // the open pass's attachment bytes stored and loaded once more at a GPU rate per MB. With the
    // defaults a 1024x1024 depth-only pass splits after ~0.7 ms of recording, the 68 MB G-buffer set
    // after ~3.8 ms. A commit held because the GPU is busy is untouched (the GPU is not dry then);
    // one held for the open pass within the hold limit is made here once the bars are met.
    //
    // The dry test reads the completion hint, which the completion handler keeps current; with no
    // handler bound (completions polled), the shared event itself at most every 50 microseconds while
    // the hint shows work in flight, so a draw never pays a native call on its own.

    internal enum GpuDryVerdict
    {
        Commit,
        TooFewCommands,
        TooLittleForSplit,
    }

    /// <summary>
    /// Whether a buffer the GPU waits for is committed now, given what it recorded since the last
    /// commit and the bytes the open pass would store and reload. Pure, so testable without a device.
    /// </summary>
    internal static GpuDryVerdict GpuDryVerdictFor(
        long commands, long recordedTicks, long passAttachmentBytes,
        long minCommands, long minTicks, long splitTicksPerMb, int splitPercent)
    {
        if (commands < minCommands)
        {
            return GpuDryVerdict.TooFewCommands;
        }

        // Ending the pass stores its attachments and resuming it loads them: twice the bytes.
        var splitTicks = 2.0 * passAttachmentBytes / 1_000_000.0 * splitTicksPerMb * splitPercent / 100.0;
        return recordedTicks >= minTicks + splitTicks ? GpuDryVerdict.Commit : GpuDryVerdict.TooLittleForSplit;
    }

    /// <summary>Whether the worker commits the open buffer for a GPU that has run dry.</summary>
    internal bool CommitWhenGpuDry { get; set; } = SharpEmu.HLE.Diagnostics.LiveSwitches.CommitWhenGpuDry.Value != 0;

    internal long GpuDryMinCommands { get; set; } = SharpEmu.HLE.Diagnostics.LiveSwitches.GpuDryMinCommands.Value;

    internal long GpuDryMinTicks { get; set; } =
        GpuDryTicks(SharpEmu.HLE.Diagnostics.LiveSwitches.GpuDryMinMicroseconds.Value);

    private static long GpuDryTicks(int microseconds) => microseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000L;

    internal long GpuDrySplitTicksPerMb { get; set; } =
        MetalV2Diagnostics.GpuDrySplitMicrosecondsPerMb * System.Diagnostics.Stopwatch.Frequency / 1_000_000L;

    internal int GpuDrySplitPercent { get; set; } = MetalV2Diagnostics.GpuDrySplitPercent;

    private static readonly long GpuDryPollTicks = System.Diagnostics.Stopwatch.Frequency / 20_000;

    // When the open buffer's recording began (the preparation after its first command); 0 when not yet.
    private long _gpuDryRecordSince;
    private long _gpuDryPolledTicks;
    private long _gpuDryCommits;
    private long _gpuDryRefusedCommands;
    private long _gpuDryRefusedSplit;

    // The dry spell (submitted serial + 1) each bar last refused, so a refusal counts once per spell.
    private ulong _gpuDryCommandsRefusedSpell;
    private ulong _gpuDrySplitRefusedSpell;

    internal (long Commits, long RefusedCommands, long RefusedSplit) TakeGpuDryCommits() =>
        (Interlocked.Exchange(ref _gpuDryCommits, 0), Interlocked.Exchange(ref _gpuDryRefusedCommands, 0),
         Interlocked.Exchange(ref _gpuDryRefusedSplit, 0));

    private string FormatGpuDryCommits()
    {
        var (commits, commands, split) = TakeGpuDryCommits();
        return $"gpu_dry=[commits:{commits},refused_commands:{commands},refused_split:{split}]";
    }

    // Whether everything committed has completed, reading the shared event at most every GpuDryPollTicks.
    private bool GpuRanDry(long now, ulong submitted)
    {
        if (AssumeGpuBusy is { } busy)
        {
            return !busy;
        }

        if (_completions is not { } completions)
        {
            return false;
        }

        if (completions.CompletedHint >= submitted)
        {
            return true;
        }

        // Every committed buffer carries the completion handler when one is bound, and the handler
        // publishes the event's value to the hint: the hint is then as current as a read would be.
        if (completions.WantsCompletionHandler || now - _gpuDryPolledTicks < GpuDryPollTicks)
        {
            return false;
        }

        _gpuDryPolledTicks = now;
        return ReadCompletedSerial(useCompletedSnapshot: false) >= submitted;
    }

    // A draw or dispatch is about to prepare: commits the open buffer if the GPU waits for it.
    private void CommitIfGpuDry()
    {
        if (!CommitWhenGpuDry || _commandBuffer.IsNull || _recordedCommands == 0)
        {
            return;
        }

        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_gpuDryRecordSince == 0)
        {
            _gpuDryRecordSince = now;
            return;
        }

        var submitted = Volatile.Read(ref _submittedSerial);
        if (!GpuRanDry(now, submitted))
        {
            return;
        }

        var verdict = GpuDryVerdictFor(
            _recordedCommands, now - _gpuDryRecordSince, !_renderEncoder.IsNull ? _openPassAttachmentBytes : 0,
            GpuDryMinCommands, GpuDryMinTicks, GpuDrySplitTicksPerMb, GpuDrySplitPercent);
        var spell = submitted + 1;
        switch (verdict)
        {
            case GpuDryVerdict.TooFewCommands:
                if (_gpuDryCommandsRefusedSpell != spell)
                {
                    _gpuDryCommandsRefusedSpell = spell;
                    _gpuDryRefusedCommands++;
                }

                return;
            case GpuDryVerdict.TooLittleForSplit:
                if (_gpuDrySplitRefusedSpell != spell)
                {
                    _gpuDrySplitRefusedSpell = spell;
                    _gpuDryRefusedSplit++;
                }

                return;
        }

        _gpuDryCommits++;
        FlushCommandBuffer(MetalFlushCause.GpuDry);
    }

    void ICommandStreamHost.FlushAndWait()
    {
        if (RunOnWorker(() => ((ICommandStreamHost)this).FlushAndWait()))
        {
            return;
        }

        DrainDraws();
        if (!FlushAndWaitForGpuLanded(MetalWaitReason.CommandProcessor))
        {
            throw RefuseUnlandedSynchronize(MetalWaitReason.CommandProcessor);
        }
    }

    public void SynchronizeGpu()
    {
        if (RunOnWorker(SynchronizeGpu))
        {
            return;
        }

        DrainDraws();
        _imageCache.FlushAllGpuWrites();
        // A stop that cuts the wait short leaves the GPU's writes unlanded: the data share read after it, or the label
        // published as the work's end, would say otherwise. Refused like a read of the bytes themselves.
        if (!FlushAndWaitForGpuLanded(MetalWaitReason.Synchronize))
        {
            throw RefuseUnlandedSynchronize(MetalWaitReason.Synchronize);
        }
    }

    // Posted after every completed submission. The draws and dispatches after it may resolve their programs before it
    // runs (ParallelProgramPrefetch.LooksAheadOfCollects): on the worker it tells the prefetch whether it did anything
    // such a resolution may have read, and those that began before it are then refused (NoteCollect). An effect is any
    // deferred draw it ran or anything MetalImageCache.Collect reports (an image released, single-copy work).
    public void RunGarbageCollector()
    {
        if (PostToWorker(RunGarbageCollector, SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.GateItemKind.Collect))
        {
            return;
        }

        var drained = _translation is { HasPendingDraws: true };
        DrainDraws();
        // Before the collection, which may release one of them.
        var published = _imageCache.PublishSmallLinearGpuWrites() != 0;
        var collected = _imageCache.Collect() || published;
        _translation?.Prefetch?.NoteCollect(effect: drained || collected);
    }

    // SHARPEMU_TRACE_GDS=1: the first data share fills and copies, offsets and guest addresses.
    private static readonly bool TraceGds = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_GDS") == "1";
    private int _tracedGds;

    private void TraceGdsTransfer(string what)
    {
        if (TraceGds && Interlocked.Increment(ref _tracedGds) <= 600)
            Console.Error.WriteLine($"[METAL-V2][GDS] {what}");
    }

    // SHARPEMU_TRACE_DMA_RANGE=<lo>-<hi> (hex): guest memory fills and copies whose destination
    // overlaps the range, as the data share trace prints them.
    private static readonly (ulong Low, ulong High) TraceDmaRange = ParseTraceDmaRange(
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_DMA_RANGE"));

    private static (ulong, ulong) ParseTraceDmaRange(string? text)
    {
        var parts = (text ?? string.Empty).Split('-');
        return parts.Length == 2 &&
            ulong.TryParse(parts[0].Replace("0x", string.Empty), System.Globalization.NumberStyles.HexNumber, null, out var low) &&
            ulong.TryParse(parts[1].Replace("0x", string.Empty), System.Globalization.NumberStyles.HexNumber, null, out var high)
            ? (low, high)
            : (0, 0);
    }

    private void TraceDmaTransfer(ulong destination, ulong size, string what)
    {
        if (TraceDmaRange.High != 0 && destination < TraceDmaRange.High && TraceDmaRange.Low < destination + size &&
            Interlocked.Increment(ref _tracedGds) <= 600)
            Console.Error.WriteLine($"[METAL-V2][DMA] {what}");
    }

    public void FillBuffer(ulong address, ulong size, uint value, bool isGds)
    {
        if (OnCommandThread)
        {
            _commandThread!.PostRange(() => FillBuffer(address, size, value, isGds), address, isGds ? 0 : size, UngatedWrites);
            return;
        }

        DrainDraws();
        if (size == 0)
        {
            return;
        }

        if (isGds)
        {
            TraceGdsTransfer($"fill gds=0x{address:X} size=0x{size:X} value=0x{value:X}");
            if (address > MetalGuestMemory.GdsBytes || size > MetalGuestMemory.GdsBytes - address)
            {
                throw Fatal($"The GDS fill range is outside the buffer: offset=0x{address:X} size=0x{size:X}.");
            }

            if (TryFillGdsOnGpu(address, size, value))
            {
                return;
            }

            // The data share is a shared-storage buffer, so the host fill is visible to
            // the GPU without a transfer; a shader write to it is ordered by Metal.
            SynchronizeGpu();
            var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(
                _guestMemory.GdsWords().Slice((int)address, (int)size));
            words.Fill(value);
            return;
        }

        TraceDmaTransfer(address, size, $"fill mem=0x{address:X} size=0x{size:X} value=0x{value:X}");
        FillGuestMemory(address, size, value);
        // After the fill, which ends what earlier fills of the words said.
        NoteHtileFill(address, size, value);
    }

    public void CopyBuffer(ulong destination, ulong source, ulong size, bool destinationIsGds, bool sourceIsGds)
    {
        if (OnCommandThread)
        {
            _commandThread!.PostRange(
                () => CopyBuffer(destination, source, size, destinationIsGds, sourceIsGds), destination, destinationIsGds ? 0 : size, UngatedWrites);
            return;
        }

        DrainDraws();
        if (size == 0)
        {
            return;
        }

        if (destinationIsGds && sourceIsGds)
        {
            throw Fatal($"A GDS-to-GDS copy is not supported: destination=0x{destination:X} source=0x{source:X} size=0x{size:X}.");
        }

        if (!destinationIsGds && !sourceIsGds)
        {
            TraceDmaTransfer(destination, size, $"copy mem=0x{source:X} -> mem=0x{destination:X} size=0x{size:X}");
            CopyGuestMemory(destination, source, size);
            return;
        }

        TraceGdsTransfer(sourceIsGds
            ? $"copy gds=0x{source:X} -> mem=0x{destination:X} size=0x{size:X}"
            : $"copy mem=0x{source:X} -> gds=0x{destination:X} size=0x{size:X}");
        if (sourceIsGds
                ? source > MetalGuestMemory.GdsBytes || size > MetalGuestMemory.GdsBytes - source
                : destination > MetalGuestMemory.GdsBytes || size > MetalGuestMemory.GdsBytes - destination)
        {
            throw Fatal(
                $"The GDS copy is outside the buffer: destination=0x{destination:X} source=0x{source:X} size=0x{size:X} from_gds={sourceIsGds}.");
        }

        if (TryCopyGdsOnGpu(destination, source, size, destinationIsGds))
        {
            return;
        }

        SynchronizeGpu();
        var gds = _guestMemory.GdsWords();
        if (sourceIsGds)
        {

            var watch = _guard?.Begin(destination, size, "gds-copy") ?? -1;
            var wrote = StoreGuest(destination, gds.Slice((int)source, (int)size));
            _guard?.End(watch);
            if (!wrote)
            {
                throw Fatal($"The GDS copy cannot write guest memory: address=0x{destination:X16} size=0x{size:X}.");
            }

            _imageCache.InvalidateMemory(destination, size);
            return;
        }

        if (destination > MetalGuestMemory.GdsBytes || size > MetalGuestMemory.GdsBytes - destination)
        {
            throw Fatal($"The GDS copy destination is outside the buffer: offset=0x{destination:X} size=0x{size:X}.");
        }

        if (!TryReadGuest(source, gds.Slice((int)destination, (int)size)))
        {
            throw Fatal($"The GDS copy cannot read guest memory: address=0x{source:X16} size=0x{size:X}.");
        }
    }

    public void ReadGds(Span<uint> destination, uint wordOffset, uint wordCount)
    {
        if (OnCommandThread)
        {
            var words = new uint[destination.Length];
            RunTagged(() => ReadGds(words, wordOffset, wordCount));
            words.CopyTo(destination);
            return;
        }

        DrainDraws();
        SynchronizeGpu();
        GlobalDataShare.ReadWords(_guestMemory.GdsWords(), destination, wordOffset, wordCount);
    }

    // A label is published after the work it reports, as the hardware publishes it. The
    // GPU writes it itself where the packet sits in the stream, so no completion and no
    // flush are needed for the bytes; only an interrupt or a flip, which the host has to
    // deliver, still waits for the shared event — and that completion then also carries
    // the label whenever the GPU could not write it.
    public void RecordEndOfPipe(in EndOfPipeWrite write)
    {
        if (OnCommandThread)
        {
            var queued = write;
            // A label writes its destination and nothing else a program resolution reads.
            var labelBytes = write.Destination == 0 ? 0UL : (ulong)EndOfPipeLabelBytes(write.Kind);
            _commandThread!.PostLabel(() =>
            {
                if (PendingLabelsVisible && EndOfPipeLabelBytes(queued.Kind) != 0)
                {
                    CommandStream.UpdatePendingLabelTick(queued.Destination, SubmissionSerial);
                }

                RecordEndOfPipe(in queued);
            }, write.Destination, labelBytes == 0 ? 0 : Math.Max(sizeof(ulong), labelBytes), UngatedWrites);
            return;
        }

        // Behind deferred draws the label waits in their queue, as on the command thread: it lands
        // after their work either way, and the drain records it with the serial it rides.
        if (MetalV2Diagnostics.DeferEndOfPipe)
        {
            var deferred = write;
            if (TryDeferBehindDraws(() =>
                {
                    if (PendingLabelsVisible && EndOfPipeLabelBytes(deferred.Kind) != 0)
                    {
                        CommandStream.UpdatePendingLabelTick(deferred.Destination, SubmissionSerial);
                    }

                    RecordEndOfPipe(in deferred);
                }, write.Destination, write.Destination == 0 ? 0 : Math.Max(sizeof(ulong), (ulong)EndOfPipeLabelBytes(write.Kind))))
            {
                return;
            }
        }

        DrainDraws();
        using var endOfPipeScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandEndOfPipe);
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            NoteEndOfPipeForOverlapDiagnostic(in write);
        }

        if (SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuWrite is { } note)
        {
            NoteEndOfPipeForRecorder(note, in write);
        }

        _endOfPipeRecords++;
        // Recorded ahead of the label, so its bytes land before the guest is told the
        // work is done.
        _imageCache.PublishLinearGpuWrites();
        // A label into a stencil plane its depth image still owes: the stencil goes out first, ahead of the label however
        // it lands (an encoded copy, or the CPU store at completion below), and the plane goes stale
        // (MetalImageCache.StencilPlaneWrites.cs). Off a plane this is one lock-free span test.
        if (EndOfPipeLabelBytes(write.Kind) is var planeLabelBytes and not 0 && DefersEndOfPipeLabel(write.Kind) &&
            write.Destination != 0 && (ulong)planeLabelBytes <= ulong.MaxValue - write.Destination)
        {
            _imageCache.PublishUnderGpuWrite(write.Destination, (ulong)planeLabelBytes);
        }

        var label = write;
        var eventId = write.EventId;
        var contextId = write.ContextId;
        var requestId = write.FlipRequestId;
        var encoded = TryEncodeEndOfPipeLabel(in write);
        if (write.Landing is { } landing)
        {
            RecordLanding(landing);
        }

        if (SharpEmu.HLE.Diagnostics.FrameTrace.On)
        {
            var now = System.Diagnostics.Stopwatch.GetTimestamp();
            SharpEmu.HLE.Diagnostics.FrameTrace.Record(SharpEmu.HLE.Diagnostics.FrameTraceKind.Label, now, now, write.Destination, write.Value,
                _submissionSerial, sub: encoded ? (byte)1 : (byte)0);
        }

        if (DsTrace.Gpu && DsTrace.Armed)
        {
            // DSTRACE §4.7 LENC. deferred: 0 copy encoded at the packet, 1 copy deferred to
            // the next encoder boundary, 2 not encoded (published by the interpreter or a completion).
            DsTrace.Emit(DsEv.LENC, encoded ? _dsLabelSerial : _submissionSerial, write.Destination, write.Value,
                encoded ? _dsLabelDeferred : 2UL, (ulong)write.Kind);
        }
        if (EndOfPipeTrace && !encoded)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][EOP] host kind={write.Kind} address=0x{write.Destination:X16} value=0x{write.Value:X16} " +
                $"deferred={DefersEndOfPipeLabel(write.Kind)} event={write.EventId} flip={write.FlipRequestId}" +
                ClockSamplingTrace(in write));
        }

        // A label the GPU could not write is owed until its completion publishes it, and
        // while one is owed every later label waits behind it (see OrderedEndOfPipe).
        CompletionStore? owed = null;
        var lazy = false;
        if (!encoded && EndOfPipeLabelBytes(write.Kind) is var owedBytes and not 0 && DefersEndOfPipeLabel(write.Kind))
        {
            // A clock owed here is sampled again by its completion (ClockSampling).
            label = write with { ReferenceClock = SamplesClockAtCompletion(in write) };
            lazy = RidesNextCommit(label.ReferenceClock);
            owed = OweCompletionStore(write.Destination, (ulong)owedBytes, label.ReferenceClock);
            // As for a label the GPU writes: a DCC claim standing over it is read again.
            _imageCache.ForgetStandingDccClaims(write.Destination, (ulong)owedBytes);
        }
        else
        {
            label = write with { ReferenceClock = false };
        }

        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled &&
            RecordEndOfPipeForOverlapProbe(in write, in label, encoded, owed))
        {
            return;
        }

        switch (write.Kind)
        {
            case EndOfPipeWriteKind.InterruptOnly:
            case EndOfPipeWriteKind.Interrupt32:
            case EndOfPipeWriteKind.Interrupt64:
            case EndOfPipeWriteKind.InterruptWriteBack32:
            case EndOfPipeWriteKind.InterruptWriteBack64:
                ListCompletionStore(owed, QueueCompletion(() =>
                {
                    if (owed is not null) PublishHostLabel(in label, owed);
                    TriggerInterrupt(eventId, contextId);
                }));
                break;
            case EndOfPipeWriteKind.Flip:
            case EndOfPipeWriteKind.FlipWithWrite32:
                NoteFlipSerialForEarlyLabels();
                ListCompletionStore(owed, QueueCompletion(() =>
                {
                    if (owed is not null) PublishHostLabel(in label, owed);
                    VideoOutBackendServices.CompleteFlipOnGpu(requestId);
                    MetalV2Presenter.SignalFlipPacer();
                }));
                NoteFlipRecordedIfEligible(requestId);
                break;
            case EndOfPipeWriteKind.FlipWithInterruptWriteBack32:
                NoteFlipSerialForEarlyLabels();
                ListCompletionStore(owed, QueueCompletion(() =>
                {
                    if (owed is not null) PublishHostLabel(in label, owed);
                    VideoOutBackendServices.CompleteFlipOnGpu(requestId);
                    MetalV2Presenter.SignalFlipPacer();
                    TriggerInterrupt(eventId, 0);
                }));
                NoteFlipRecordedIfEligible(requestId);
                break;
            case EndOfPipeWriteKind.GdsWrite32:
                RecordEndOfPipeGdsWrite(in write);
                break;
            case EndOfPipeWriteKind.AtomicAdd32:
                RecordEndOfPipeAtomicAdd(in write);
                break;
            default:
                // A plain label or clock write has no interrupt behind it, but it is
                // still an end-of-pipe write: the guest polls it to learn that the work
                // recorded before it has finished, and reuses what that work reads once
                // it sees it. The GPU writing it needs nothing further; a label outside
                // every window has to be published by a completion, which costs a flush.
                if (owed is not null)
                {
                    ListCompletionStore(owed, QueueCompletion(() => PublishHostLabel(in label, owed),
                        lazy ? (label.Destination, EndOfPipeLabelBytes(label.Kind)) : null,
                        probeRange: (label.Destination, EndOfPipeLabelBytes(label.Kind))));
                }

                break;
        }
    }

    // SHARPEMU_FRAME_OVERLAP_PROBE=1 (unguarded, measurement only). Refuses the open frame for an
    // end-of-pipe write the probe cannot publish before the GPU finishes it, and records a flip with
    // its label and interrupt published by the probe while the flip's own GPU completion stays at the
    // real completion (flip ahead tells video-out about the flip). True when the flip was recorded here.
    private bool RecordEndOfPipeForOverlapProbe(in EndOfPipeWrite write, in EndOfPipeWrite label, bool encoded, CompletionStore? owed)
    {
        var probe = _overlapProbe!;
        if (write.Kind == EndOfPipeWriteKind.GdsWrite32)
        {
            probe.Refuse(SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapRefusal.GdsStore, write.Destination);
        }
        else if (label.ReferenceClock || (encoded && EndOfPipeLabelBytes(write.Kind) != 0))
        {
            // A clock sampled at completion, or a label the GPU writes itself: its value is the GPU's.
            probe.Refuse(SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapRefusal.GpuValued, write.Destination);
        }

        if (write.Kind is not (EndOfPipeWriteKind.Flip or EndOfPipeWriteKind.FlipWithWrite32 or
            EndOfPipeWriteKind.FlipWithInterruptWriteBack32))
        {
            return false;
        }

        probe.NoteFlip();
        NoteFlipSerialForEarlyLabels();
        var published = label;
        var requestId = write.FlipRequestId;
        var eventId = write.EventId;
        var interrupt = write.Kind == EndOfPipeWriteKind.FlipWithInterruptWriteBack32;
        ListCompletionStore(owed, QueueCompletion(() =>
        {
            if (owed is not null) PublishHostLabel(in published, owed);
            if (interrupt) TriggerInterrupt(eventId, 0);
        }, atRealCompletion: () =>
        {
            VideoOutBackendServices.CompleteFlipOnGpu(requestId);
            MetalV2Presenter.SignalFlipPacer();
        }, probeRange: (published.Destination, EndOfPipeLabelBytes(published.Kind))));
        NoteFlipRecordedIfEligible(requestId);
        return true;
    }

    /// <summary>The interpreter leaves end-of-pipe GDS stores to this host (RecordEndOfPipeGdsWrite).</summary>
    public bool WritesGdsAtEndOfPipe => true;

    /// <summary>
    /// An end-of-pipe GDS store: the words are copied out of the data share where the packet
    /// sits in the stream, after the work that wrote them, instead of the worker waiting for
    /// the GPU and copying them itself. Where the GPU cannot write the destination, or an
    /// older label is still owed by a completion, a completion copies them in order instead.
    /// </summary>
    private void RecordEndOfPipeGdsWrite(in EndOfPipeWrite write)
    {
        var bytes = (ulong)write.GdsWordCount * sizeof(uint);
        var source = (ulong)write.GdsWordOffset * sizeof(uint);
        if (bytes == 0)
        {
            return;
        }

        if (source > MetalGuestMemory.GdsBytes || bytes > MetalGuestMemory.GdsBytes - source ||
            write.Destination == 0 || bytes > ulong.MaxValue - write.Destination)
        {
            throw Fatal(
                $"An end-of-pipe GDS store is out of range: gds=0x{source:X}+0x{bytes:X} address=0x{write.Destination:X16}.");
        }

        if (GpuTimedLabels && MayEncodeLabelOnGpu(OrderedEndOfPipe, Volatile.Read(ref _owedHostLabels)))
        {
            var destination = _guestMemory.ResolveWritable(write.Destination, bytes);
            if (destination.IsValid)
            {
                var copy = new DeferredLabelCopy(
                    _guestMemory.GdsBuffer, source, destination.Buffer, destination.Offset, (int)bytes, write.Destination);
                _ = EncodeOrderedCopy(in copy, write.Destination, null, 0,
                    MetalGpuWriteOrigin.EndOfPipeLabel, "eop gds", null, bytes, sourceIsFinal: false);
                Interlocked.Increment(ref _gpuTimedLabels);
                return;
            }
        }

        var destinationAddress = write.Destination;
        var wordOffset = write.GdsWordOffset;
        var wordCount = write.GdsWordCount;
        var store = OweCompletionStore(destinationAddress, bytes);
        _imageCache.ForgetStandingDccClaims(destinationAddress, bytes);
        ListCompletionStore(store, QueueCompletion(() => LandOwedStore(store, () =>
        {
            var words = new uint[wordCount];
            GlobalDataShare.ReadWords(_guestMemory.GdsWords(), words, wordOffset, wordCount);
            if (!StoreGuest(destinationAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(words)))
            {
                throw Fatal(
                    $"An end-of-pipe GDS store cannot write guest memory: address=0x{destinationAddress:X16} bytes={bytes}.");
            }
        }, () => _commandStream?.NotifyGuestMemoryWritten(destinationAddress, bytes)),
            probeRange: (destinationAddress, (int)bytes)));
    }

    /// <summary>
    /// RELEASE_MEM data select 7: the add happens once the work before it has finished, from
    /// that work's completion, and like an owed label it keeps later labels behind it.
    /// </summary>
    // Every end-of-pipe write for the frame recorder: with its value where the packet gave it, as a range where the GPU will.
    private static void NoteEndOfPipeForRecorder(SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuWriteNote note, in EndOfPipeWrite write)
    {
        if (write.Destination == 0)
        {
            return;
        }

        var bytes = EndOfPipeLabelBytes(write.Kind);
        if (write.Kind == EndOfPipeWriteKind.GdsWrite32)
        {
            note(write.Destination, (ulong)write.GdsWordCount * sizeof(uint), SharpEmu.HLE.GpuMemory.OverlapWrite.EopGpuValued);
        }
        else if (write.Kind == EndOfPipeWriteKind.AtomicAdd32 || IsClockLabel(in write))
        {
            note(write.Destination, (ulong)Math.Max(bytes, sizeof(uint)), SharpEmu.HLE.GpuMemory.OverlapWrite.EopGpuValued);
        }
        else if (bytes != 0)
        {
            Span<byte> value = stackalloc byte[sizeof(ulong)];
            System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(value, write.Value);
            SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuValue?.Invoke(write.Destination, value[..Math.Min((int)bytes, sizeof(ulong))]);
        }
    }

    // SHARPEMU_DIAG_FRAME_OVERLAP=1: the destination of every end-of-pipe write, and the ones an
    // overlapped frame could not publish early (GDS stores, GPU-valued clock samples, atomic adds).
    private static void NoteEndOfPipeForOverlapDiagnostic(in EndOfPipeWrite write)
    {
        var bytes = (ulong)EndOfPipeLabelBytes(write.Kind);
        var origin = SharpEmu.HLE.GpuMemory.OverlapWrite.EopDestination;
        switch (write.Kind)
        {
            case EndOfPipeWriteKind.GdsWrite32:
                SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteRefusal(gds: true);
                bytes = (ulong)write.GdsWordCount * sizeof(uint);
                origin = SharpEmu.HLE.GpuMemory.OverlapWrite.EopGpuValued;
                break;
            case EndOfPipeWriteKind.AtomicAdd32:
                SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteEndOfPipeAtomicAdd(write.Destination);
                bytes = sizeof(uint);
                origin = SharpEmu.HLE.GpuMemory.OverlapWrite.EopGpuValued;
                break;
            default:
                if (IsClockLabel(in write))
                {
                    SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteRefusal(gds: false);
                    origin = SharpEmu.HLE.GpuMemory.OverlapWrite.EopGpuValued;
                }

                break;
        }

        if (write.Destination != 0 && bytes != 0)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteGpuWrite(write.Destination, bytes, origin);
        }
    }

    private void RecordEndOfPipeAtomicAdd(in EndOfPipeWrite write)
    {
        if (!DefersEndOfPipeLabel(EndOfPipeWriteKind.AtomicAdd32))
        {
            // The interpreter added as it parsed the packet.
            return;
        }

        var address = write.Destination;
        var addend = (uint)write.Value;
        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled &&
            _gpuWrites.WrittenSince(address, sizeof(uint), _overlapProbe!.OpenFrameFirstSerial))
        {
            _overlapProbe.Refuse(SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapRefusal.AtomicIntoWriteSet, address);
        }

        // The add reads the word where it lands: what an image over it holds goes out ahead (PublishUnderCompletionStore).
        var store = OweCompletionStore(address, sizeof(uint));
        _imageCache.ForgetStandingDccClaims(address, sizeof(uint));
        ListCompletionStore(store, QueueCompletion(() => LandOwedStore(store, () =>
        {
            if (!SharpEmu.Libs.Gpu.GpuCommands.Packets.AtomicMemoryPacket.TryAdd32(_memory, address, addend))
            {
                throw Fatal($"An end-of-pipe atomic add cannot update guest memory: address=0x{address:X16}.");
            }
        }, () => _commandStream?.NotifyGuestMemoryWritten(address, sizeof(uint))),
            probeRange: (address, sizeof(uint))));
    }

    /// <summary>
    /// Encodes a label's bytes into the command buffer where its packet sits, so the GPU
    /// writes the guest window itself once it reaches them.
    /// </summary>
    /// <remarks>
    /// This is what the label means: the work recorded before it has finished. Handing the
    /// bytes to a completion says the same thing but costs a command buffer flush per label
    /// and then waits for the host to be told the submission finished, which on a title that
    /// writes a label per render pass was measured at 24 fps down to 9.5. A copy from a
    /// staging ring into the window has neither cost: blit encoders run in the order they
    /// were created, after the encoders of the work the label reports, which is the same
    /// ordering the untracked windows already rely on everywhere else on this host.
    ///
    /// The bytes land when the command buffer is committed, so the label is recorded as GPU
    /// work: a command processor read of those bytes waits for the submission, and the
    /// worker commits what it has before it parks (<see cref="FlushPendingLabelWrites"/>).
    /// </remarks>
    private bool TryEncodeEndOfPipeLabel(in EndOfPipeWrite write)
    {
        var bytes = EndOfPipeLabelBytes(write.Kind);
        if (bytes == 0)
        {
            // A GDS write was copied where the data share lives, and an interrupt or a
            // bare flip carries no payload at all.
            return false;
        }

        if (write.Destination == 0 || (ulong)bytes > ulong.MaxValue - write.Destination)
        {
            throw Fatal(
                $"An end-of-pipe label has an invalid range: address=0x{write.Destination:X16} bytes={bytes}.");
        }

        if (!GpuTimedLabels || !DefersEndOfPipeLabel(write.Kind))
        {
            // The interpreter published these bytes as it parsed the packet.
            return false;
        }

        if (SamplesClockAtCompletion(in write))
        {
            // The GPU would copy the clock as it was parsed; only the completion of the work
            // before it knows when that work finished (ClockSampling).
            return false;
        }

        if (!MayEncodeLabelOnGpu(OrderedEndOfPipe, Volatile.Read(ref _owedHostLabels)))
        {
            // An older label is still owed by a completion. Written by the GPU now, this one
            // would land first, and a guest that reuses memory on the newer signal then has
            // the older label land in it. Its completion is queued behind the owed one's.
            Interlocked.Increment(ref _orderedHostLabels);
            CountClockForcedLabel();
            return false;
        }

        var destination = _guestMemory.ResolveWritable(write.Destination, (ulong)bytes);
        if (!destination.IsValid)
        {
            Interlocked.Increment(ref _labelsWithoutWindow);
            return false;
        }

        var staging = _guestMemory.Allocate((ulong)bytes, sizeof(ulong), out var payload);
        if (!staging.IsValid)
        {
            return false;
        }

        Span<byte> value = stackalloc byte[sizeof(ulong)];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(value, write.Value);
        value[..bytes].CopyTo(payload);

        var copy = new DeferredLabelCopy(
            staging.Buffer, staging.Offset, destination.Buffer, destination.Offset, bytes, write.Destination,
            CpuVisible: !LabelBarrierByCacheAction || WritesBackForCpu(write.Kind), Kind: LabelCopyKind.EndOfPipe);
        var serial = EncodeOrderedCopy(in copy, write.Destination,
            CommandProcessorWriteHistory.Enabled ? GpuClobberDiagnostics.LandedKind(write.Kind) : null,
            bytes == sizeof(uint) ? (uint)write.Value : write.Value,
            MetalGpuWriteOrigin.EndOfPipeLabel, "eop label", null, (ulong)bytes);
        Interlocked.Increment(ref _gpuTimedLabels);

        // The resource materializer reads the label as written until it lands (LabelOverlay).
        NoteEndOfPipeLabelPending(write.Destination, value[..bytes], serial);
        if (EndOfPipeTrace)
        {
            var address = write.Destination;
            var kind = write.Kind;
            var labelValue = write.Value;
            var queued = System.Diagnostics.Stopwatch.GetTimestamp();
            Console.Error.WriteLine(
                $"[METAL-V2][EOP] encode kind={kind} address=0x{address:X16} bytes={bytes} " +
                $"value=0x{labelValue:X16} serial={serial}" + ClockSamplingTrace(in write));
            _completions.Enqueue(serial, () => Console.Error.WriteLine(
                $"[METAL-V2][EOP] landed address=0x{address:X16} serial={serial} waited_ms=" +
                ((System.Diagnostics.Stopwatch.GetTimestamp() - queued) * 1000.0 / System.Diagnostics.Stopwatch.Frequency)
                    .ToString("F1", System.Globalization.CultureInfo.InvariantCulture)));
        }
        return true;
    }

    /// <summary>
    /// Encodes a copy into guest memory where the stream has reached, the way a label's bytes
    /// are: at once between encoders, or at the next encoder boundary while a render pass or
    /// a compute encoder is open. Either way it lands after every write recorded before it
    /// and before every one recorded after it. Returns the submission that carries it.
    /// </summary>
    /// <remarks>
    /// A deferred copy lands after every draw or dispatch recorded into the same encoder
    /// after it, not only the ones before it. A store the command processor makes and a
    /// later draw then reads on the GPU - a WRITE_DATA into a buffer a shader reads - is
    /// read before the bytes land, and a shader store to those bytes is overwritten by them.
    /// So a draw or dispatch that binds a copy's bytes - a buffer, indirect arguments, a
    /// texture over the guest window - ends the open encoder first (OrderAfterDeferredCopies,
    /// MetalImageCache.OrderWindowViewAfterHeldWrites). A compute encoder stays open over
    /// copies too, because the encoder split it avoids is the frame's largest GPU cost, but
    /// a dispatch that binds a copy's bytes ends it first (OrderAfterDeferredCopies): a
    /// compute queue writes a table and dispatches over it at once, and GTA V's bounds
    /// pass atomically updates the bytes its WRITE_DATA has just initialised. What reads the
    /// bytes at parse time is not affected (MetalPendingWriteOverlay), nor is an image made
    /// from them: the write invalidates it, and the upload that replaces it is a transfer,
    /// which ends the encoder and lands the copies first (a window view, which has no upload,
    /// lands them at its bind).
    /// SHARPEMU_METAL_V2_DEFER_COMPUTE_COPIES=0 ends the compute encoder for every copy again.
    /// </remarks>
    private ulong EncodeOrderedCopy(
        in DeferredLabelCopy copy,
        ulong guestAddress,
        string? landedKind,
        ulong landedValue,
        MetalGpuWriteOrigin origin,
        string profileWhat,
        string? profileKind,
        ulong profileBytes,
        bool sourceIsFinal = true) =>
        EncodeOrderedCopies(new ReadOnlySpan<DeferredLabelCopy>(in copy), guestAddress, landedKind, landedValue,
            origin, profileWhat, profileKind, profileBytes, sourceIsFinal);

    /// <summary>
    /// <see cref="EncodeOrderedCopy"/> for several copies recorded back to back: they take the
    /// same place in the stream, in the order given, with nothing between them. A diagnostic
    /// <paramref name="landedKind"/> describes one copy, so it goes with a single one.
    /// </summary>
    private ulong EncodeOrderedCopies(
        ReadOnlySpan<DeferredLabelCopy> copies,
        ulong guestAddress,
        string? landedKind,
        ulong landedValue,
        MetalGpuWriteOrigin origin,
        string profileWhat,
        string? profileKind,
        ulong profileBytes,
        bool sourceIsFinal = true,
        bool deferStableGpuResult = false,
        bool noteAsOneRange = false)
    {
        ulong serial;
        foreach (ref readonly var copy in copies)
        {
            // A staged label read over the same window bytes through another guest address is filled again.
            NoteLabelStagedReadsCopy(in copy);
            // What the host still owes guest memory under the store goes out ahead of it, so it cannot land over the
            // store later: the HTile words of rendered depth, generated now instead of at the next read
            // (MetalImageCache.Htile.cs), and the stencil a pass wrote into a plane (MetalImageCache.StencilPlaneWrites.cs);
            // for an end-of-pipe label (RELEASE_MEM) too. Either is recorded here, before the path below is chosen, so the
            // store lands after it whichever way it goes: in the open compute encoder (the generation shares it or ended the
            // encoders), held to a boundary or the commit, or in a transfer of its own. A generation reads the depth
            // texture, so a pass still rendering it ends first, as it does for a read (FlushGpuWrites). Off a stale HTile
            // and a plane this is two lock-free span tests.
            // An image over the store that cannot keep the rest of its texture once these bytes go stale in it (below) is
            // written back too, or it would lose what it had not published; one more lock-free test off every image's pages.
            _imageCache.PublishUnderGpuWrite(copy.GuestAddress, (ulong)copy.Bytes);
        }

        // A copy whose source later work in the same encoder may still change (the GDS a
        // pixel or compute shader appends to) cannot wait for the boundary: it would copy
        // what that later work left there.
        // A GPU-produced snapshot may wait for its producer encoder to end, but must
        // never be read on the CPU for label replay before that producer has executed.
        if (sourceIsFinal && TryEncodeCommandProcessorWritesInEncoder(copies))
        {
            // A plain command-processor write lands where it was recorded, as a dispatch in the open compute encoder.
            serial = SubmissionSerial;
            if (DsTrace.Gpu)
            {
                _dsLabelDeferred = 0;
            }
        }
        else if ((sourceIsFinal || deferStableGpuResult) &&
            (LabelsAtCommit ||
             (MetalV2Diagnostics.DeferLabelWrites && !_renderEncoder.IsNull) ||
             (DefersCopiesInCompute && !_computeEncoder.IsNull)))
        {
            // Held to the commit, the copies need a command buffer to land in.
            if (LabelsAtCommit)
            {
                EnsureCommandBuffer();
            }

            // Four bytes are not worth a framebuffer. Ending the open pass to copy them
            // stores and reloads every attachment, which at 3840x2160 is tens of
            // megabytes for a label the guest polls, so the copy waits for the next
            // boundary between encoders instead — one the frame reaches anyway. It then
            // lands after more work than the packet named, and a label that lands late
            // still only ever says that the work before it has finished. A compute
            // encoder is held open the same way: ending it per copy split each frame
            // into ~114 encoders, and the gaps between them outcost the dispatches.
            HoldLabelCopies(copies);
            Interlocked.Add(ref _deferredLabelWrites, copies.Length);
            NoteRecordedWork();
            serial = SubmissionSerial;
            if (DsTrace.Gpu)
            {
                _dsLabelDeferred = 1;
            }
        }
        else
        {
            // A copy that cannot wait lands after the held ones: copies land in stream order.
            if (LabelsAtCommit && _deferredLabelCopies.Count != 0)
            {
                OrderAfterDeferredCopies(0, ulong.MaxValue, LabelLandCause.CannotWait);
            }

            var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.EndOfPipeLabel);
            EncodeLabelCopies(context.CommandBuffer, copies);

            // Beginning the transfer marked this submission as carrying GPU work, which is
            // what keeps a completion queued behind it — the interrupt of this same packet
            // — from running inline ahead of the bytes.
            if (context.WantsEncodedLabels)
            {
                context.ProfileEncoded(profileKind is null
                    ? $"{profileWhat} bytes={profileBytes}"
                    : $"{profileWhat} {profileKind} bytes={profileBytes}");
            }
            serial = context.SubmissionSerial;
            if (DsTrace.Gpu)
            {
                _dsLabelDeferred = 0;
            }
        }

        if (DsTrace.Gpu)
        {
            _dsLabelSerial = serial;
        }

        if (sourceIsFinal)
        {
            KeepLabelReplays(copies, serial);
        }

        // A command processor polling these bytes suspends until something says they
        // changed, and the only thing that knows is the completion of this submission. The
        // worker reports completions when it next flushes, which is never while every head
        // is suspended, so one wake per submission is queued here: it costs no flush, and
        // without it a poll waits out the blocked-retry timer instead of a millisecond.
        if (_labelWakeSerial != serial)
        {
            _labelWakeSerial = serial;
            var settleReplays = LabelReplayEnabled && _completions.WantsCompletionHandler;
            _completions.Enqueue(serial, () =>
            {
                if (settleReplays)
                {
                    // A failed submission released to the completion queue has its labels written here, in serial
                    // order with its stores, host labels and interrupts (SettleLabelReplaysOnCompletion).
                    SettleLabelReplaysOnCompletion(serial);
                }

                if (DsTrace.Gpu)
                {
                    DsNoteLabelsLanded(serial);
                }

                _commandStream?.NotifyCompletedGpuTick(serial);
            });
        }

        if (landedKind is not null && CommandProcessorWriteHistory.Enabled)
        {
            // SHARPEMU_GPU_CLOBBER_DIAG / SHARPEMU_CP_HISTORY: the bytes are in guest memory once this serial completes.
            var bytes = copies[0].Bytes;
            _completions.Enqueue(serial, () => CommandProcessorWriteHistory.Record(
                -1, guestAddress, bytes, landedValue, landedKind, deferred: true));
        }

        if (noteAsOneRange && copies.Length > 1)
        {
            // Copies the caller made into one small run (an occlusion dump's blocks): the image cache,
            // the overlays and the write ranges each take the run once, which also keeps them from
            // holding a record per block. The few bytes between the copies are noted with them: the
            // note over them can only make a read wait or an image reload that did not need to. The
            // two overlays are not: a pending store into the bytes between the copies still speaks for
            // them, so each copy's own bytes are forgotten and nothing wider.
            var low = ulong.MaxValue;
            var high = 0UL;
            using (SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
                SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.WriteNoteOverlays))
            {
                foreach (ref readonly var copy in copies)
                {
                    low = Math.Min(low, copy.GuestAddress);
                    high = Math.Max(high, copy.GuestAddress + (ulong)copy.Bytes);
                    _cpOverlay.ForgetRecordedWrite(copy.GuestAddress, (ulong)copy.Bytes);
                    _labelOverlay.ForgetRecordedWrite(copy.GuestAddress, (ulong)copy.Bytes);
                }
            }

            if (origin != MetalGpuWriteOrigin.EndOfPipeLabel)
            {
                _imageCache.InvalidateMemoryFromGpu(low, high - low);
            }
            else
            {
                _imageCache.InvalidateImagesUnderGpuLabel(low, high - low);
                _imageCache.ForgetStandingDccClaims(low, high - low);
            }

            using (SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
                SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandCpBookkeeping))
            {
                NoteGuestMemoryWriteBeyondOverlays(low, high - low, origin);
            }

            _pendingLabelWrites += (ulong)copies.Length;
            return serial;
        }

        foreach (ref readonly var copy in copies)
        {
            if (origin != MetalGpuWriteOrigin.EndOfPipeLabel)
            {
                _imageCache.InvalidateMemoryFromGpu(copy.GuestAddress, (ulong)copy.Bytes);
            }
            else
            {
                // A label re-arms no DCC claim, and one standing over it is read again. An image over it goes stale there.
                _imageCache.InvalidateImagesUnderGpuLabel(copy.GuestAddress, (ulong)copy.Bytes);
                _imageCache.ForgetStandingDccClaims(copy.GuestAddress, (ulong)copy.Bytes);
            }

            using (SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
                SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandCpBookkeeping))
            {
                _ringValue = sourceIsFinal ? RingValueOf(in copy) : null;
                NoteHeldCopyWrite(copy.GuestAddress, (ulong)copy.Bytes, origin);
                _ringValue = null;
            }

            _pendingLabelWrites++;
        }

        return serial;
    }

    /// <summary>
    /// Writes command-processor bytes so they land in record order with the deferred labels:
    /// copied by the GPU where the stream has reached, or - when the GPU cannot write them,
    /// or a label is still owed by a completion - published by a completion behind it.
    /// </summary>
    internal bool QueueCommandProcessorWrites { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_QUEUE_CP_WRITES") != "0";

    // The hops below are their own methods so the worker's own calls build no closure: a lambda
    // over the parameters makes the compiler allocate its capture at entry of the method that holds it.
    private void PostCommandProcessorWrite(ulong address, byte[] queued, string kind, bool causal)
    {
        if (QueueCommandProcessorWrites)
        {
            // Reads overlapping this queued write wait until the worker installed
            // its overlay. Unrelated packets can continue; prefetch's non-draw gate
            // still orders future resource reads after the write.
            _commandThread!.PostWrite(() => RecordCommandProcessorWrite(address, queued, kind, causal, queued), address, queued, UngatedWrites);
        }
        else
        {
            RunTagged(() => RecordCommandProcessorWrite(address, queued, kind, causal, queued), nameof(RecordCommandProcessorWrite));
        }
    }

    // A caller that cannot tell whether the write is causal (a DMA fill staged as a write, a test) gets the causal path.
    public void RecordCommandProcessorWrite(ulong address, ReadOnlySpan<byte> source, string kind) =>
        RecordCommandProcessorWrite(address, source, kind, causal: true);

    public void RecordCommandProcessorWrite(ulong address, ReadOnlySpan<byte> source, string kind, bool causal) =>
        RecordCommandProcessorWrite(address, source, kind, causal, owned: null);

    // owned: source's own array, which the caller hands over (the command thread's queued copy): a write the GPU
    // cannot make lands from it, not from another copy (upstream b13a98086, "Post owned store data without copying it
    // again").
    private void RecordCommandProcessorWrite(ulong address, ReadOnlySpan<byte> source, string kind, bool causal, byte[]? owned)
    {
        if (OnCommandThread)
        {
            if (source.IsEmpty) return;
            if (address == 0 || (ulong)source.Length > ulong.MaxValue - address)
                throw Fatal($"A command-processor write has an invalid range: address=0x{address:X16} bytes={source.Length}.");
            PostCommandProcessorWrite(address, source.ToArray(), kind, causal);
            return;
        }

        DrainDraws();
        if (source.IsEmpty)
        {
            return;
        }

        if (address == 0 || (ulong)source.Length > ulong.MaxValue - address)
        {
            throw Fatal($"A command-processor write has an invalid range: address=0x{address:X16} bytes={source.Length}.");
        }

        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteGpuWrite(address, (ulong)source.Length, SharpEmu.HLE.GpuMemory.OverlapWrite.CpWrite);
        }

        SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuValue?.Invoke(address, source);

        if (TryPublishEarlyLabel(address, source, kind, causal))
        {
            return;
        }

        if (TryEncodeCommandProcessorWrite(address, source, kind, causal))
        {
            Interlocked.Increment(ref _gpuTimedCommandProcessorWrites);
            return;
        }

        Interlocked.Increment(ref _hostCommandProcessorWrites);
        // The store lands on the CPU when this submission completes, but the PS5 makes it before any later packet of the
        // stream reads its bytes (upstream stores it at the packet, GpuCommandInterpreter.WriteBytes). So the cache is told
        // here (OweCompletionStore): what the images over the bytes hold goes out ahead of the store and none owns them
        // while it is owed, and as for a GPU-copied store the images go stale over them, a DCC claim is re-armed and a
        // window view's memos stop holding (InvalidateMemoryFromGpu). Every later reader of the bytes - an image reload, a
        // buffer binding, a copy source, indirect arguments - waits for the store to land first
        // (OrderAfterCompletionStores), outside the cache lock the completion takes.
        var size = (ulong)source.Length;
        var lazy = RidesNextCommit(clock: false);
        var store = OweCompletionStore(address, size);
        _imageCache.InvalidateMemoryFromGpu(address, size);
        var bytes = owned is not null && owned.Length == source.Length ? owned : source.ToArray();
        var landedKind = CommandProcessorWriteHistory.Enabled ? "landed:" + kind : null;
        // Readers of guest bytes on the CPU (a parse-time read, a wait packet's poll, a look-ahead resolution on another
        // thread) see the bytes as written from this packet on, as a GPU-copied store's readers do, without waiting for
        // the store to land: the entry holds until the landing has written memory (MetalPendingWriteOverlay.AddHeld).
        // The write log entry refuses a look-ahead resolution that read the bytes before this packet at its take.
        // Readers that do not read through the overlay (the GPU, an image upload, the posted word copy's source) still
        // wait for the landing (OrderAfterCompletionStores).
        store.Overlay = _cpOverlay.AddHeld(address, bytes);
        _gpuWrites.Note(address, size, serial: 0, MetalGpuWriteOrigin.Copy);

        ListCompletionStore(store, QueueCompletion(
            () => LandCompletionStore(store, bytes, landedKind), lazy ? (address, bytes.Length) : null,
            probeRange: (address, bytes.Length)));
    }

    // The packet of a store a completion lands on the CPU (a WRITE_DATA, an end-of-pipe label, clock, GDS store or atomic
    // add), before its completion is queued: the images over the bytes write back what they hold ahead of it and none owns
    // them until it has landed (MetalImageCache.CompletionStores.cs), and later labels wait behind it (OrderedEndOfPipe).
    // ListCompletionStore follows with the serial the completion is on, SettleCompletionStore ends it. On the worker.
    private CompletionStore OweCompletionStore(ulong address, ulong size, bool clock = false)
    {
        _imageCache.PublishUnderCompletionStore(address, size);
        if (clock)
        {
            Interlocked.Increment(ref _owedClockLabels);
        }

        Interlocked.Increment(ref _owedHostLabels);
        Interlocked.Increment(ref _imageCache.PendingCompletionStores);
        return new CompletionStore(address, size, clock, _guestMemory.IsBacked(address, size));
    }

    // The store's completion is queued on this serial: later readers of the bytes, and acquires of the images over them,
    // find it here (LandCompletionStores).
    private void ListCompletionStore(CompletionStore? store, ulong serial)
    {
        if (store is null || store.Landed)
        {
            return;
        }

        store.Serial = serial;
        lock (_completionStores)
        {
            // Landed ones go here too, so stores no reader waits for do not pile up.
            _completionStores.Add(store);
            PruneCompletionStoresLocked();
        }
    }

    // The store is in guest memory, or its landing threw: nothing is owed any more.
    private void SettleCompletionStore(CompletionStore store)
    {
        // After the bytes are in memory: a reader between the two sees the same bytes either way.
        if (store.Overlay is { } overlay)
        {
            _cpOverlay.Release(overlay);
        }

        store.Landed = true;
        Interlocked.Decrement(ref _imageCache.PendingCompletionStores);
        if (store.Clock)
        {
            Interlocked.Decrement(ref _owedClockLabels);
        }

        Interlocked.Decrement(ref _owedHostLabels);
        RemeasureCompletionStoreHull();
    }

    // Writes an owed store into guest memory: from its submission's completion work only, which the completion queue runs in
    // serial order on its one thread, a failed submission's included (ReleaseFailedThrough). So two stores, or a store and
    // an interrupt of another submission, land in the order the guest made them, and no other thread writes one while this
    // one is still writing an older one.
    private void LandOwedStore(CompletionStore store, Action write, Action? landed = null)
    {
        CompletionStoreLandingForTest?.Invoke();
        try
        {
            using (MetalImageCache.LandToldStore())
            {
                write();
            }

            _imageCache.NoteCompletionLandedStore(store.Address, store.Size);
            landed?.Invoke();
        }
        finally
        {
            SettleCompletionStore(store);
        }
    }

    private void LandCompletionStore(CompletionStore store, byte[] bytes, string? landedKind)
    {
        if (_completions.NoteStoreLandingOfFailedSubmission())
        {
            NoteFailedSubmissionStore(store.Serial, store.Address, bytes.Length, 1);
        }

        LandOwedStore(store, () =>
        {
            if (!StoreGuest(store.Address, bytes))
            {
                throw Fatal(
                    $"A command-processor write cannot be written to guest memory: address=0x{store.Address:X16} bytes={bytes.Length}.");
            }
        }, () =>
        {
            if (landedKind is not null && CommandProcessorWriteHistory.Enabled)
            {
                CommandProcessorWriteHistory.Record(-1, store.Address, bytes.Length, FirstValue(bytes), landedKind, deferred: true);
            }
        });
    }

    // A store that a completion lands on the CPU (OweCompletionStore). Serial is the submission whose completion lands it;
    // Landed is set once it did (SettleCompletionStore). Overlay is a WRITE_DATA's MetalPendingWriteOverlay.AddHeld entry:
    // an end-of-pipe store has none, a CPU reader sees it only once it has landed.
    // Readers and image acquires are ordered against Low to High: the store's bytes, or their whole pages in memory with no
    // backing alias, where the store lands through the guest mapping and takes every image on those pages.
    private sealed class CompletionStore(ulong address, ulong size, bool clock, bool backed)
    {
        private const ulong PageBytes = SharpEmu.HLE.GpuMemory.TrackerLayout.PageBytes;

        public readonly ulong Address = address;
        public readonly ulong Size = size;
        public readonly ulong Low = backed ? address : address / PageBytes * PageBytes;
        public readonly ulong High = backed ? address + size : ((address + size - 1) / PageBytes + 1) * PageBytes;

        public bool OrdersBefore(ulong address, ulong size) => GuestRangeOverlap.Bytes(Low, High - Low, address, size);

        public readonly bool Clock = clock;
        public ulong Serial;
        public object? Overlay;
        public volatile bool Landed;
    }

    private readonly List<CompletionStore> _completionStores = [];
    // Stores queued and not landed yet are counted in MetalImageCache.PendingCompletionStores, a field both the cache's
    // image acquires and the host's buffer readers read directly: the one read a reader pays while none is pending.

    // The hull of the stores in _completionStores, written under its lock on the worker (the one thread that adds stores
    // and that readers' waits run on, RunTagged) and read without it: a reader outside it takes no lock and scans nothing.
    private ulong _completionStoreLow = ulong.MaxValue;
    private ulong _completionStoreHigh;

    private bool CompletionStoresMayOverlap(ulong address, ulong size) =>
        HullOverlaps(address, size, Volatile.Read(ref _completionStoreLow), Volatile.Read(ref _completionStoreHigh));

    // Whether [address, address + size) meets the hull [low, high); a range running past the top of the address space
    // is cut there rather than wrapped.
    internal static bool HullOverlaps(ulong address, ulong size, ulong low, ulong high) =>
        size != 0 && address < high &&
        (size > ulong.MaxValue - address ? ulong.MaxValue : address + size) > low;

    /// <summary>Test probe: the hull of the completion-landed stores still listed.</summary>
    internal (ulong Low, ulong High) CompletionStoreHullForTest =>
        (Volatile.Read(ref _completionStoreLow), Volatile.Read(ref _completionStoreHigh));

    // After a store landed: the hull shrinks to the stores still owed, so a reader between far-apart stores stops
    // being sent to the worker for nothing once one of them is in.
    private void RemeasureCompletionStoreHull()
    {
        lock (_completionStores)
        {
            PruneCompletionStoresLocked();
        }
    }

    // Caller holds the _completionStores lock: drops the landed stores and measures the hull of the rest.
    private void PruneCompletionStoresLocked()
    {
        _completionStores.RemoveAll(static store => store.Landed);
        var low = ulong.MaxValue;
        ulong high = 0;
        foreach (var store in _completionStores)
        {
            low = Math.Min(low, store.Low);
            high = Math.Max(high, store.High);
        }

        Volatile.Write(ref _completionStoreLow, low);
        Volatile.Write(ref _completionStoreHigh, high);
    }
    private long _completionStoreWaits;
    private long _completionStoreOrderFailures;
    private int _completionStoreOrderFailureLogged;

    /// <summary>Readers that waited for a completion-landed command-processor store into their bytes.</summary>
    public long TakeCompletionStoreWaits() => Interlocked.Exchange(ref _completionStoreWaits, 0);

    /// <summary>
    /// Readers whose wait ended without the store landed (the completion queue stopping): they read the bytes as they
    /// were, so the order the guest wrote was not kept. Each is also an error line.
    /// </summary>
    public long TakeCompletionStoreOrderFailures() => Interlocked.Exchange(ref _completionStoreOrderFailures, 0);

    private long _completionStoreCommitsInPreparation;
    private int _completionStoreCommitInPreparationLogged;

    /// <summary>
    /// Readers inside a draw's preparation that had to commit the open command buffer to wait for a completion-landed
    /// store: ones the pass before the preparation (IRenderHost.LandOwedStoresBeforePreparation) did not cover. The first
    /// per host is also an error line.
    /// </summary>
    public long TakeCompletionStoreCommitsInPreparation() => Interlocked.Exchange(ref _completionStoreCommitsInPreparation, 0);

    internal void NoteCommitInsidePreparation(ulong address, ulong size, ulong serial)
    {
        Interlocked.Increment(ref _completionStoreCommitsInPreparation);
        if (Interlocked.Exchange(ref _completionStoreCommitInPreparationLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] A reader inside a draw's preparation commits the open command buffer to wait for the " +
                $"command-processor store into its bytes: read=0x{address:X16}+0x{size:X} serial={serial}; the pass before " +
                $"the preparation does not cover this reader, and the ring space the draw took so far retires with that " +
                $"buffer. Later ones are counted only (TakeCompletionStoreCommitsInPreparation).");
        }
    }

    /// <summary>Test seam: runs on the completion thread before a completion-landed store lands (WRITE_DATA, label, GDS, atomic).</summary>
    internal Action? CompletionStoreLandingForTest { get; set; }

    /// <summary>Test seam: runs on the worker before a reader waits for a completion-landed command-processor store.</summary>
    internal Action? CompletionStoreWaitForTest { get; set; }

    // Before a record-time reader of guest bytes: an image reload, a buffer binding, a copy source, indirect arguments.
    // With no completion-landed store pending this is the one read.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private void OrderAfterCompletionStores(ulong address, ulong size)
    {
        if (Volatile.Read(ref _imageCache.PendingCompletionStores) != 0)
        {
            ((IMetalImageCacheOwner)this).LandCompletionStores(address, size);
        }
    }

    // A WRITE_DATA lands before any later packet of its stream reads its bytes (upstream stores it on the CPU at the
    // packet, GpuCommandInterpreter.WriteBytes; a GPU-copied store here is ordered by the stream and LandHeldCopies). One
    // the CPU lands at completion is not ordered against the worker going on to record, so a reader of its bytes waits
    // here for that completion: its submission is committed (a lazy completion rides the open buffer) and its completion
    // work has run when this returns. The reader then records into a later submission, which the GPU runs after the store.
    void IMetalImageCacheOwner.LandCompletionStores(ulong address, ulong size)
    {
        if (Volatile.Read(ref _imageCache.PendingCompletionStores) == 0)
        {
            return;
        }

        if (OnCommandThread)
        {
            RunTagged(() => ((IMetalImageCacheOwner)this).LandCompletionStores(address, size));
            return;
        }

        if (!CompletionStoresMayOverlap(address, size))
        {
            return;
        }

        ulong serial = 0;
        lock (_completionStores)
        {
            PruneCompletionStoresLocked();
            foreach (var store in _completionStores)
            {
                if (store.Serial > serial && store.OrdersBefore(address, size))
                {
                    serial = store.Serial;
                }
            }
        }

        if (serial == 0)
        {
            return;
        }

        Interlocked.Increment(ref _completionStoreWaits);
        CompletionStoreWaitForTest?.Invoke();
        if (serial > _previousSerial)
        {
            if (_preparation is not null)
            {
                // A draw's readers are ordered before its preparation opens (IRenderHost.LandOwedStoresBeforePreparation):
                // its vertex, index (the mesh path's CPU index read included) and indirect-argument ranges, colour and
                // depth/stencil/HTile targets, each stage's V#s, T#s, device-address ranges and bindless image tables,
                // and for a stage that reads the bindless heap or call records every owed store. So this is a guard:
                // a reader that still finds the store in the open buffer is one that pass does not know. The commit
                // keeps the order the guest wrote, but the ring space and staged bytes the draw took so far retire with
                // this buffer while the draw runs in the next (CompletionLandedWriteSceneTests.APreparation...).
                NoteCommitInsidePreparation(address, size, serial);
            }

            FlushCommandBuffer(MetalFlushCause.Completion);
        }

        ReleaseFailedSubmission(serial);
        var finished = WaitForCommittedSerial(serial, MetalWaitReason.ImageCache);
        // WaitFor returns once the serial's completions ran, or at once when the queue is stopping.
        if (UnlandedCompletionStore(address, size, serial) is { } unlanded)
        {
            if (!finished)
            {
                // The stop cut the wait short (the waits are cancelled, or the queue stops): the reader would take the
                // bytes from before the store, so it is refused instead.
                throw RefuseUnlandedRead(address, size, unlanded.Serial, "a command-processor store landed at completion");
            }

            NoteUnlandedAfterWait(address, size, unlanded.Address, unlanded.Size, unlanded.Serial);
        }
    }

    // A submission that fails never signals its serial, so its completion work, the store's landing among it, would run
    // only once a later submission signals - and the worker waiting here is the one thread that submits. Its completion
    // handler records the failure (MetalCompletionQueue.RecordFinished), which releases it to the completion queue
    // (ReleaseFailedThrough): its completion work and every earlier serial's then run in serial order on the completion
    // thread, and the wait after this returns once that has run. That is the one path for a failed buffer. Without the
    // handler (SHARPEMU_METAL_V2_POLL_COMPLETIONS=1) nothing would record it, so the worker samples the finished
    // submissions through this serial here, in serial order, and SampleSubmission records a failed one in the handler's
    // place. The wait for the buffer is the completion queue's, which returns when the queue stops or the waits are
    // cancelled (a GPU that hangs at shutdown does not hold the worker).
    private void ReleaseFailedSubmission(ulong serial)
    {
        if (_completions.WantsCompletionHandler)
        {
            return;
        }

        var buffer = InFlightBufferFor(serial, out _);
        if (buffer.IsNull || !WaitForBufferFinished(buffer) ||
            buffer.Status() != CommandBufferStatusError)
        {
            // Not in the ring: sampled and released, so the event passed it or its failure is recorded. Not finished:
            // the queue is stopping, and the wait after this returns at once. Completed: the event passes it.
            return;
        }

        while (_inFlightCount > 0 && _inFlightSerials[_inFlightHead] <= serial)
        {
            var head = _inFlightBuffers[_inFlightHead];
            if (!WaitForBufferFinished(head))
            {
                return;
            }

            var headSerial = _inFlightSerials[_inFlightHead];
            var idleTimes = _inFlightIdleTimes[_inFlightHead];
            _inFlightBuffers[_inFlightHead] = default;
            _inFlightHead = (_inFlightHead + 1) % MaxInFlightSubmissions;
            _inFlightCount--;
            SampleSubmission(head, headSerial, in idleTimes);
            head.Release();
        }
    }

    // A committed command buffer has completed or failed; false when the completion queue stopped first. The completion
    // queue's wait: woken by every command-buffer completion, and ended by the queue stopping.
    private bool WaitForBufferFinished(MetalCommandBuffer buffer)
    {
        bool Finished() => buffer.Status() >= CommandBufferStatusCompleted;
        while (!_completions.WaitUntil(Finished, CompletionStallMilliseconds))
        {
            MetalV2Diagnostics.WarnOnce(
                "failed-submission-check-stall",
                $"A wait for a submission to finish, to tell whether it failed, has not ended in " +
                $"{CompletionStallMilliseconds} ms and is still waiting: completed={CompletedSerial}.");
        }

        return Finished();
    }

    private const int CompletionStallMilliseconds = 5000;

    private long _failedSubmissionStores;
    private int _failedSubmissionStoreLogged;

    /// <summary>
    /// Completion-landed stores of a failed submission: released to the completion queue (the event never passed their
    /// serial), or landed with the event before the handler said the submission failed.
    /// </summary>
    public long TakeFailedSubmissionStores() => Interlocked.Exchange(ref _failedSubmissionStores, 0);

    // On the completion thread, from LandCompletionStore: a store of a failed submission lands (the handler recorded the
    // failure first: MetalCompletionQueue.NoteStoreLandingOfFailedSubmission). On the worker, from ActOnSubmissionFailures:
    // the stores of one that landed with the event before its handler ran (address zero: not known there).
    private void NoteFailedSubmissionStore(ulong serial, ulong address, int bytes, int count)
    {
        Interlocked.Add(ref _failedSubmissionStores, count);
        if (Interlocked.Exchange(ref _failedSubmissionStoreLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] A submission that carries command-processor stores failed: serial={serial} " +
                $"address=0x{address:X16} bytes={bytes} stores={count}; its completion work runs without waiting for a " +
                $"serial the GPU never signals. Later ones are counted only (TakeFailedSubmissionStores).");
        }
    }

    // Every completion-landed store still owed lands: for a reader whose ranges are only known inside the preparation
    // (a bindless heap's records and their textures, MetalRenderHost.LandOwedStoresBeforePreparation). The hull of the
    // unlanded stores covers each of them, so this is LandCompletionStores over it.
    internal void LandAllCompletionStores()
    {
        if (Volatile.Read(ref _imageCache.PendingCompletionStores) == 0)
        {
            return;
        }

        if (OnCommandThread)
        {
            RunTagged(LandAllCompletionStores);
            return;
        }

        var low = Volatile.Read(ref _completionStoreLow);
        var high = Volatile.Read(ref _completionStoreHigh);
        if (high > low)
        {
            ((IMetalImageCacheOwner)this).LandCompletionStores(low, high - low);
        }
    }

    // One line per host (a queue stopping with stores pending reaches every reader); the rest are counted.
    internal void NoteUnlandedAfterWait(ulong address, ulong size, ulong storeAddress, ulong storeSize, ulong storeSerial)
    {
        Interlocked.Increment(ref _completionStoreOrderFailures);
        if (Interlocked.Exchange(ref _completionStoreOrderFailureLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] A reader of guest bytes was recorded before the command-processor store into them " +
                $"landed, though its wait finished: read=0x{address:X16}+0x{size:X} " +
                $"store=0x{storeAddress:X16}+0x{storeSize:X} serial={storeSerial} completed={CompletedSerial}. " +
                $"Later ones are counted only (TakeCompletionStoreOrderFailures).");
        }
    }

    /// <summary>Where the once-per-host error lines go: standard error; tests read them.</summary>
    internal TextWriter ErrorLines { get; set; } = Console.Error;

    // Whether a store not landed yet lies in these bytes, for a reader that is not made to wait for it.
    private bool OwesCompletionStoreIn(ulong address, ulong size)
    {
        if (!CompletionStoresMayOverlap(address, size))
        {
            return false;
        }

        lock (_completionStores)
        {
            foreach (var store in _completionStores)
            {
                if (!store.Landed && store.OrdersBefore(address, size))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // An image upload under the cache lock reads these bytes from guest memory, and it cannot wait there (the completion
    // takes the lock). Every upload is ordered before the lock instead: the binds, transfers, flips and resolves land the
    // stores under their image (MetalImageCache.LandCompletionStoresUnder), an alias refreshed for another image's
    // acquire stays inside the acquired range (TryHandOverAliasRun), and a host kernel copy or fill lands the stores over
    // its ranges before it takes the dispatch (RenderRecorder.LandOwedStoresBeforeConsume). A writeback's refresh of its
    // stale runs (MetalImageCache.RefreshBeforeWriteback) is not an upload here: it marks them stale again. So a store
    // still owed over an upload's bytes is an order failure: the image takes the bytes from before the store and is
    // clean over them. Nothing repairs it; it is counted, and the first per host is an error line.
    private void NoteUploadOverCompletionStores(ulong address, ulong size)
    {
        if (Volatile.Read(ref _imageCache.PendingCompletionStores) == 0 || !CompletionStoresMayOverlap(address, size))
        {
            return;
        }

        CompletionStore? first = null;
        lock (_completionStores)
        {
            foreach (var store in _completionStores)
            {
                if (!store.Landed && GuestRangeOverlap.Bytes(store.Address, store.Size, address, size))
                {
                    first = store;
                    break;
                }
            }
        }

        if (first is not null)
        {
            NoteUploadBeforeCompletionStore(address, size, first.Address, first.Size, first.Serial);
        }
    }

    internal void NoteUploadBeforeCompletionStore(ulong address, ulong size, ulong storeAddress, ulong storeSize, ulong storeSerial)
    {
        Interlocked.Increment(ref _completionStoreEarlyUploads);
        if (Interlocked.Exchange(ref _completionStoreEarlyUploadLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] An image upload read guest bytes before the command-processor store into them " +
                $"landed, so the image holds the bytes from before the store: read=0x{address:X16}+0x{size:X} " +
                $"store=0x{storeAddress:X16}+0x{storeSize:X} serial={storeSerial} completed={CompletedSerial}. " +
                $"Later ones are counted only (TakeCompletionStoreEarlyUploads).");
        }
    }

    // A writeback was recorded over these bytes, under the cache lock. While a store a completion lands is owed there, the
    // writeback is in a submission that completes after the store's, so its older pixels would end on top. Every store is
    // told to the cache at its packet and every acquire lands the stores first (MetalImageCache.CompletionStores.cs), so
    // this is an order failure: counted, and the first per host is an error line.
    private void NoteWritebackOverCompletionStores(ulong address, ulong size, ulong serial)
    {
        if (!CompletionStoresMayOverlap(address, size))
        {
            return;
        }

        CompletionStore? first = null;
        lock (_completionStores)
        {
            foreach (var store in _completionStores)
            {
                if (!store.Landed && store.OrdersBefore(address, size))
                {
                    first = store;
                    break;
                }
            }
        }

        if (first is null)
        {
            return;
        }

        Interlocked.Increment(ref _completionStoreWritebacks);
        if (Interlocked.Exchange(ref _completionStoreWritebackLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] An image writeback was recorded over a store that a completion still has to land, so it " +
                $"may put older pixels over the store: writeback=0x{address:X16}+0x{size:X} serial={serial} " +
                $"store=0x{first.Address:X16}+0x{first.Size:X} store_serial={first.Serial} completed={CompletedSerial}. " +
                $"Later ones are counted only (TakeCompletionStoreWritebacks).");
        }
    }

    void IMetalImageCacheOwner.NoteStoreUnderWriteback(ulong address, ulong size, ulong serial)
    {
        if (Interlocked.Exchange(ref _storeUnderWritebackLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] A store that a completion lands found an image writeback of its bytes in flight, which " +
                $"will complete over it: store=0x{address:X16}+0x{size:X} writeback_serial={serial} " +
                $"completed={CompletedSerial}. Later ones are counted only (wb_fence_stores_under_total).");
        }
    }

    private long _completionStoreWritebacks;
    private int _completionStoreWritebackLogged;
    private int _storeUnderWritebackLogged;

    /// <summary>Image writebacks recorded over the bytes of a store a completion still owed (an order failure).</summary>
    public long TakeCompletionStoreWritebacks() => Interlocked.Exchange(ref _completionStoreWritebacks, 0);

    private long _completionStoreEarlyUploads;
    private int _completionStoreEarlyUploadLogged;

    // The PERF line: how often a reader waited for an owed store, and the order failures, which stay 0.
    private string CompletionStoreCounterText() =>
        $" owed_stores=(waits_total={Interlocked.Read(ref _completionStoreWaits)} " +
        $"writebacks_over_total={Interlocked.Read(ref _completionStoreWritebacks)} " +
        $"early_uploads_total={Interlocked.Read(ref _completionStoreEarlyUploads)} " +
        $"unlanded_total={Interlocked.Read(ref _completionStoreOrderFailures)} " +
        $"commits_in_preparation_total={Interlocked.Read(ref _completionStoreCommitsInPreparation)})";

    /// <summary>Image uploads that read the bytes of a completion-landed store before it landed (an order failure).</summary>
    public long TakeCompletionStoreEarlyUploads() => Interlocked.Exchange(ref _completionStoreEarlyUploads, 0);

    private CompletionStore? UnlandedCompletionStore(ulong address, ulong size, ulong serial)
    {
        lock (_completionStores)
        {
            foreach (var store in _completionStores)
            {
                if (!store.Landed && store.Serial <= serial && store.OrdersBefore(address, size))
                {
                    return store;
                }
            }
        }

        return null;
    }

    // SHARPEMU_METAL_V2_EARLY_LABEL_PROBE (MetalV2Diagnostics.EarlyLabelProbe): the serial whose completion
    // carries the last flip recorded so far. A probed write is published when that serial completes.
    private ulong _earlyLabelFlipSerial;
    private long _earlyLabelCount;
    private long _earlyLabelAlreadyComplete;

    private void NoteFlipSerialForEarlyLabels()
    {
        if (MetalV2Diagnostics.EarlyLabelProbe == 0)
        {
            return;
        }

        // The serial QueueCompletion is about to put the flip on.
        var pending = LastWorkSerial;
        _earlyLabelFlipSerial = pending != 0 && pending <= _previousSerial ? pending : SubmissionSerial;
    }

    private bool TryPublishEarlyLabel(ulong address, ReadOnlySpan<byte> source, string kind, bool causal)
    {
        var mode = MetalV2Diagnostics.EarlyLabelProbe;
        if (mode == 0 || source.Length > sizeof(ulong) || (mode == 1 && !causal) ||
            (mode == 3 && Array.IndexOf(MetalV2Diagnostics.EarlyLabelProbeAddresses, address) < 0))
        {
            return false;
        }

        var bytes = source.ToArray();
        var gate = _earlyLabelFlipSerial;
        var count = Interlocked.Increment(ref _earlyLabelCount);
        if (gate <= CompletedSerial)
        {
            Interlocked.Increment(ref _earlyLabelAlreadyComplete);
        }

        if (count <= 16 || count % 4096 == 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][EARLY-LABEL] probe count={count} already_complete={Interlocked.Read(ref _earlyLabelAlreadyComplete)} " +
                $"address=0x{address:X16} bytes={bytes.Length} value=0x{FirstValue(bytes):X} kind={kind} causal={causal} " +
                $"gate={gate} open={SubmissionSerial} completed={CompletedSerial}");
        }

        var landedKind = CommandProcessorWriteHistory.Enabled ? "early:" + kind : null;
        _completions.Enqueue(gate, () =>
        {
            if (!StoreGuest(address, bytes))
            {
                throw Fatal(
                    $"An early command-processor write cannot be written to guest memory: address=0x{address:X16} bytes={bytes.Length}.");
            }

            _imageCache.InvalidateMemory(address, (ulong)bytes.Length);
            if (landedKind is not null && CommandProcessorWriteHistory.Enabled)
            {
                CommandProcessorWriteHistory.Record(-1, address, bytes.Length, FirstValue(bytes), landedKind, deferred: true);
            }
        });
        return true;
    }

    private bool TryEncodeCommandProcessorWrite(ulong address, ReadOnlySpan<byte> source, string kind, bool causal)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandProcessorWrite);
        if (!GpuTimedLabels)
        {
            return false;
        }

        if (!MayEncodeLabelOnGpu(OrderedEndOfPipe, Volatile.Read(ref _owedHostLabels)))
        {
            CountClockForcedLabel();
            return false;
        }

        var size = (ulong)source.Length;
        var destination = _guestMemory.ResolveWritable(address, size);
        if (!destination.IsValid)
        {
            MetalV2Diagnostics.WarnOnce("cp-write-without-window",
                $"A command-processor write has no window, so a completion publishes it: address=0x{address:X16} bytes={size} kind={kind}.");
            return false;
        }

        var staging = _guestMemory.Allocate(size, sizeof(ulong), out var payload);
        if (!staging.IsValid)
        {
            return false;
        }

        source.CopyTo(payload);
        var (cpuVisible, copyKind) = CommandProcessorWriteClass(causal);
        var copy = new DeferredLabelCopy(
            staging.Buffer, staging.Offset, destination.Buffer, destination.Offset, source.Length, address,
            CpuVisible: cpuVisible, Kind: copyKind);
        var recordHistory = CommandProcessorWriteHistory.Enabled;
        var held = _deferredLabelCopies.Count;
        var serial = EncodeOrderedCopy(in copy, address, recordHistory ? "landed:" + kind : null,
            recordHistory ? FirstValue(source) : 0, MetalGpuWriteOrigin.Copy, "cp write", kind, size);
        NoteCommandProcessorWriteHeld(causal, held);

        // Parse-time readers see the bytes as written until they land (MetalPendingWriteOverlay).
        using var bookkeepingScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandCpBookkeeping);
        if (_cpOverlay.Count >= MaxOverlayEntriesBeforeRetire)
        {
            _cpOverlay.Retire(CompletedSerial);
        }

        _cpOverlay.Add(address, source, serial);
        NoteWriteProvenance(address, (ulong)source.Length, 0, 4);
        return true;
    }

    /// <summary>
    /// <paramref name="count"/> qword stores of one value, <paramref name="strideBytes"/> apart,
    /// recorded as one write: the same bytes land at the same places, in the same order, as
    /// <paramref name="count"/> calls to <see cref="RecordCommandProcessorWrite"/>.
    /// </summary>
    /// <remarks>
    /// Nothing is recorded between the stores, so they sit back to back at the one place in the
    /// stream a single store would (one staging block, one set of blits, one overlay hold). Any
    /// case the batch does not cover - a range with no window, no staging room, a label still owed
    /// by a completion, the clobber diagnostic - records them one by one before anything has been
    /// recorded. SHARPEMU_GPU_CP_WRITE_BATCH=0 always does.
    /// </remarks>
    public void RecordCommandProcessorQwords(ulong address, int count, ulong strideBytes, ulong value, string kind) =>
        RecordCommandProcessorQwords(address, count, strideBytes, value, kind, causal: true);

    public void RecordCommandProcessorQwords(ulong address, int count, ulong strideBytes, ulong value, string kind, bool causal)
    {
        if (count <= 0) return;
        if (OnCommandThread)
        {
            // Publish the whole conservative hull before the producer advances. Reads in a
            // sparse gap may wait unnecessarily, but no following overlapping read can miss
            // the worker installing these writes. Invalid/wrapping runs keep the synchronous
            // path and its original store-by-store failure/partial-write behavior.
            if (QueueCommandProcessorWrites && address != 0 && address <= ulong.MaxValue - sizeof(ulong) &&
                (count == 1 || strideBytes <= (ulong.MaxValue - address - sizeof(ulong)) / (ulong)(count - 1)))
            {
                var size = (ulong)(count - 1) * strideBytes + sizeof(ulong);
                _commandThread!.PostQwords(() => RecordCommandProcessorQwords(address, count, strideBytes, value, kind, causal), address, size, value,
                    count == 1 ? sizeof(ulong) : strideBytes, UngatedWrites);
            }
            else
            {
                RunTagged(() => RecordCommandProcessorQwords(address, count, strideBytes, value, kind, causal));
            }
            return;
        }

        DrainDraws();

        if (count > 1 && strideBytes >= sizeof(ulong) && address != 0 && CommandProcessorWriteBatching.Enabled &&
            !GpuClobberDiagnostics.Enabled &&
            strideBytes <= (ulong.MaxValue - address - sizeof(ulong)) / (ulong)(count - 1) &&
            TryEncodeCommandProcessorQwords(address, count, strideBytes, value, kind, causal))
        {
            Interlocked.Add(ref _gpuTimedCommandProcessorWrites, count);
            _batchedCommandProcessorRuns++;
            return;
        }

        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
        for (var index = 0; index < count; index++)
        {
            RecordCommandProcessorWrite(address + (ulong)index * strideBytes, bytes, kind, causal);
        }
    }

    private DeferredLabelCopy[] _cpBatchCopies = new DeferredLabelCopy[32];

    private long _batchedCommandProcessorRuns;

    /// <summary>Qword runs recorded as one write rather than store by store.</summary>
    internal long BatchedCommandProcessorRuns => _batchedCommandProcessorRuns;

    private bool TryEncodeCommandProcessorQwords(ulong address, int count, ulong strideBytes, ulong value, string kind, bool causal)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandProcessorWrite);
        // Declined, not counted: the one-by-one path that follows counts each store it forces.
        if (!GpuTimedLabels || !MayEncodeLabelOnGpu(OrderedEndOfPipe, Volatile.Read(ref _owedHostLabels)))
        {
            return false;
        }

        if (_cpBatchCopies.Length < count)
        {
            _cpBatchCopies = new DeferredLabelCopy[count];
        }

        var copies = _cpBatchCopies.AsSpan(0, count);
        var (cpuVisible, copyKind) = CommandProcessorWriteClass(causal);
        for (var index = 0; index < count; index++)
        {
            var destination = _guestMemory.ResolveWritable(address + (ulong)index * strideBytes, sizeof(ulong));
            if (!destination.IsValid)
            {
                return false;
            }

            copies[index] = new DeferredLabelCopy(
                0, 0, destination.Buffer, destination.Offset, sizeof(ulong), address + (ulong)index * strideBytes,
                CpuVisible: cpuVisible, Kind: copyKind);
        }

        var staging = _guestMemory.Allocate((ulong)count * sizeof(ulong), sizeof(ulong), out var payload);
        if (!staging.IsValid)
        {
            return false;
        }

        for (var index = 0; index < count; index++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(payload[(index * sizeof(ulong))..], value);
            copies[index] = copies[index] with
            {
                StagingBuffer = staging.Buffer,
                StagingOffset = staging.Offset + (ulong)index * sizeof(ulong),
            };
        }

        var held = _deferredLabelCopies.Count;
        var serial = EncodeOrderedCopies(copies, address, null, 0, MetalGpuWriteOrigin.Copy,
            "cp write", kind, (ulong)count * sizeof(ulong));
        NoteCommandProcessorWriteHeld(causal, held);

        // Parse-time readers see the bytes as written until they land (MetalPendingWriteOverlay).
        using (SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandCpBookkeeping))
        {
            if (_cpOverlay.Count >= MaxOverlayEntriesBeforeRetire)
            {
                _cpOverlay.Retire(CompletedSerial);
            }

            _cpOverlay.AddQwords(address, count, strideBytes, value, serial);
            NoteWriteProvenance(address, (ulong)count * strideBytes, 0, 4);
        }

        if (CommandProcessorWriteBatching.Verify)
        {
            VerifyCommandProcessorQwords(address, count, strideBytes, value);
        }

        return true;
    }

    /// <summary>Stores whose overlay readback disagreed with what was recorded; zero is the invariant.</summary>
    internal static long CommandProcessorBatchVerifyMismatches;

    // SHARPEMU_GPU_CP_WRITE_BATCH_VERIFY: a parse-time read of each store sees the staged value.
    private void VerifyCommandProcessorQwords(ulong address, int count, ulong strideBytes, ulong value)
    {
        Span<byte> read = stackalloc byte[sizeof(ulong)];
        for (var index = 0; index < count; index++)
        {
            var at = address + (ulong)index * strideBytes;
            read.Clear();
            _cpOverlay.Apply(at, read);
            if (System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(read) != value)
            {
                Interlocked.Increment(ref CommandProcessorBatchVerifyMismatches);
                Console.Error.WriteLine(
                    $"[METAL-V2][VERIFY] A batched command-processor write is not in the overlay: address=0x{at:X16} expected=0x{value:X16}.");
            }
        }
    }

    private const int MaxOverlayEntriesBeforeRetire = 256;

    internal bool RenderEncoderOpen => !_renderEncoder.IsNull;

    /// <summary>The open pass's encoder, for a test that encodes a draw of its own into it.</summary>
    internal MetalEncoder RenderEncoderForTest => _renderEncoder;

    internal bool ComputeEncoderOpen => !_computeEncoder.IsNull;

    /// <summary>
    /// Whether a copy recorded while a compute encoder is open waits for its end instead of
    /// ending it (SHARPEMU_METAL_V2_DEFER_COMPUTE_COPIES).
    /// </summary>
    internal bool DefersCopiesInCompute { get; set; } = MetalV2Diagnostics.DeferComputeCopies;

    internal int DeferredLabelCopyCount => _deferredLabelCopies.Count;

    // The bytes of command-processor writes encoded but not landed, by address.
    private readonly MetalPendingWriteOverlay _cpOverlay = new(MetalV2Diagnostics.OverlayPageFilter);

    /// <summary>
    /// A host write made at parse time (the interpreter's own stores on a queue that writes
    /// as parsed) is newer than any command-processor bytes still owed there.
    /// </summary>
    public bool TryWriteGuest(ulong address, ReadOnlySpan<byte> source, string kind = "WRITE_BYTES")
    {
        if (OnCommandThread)
        {
            var bytes = source.ToArray();
            var written = false;
            RunTagged(() => written = TryWriteGuest(address, bytes, kind));
            return written;
        }

        DrainDraws();
        _ = kind;
        // A completion-landed store owed over these bytes is older: it lands first, not over this write later.
        OrderAfterCompletionStores(address, (ulong)source.Length);
        // So is a store or copy of these bytes still in a command buffer.
        if (source.Length != 0 && _gpuWrites.MayCover(address, (ulong)source.Length) &&
            PendingSerialHinted(address, (ulong)source.Length, MetalHostRead.Commands) != 0)
        {
            WaitForGuestBytes(address, (ulong)source.Length, wholeSubmission: true);
        }

        _meshletCache?.OnHostWrite(address, (ulong)source.Length);
        SupersedeKernelCopyChecks(address, (ulong)source.Length);
        _cpOverlay.Forget(address, (ulong)source.Length);
        _labelOverlay.Forget(address, (ulong)source.Length);
        return StoreGuest(address, source);
    }

    /// <inheritdoc cref="ICommandStreamHost.SettleGuestBytes"/>
    /// <remarks>
    /// An atomic or semaphore packet stores on the CPU as it is parsed. A command-processor write of the same bytes that
    /// is still in a command buffer would answer its read (the overlay) and then land over its store, so here the read
    /// does not go through the overlay: every owed store and recorded write lands first.
    /// </remarks>
    void ICommandStreamHost.SettleGuestBytes(ulong address, ulong size)
    {
        if (size == 0)
        {
            return;
        }

        if (OnCommandThread)
        {
            RunTagged(() => ((ICommandStreamHost)this).SettleGuestBytes(address, size));
            return;
        }

        DrainDraws();
        OrderAfterCompletionStores(address, size);
        if (_gpuWrites.MayCover(address, size) || _imageCache.MayOwn(address, size) || _imageCache.HasStaleHtile(address, size))
        {
            WaitForGuestBytes(address, size, wholeSubmission: true);
        }

        _meshletCache?.OnHostWrite(address, size);
        SupersedeKernelCopyChecks(address, size);
        _cpOverlay.Forget(address, size);
        _labelOverlay.Forget(address, size);
    }

    bool ICommandStreamHost.TryReadSettledGuest(ulong address, Span<byte> destination) => _memory.TryRead(address, destination);

    private static ulong FirstValue(ReadOnlySpan<byte> bytes) => bytes.Length switch
    {
        >= sizeof(ulong) when bytes.Length != sizeof(uint) => System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(bytes),
        >= sizeof(uint) => System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes),
        _ => 0,
    };

    // A fill this small is a fence reset or a slot clear, and is staged and copied like a
    // label so it neither ends the open pass nor lands out of order. A larger one is a GPU
    // fill, which ends the pass but is still recorded where the stream has reached; the
    // host fast path, which writes as parsed, is what the ordered path leaves out.
    private const ulong MaxStagedCommandProcessorFillBytes = 4096;

    private void PostFillBufferInOrder(ulong address, ulong size, uint value)
    {
        if (size <= MaxStagedCommandProcessorFillBytes && size % sizeof(uint) == 0)
        {
            _commandThread!.PostFill(() => FillBufferInOrder(address, size, value), address, size, value, UngatedWrites);
        }
        else
        {
            _commandThread!.PostRange(() => FillBufferInOrder(address, size, value), address, size, UngatedWrites);
        }
    }

    /// <summary>A DMA fill of guest memory that lands in record order with the labels.</summary>
    public void FillBufferInOrder(ulong address, ulong size, uint value)
    {
        if (OnCommandThread)
        {
            PostFillBufferInOrder(address, size, value);
            return;
        }

        DrainDraws();
        if (size == 0)
        {
            return;
        }

        // A colour target's mask is filled as metadata, which keeps what the fill leaves there (MetalImageCache.CmaskClears.cs).
        if (size <= MaxStagedCommandProcessorFillBytes && size % sizeof(uint) == 0 && !_imageCache.OverlapsCmask(address, size))
        {
            Span<uint> pattern = stackalloc uint[(int)(MaxStagedCommandProcessorFillBytes / sizeof(uint))];
            pattern = pattern[..(int)(size / sizeof(uint))];
            pattern.Fill(value);
            RecordCommandProcessorWrite(address, System.Runtime.InteropServices.MemoryMarshal.AsBytes(pattern), "DMA_FILL");
            NoteHtileFill(address, size, value);
            return;
        }

        FillGuestMemory(address, size, value, allowHost: false);
        NoteHtileFill(address, size, value);
    }

    /// <summary>A DMA copy between guest ranges that lands in record order with the labels.</summary>
    public void CopyBufferInOrder(ulong destination, ulong source, ulong size)
    {
        if (OnCommandThread)
        {
            _commandThread!.PostRange(() => CopyBufferInOrder(destination, source, size), destination, size, UngatedWrites);
            return;
        }

        DrainDraws();
        if (size != 0)
        {
            CopyGuestMemory(destination, source, size, allowHost: false);
        }
    }

    /// <summary>Whether the queues' command-processor writes are recorded here.</summary>
    public bool DefersCommandProcessorWrites => DefersEndOfPipeLabels && !CommandProcessorWritesAtParse;

    // SHARPEMU_METAL_V2_CP_WRITES=parse writes WRITE_DATA, DMA fills and copies and COPY_DATA
    // immediates into guest memory as the queues parse them, as before. They then
    // reach the guest ahead of every label still owed, which is what let Demon's Souls
    // recycle command memory a late label then landed in.
    internal bool CommandProcessorWritesAtParse { get; set; } = CommandProcessorWritesAtParseDefault;

    private static readonly bool CommandProcessorWritesAtParseDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CP_WRITES") == "parse";

    private long _gpuTimedCommandProcessorWrites;
    private long _hostCommandProcessorWrites;

    /// <summary>Command-processor writes the GPU made in order, and ones a completion made.</summary>
    public (long GpuTimed, long Host) TakeCommandProcessorWriteCounters() =>
        (Interlocked.Exchange(ref _gpuTimedCommandProcessorWrites, 0), Interlocked.Exchange(ref _hostCommandProcessorWrites, 0));

    private static int EndOfPipeLabelBytes(EndOfPipeWriteKind kind) => kind switch
    {
        EndOfPipeWriteKind.Write32 or EndOfPipeWriteKind.WriteBack32 or
        EndOfPipeWriteKind.Interrupt32 or EndOfPipeWriteKind.InterruptWriteBack32 or
        EndOfPipeWriteKind.FlipWithWrite32 or EndOfPipeWriteKind.FlipWithInterruptWriteBack32 => 4,
        EndOfPipeWriteKind.Write64 or EndOfPipeWriteKind.WriteBack64 or
        EndOfPipeWriteKind.Interrupt64 or EndOfPipeWriteKind.InterruptWriteBack64 or
        EndOfPipeWriteKind.ClockWrite or EndOfPipeWriteKind.ClockWriteBack => 8,
        _ => 0,
    };

    /// <summary>
    /// Commits a command buffer that carries label bytes nothing else will flush.
    /// </summary>
    /// <remarks>
    /// A label written by the GPU lands when its command buffer is committed, and the guest
    /// thread polling it is not something this host can see. The worker calls this when it
    /// runs out of runnable work: a guest waiting on a label is exactly the case where the
    /// stream stops advancing, so one commit per park publishes every label at once instead
    /// of one commit per label.
    /// </remarks>
    private void FlushPendingLabelWrites()
    {
        if (_pendingLabelWrites == 0)
        {
            return;
        }

        FlushCommandBuffer(MetalFlushCause.Labels);
    }

    // A label copy waiting for a boundary between encoders. Its staging allocation lives
    // in this submission's ring, so the copy has to be encoded before the command buffer
    // is committed, which is the last boundary there is.
    // CpuVisible false: an end-of-pipe label the guest asked for with no cache action, which on the console writes
    // nothing back for the CPU either; its copy only has to be ordered after the work on the GPU (EncodeLabelBarrier).
    internal readonly record struct DeferredLabelCopy(
        nint StagingBuffer,
        ulong StagingOffset,
        nint DestinationBuffer,
        ulong DestinationOffset,
        int Bytes,
        ulong GuestAddress,
        bool CpuVisible = true,
        LabelCopyKind Kind = LabelCopyKind.Other);

    private readonly List<DeferredLabelCopy> _deferredLabelCopies = [];
    private bool _encodingDeferredLabels;
    private static readonly bool DeferredLabelFilterEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_PAGE_FILTER") != "0";
    private readonly MetalPageRangeFilter _deferredGuestPages = new();
    private readonly MetalPageRangeFilter _deferredBufferPages = new();

    // A guest range a scan found no held copy in, with how many copies it covered. Copies are only
    // appended until ClearHeldLabelCopies and never change, so the same range asked again can only
    // be touched by copies held since: its scan starts there. Draws bind the same storage ranges
    // over and over while the held copies grow to the commit (Silent Hill: ~17000 held, a scan of
    // thousands of them for one binding in fifteen). SHARPEMU_METAL_V2_LABEL_SCAN_MEMO=0 scans
    // every held copy each time again.
    private static readonly bool LabelScanMemoEnabled =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_LABEL_SCAN_MEMO");
    private const int LabelScanMemoBits = 10;
    private struct LabelScanMemo
    {
        public ulong Address;
        public ulong Size;
        public uint Epoch;
        public int Scanned;
    }

    private readonly LabelScanMemo[] _labelScanMemo = new LabelScanMemo[1 << LabelScanMemoBits];
    private uint _labelScanEpoch = 1;
    private long _labelLookupQueries, _labelHullRejects, _labelPageRejects, _labelExactScans, _labelEntriesInspected;
    private int _labelMaxHeldCopies;

    private void NoteLabelScan(int entries)
    {
        if (!SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) return;
        _labelExactScans++;
        _labelEntriesInspected += entries;
    }

    private string TakeDeferredLabelLookupStats()
    {
        if (!SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) return "disabled";
        var result = $"queries:{_labelLookupQueries},hull_rejects:{_labelHullRejects},page_rejects:{_labelPageRejects}," +
            $"scans:{_labelExactScans},entries:{_labelEntriesInspected},max_held:{_labelMaxHeldCopies}";
        _labelLookupQueries = _labelHullRejects = _labelPageRejects = _labelExactScans = _labelEntriesInspected = 0;
        _labelMaxHeldCopies = _deferredLabelCopies.Count;
        return result;
    }

    // The span of guest bytes, and of destination bytes when they all go to one buffer
    // (_deferredLabelBuffer, -1 for several), the held copies land in: every storage binding
    // asks DeferredLabelCopiesTouch, and with copies held to the commit a scan of all of them
    // per binding grew with the command buffer. Bindings outside the span need no scan.
    private ulong _deferredLabelLow = ulong.MaxValue;
    private ulong _deferredLabelHigh;
    private nint _deferredLabelBuffer;
    private ulong _deferredLabelDestinationLow = ulong.MaxValue;
    private ulong _deferredLabelDestinationHigh;

    private void HoldLabelCopies(ReadOnlySpan<DeferredLabelCopy> copies)
    {
        foreach (ref readonly var copy in copies)
        {
            _deferredLabelLow = Math.Min(_deferredLabelLow, copy.GuestAddress);
            _deferredLabelHigh = Math.Max(_deferredLabelHigh, copy.GuestAddress + (ulong)copy.Bytes);
            _deferredLabelBuffer = _deferredLabelCopies.Count == 0 && _deferredLabelBuffer == 0
                ? copy.DestinationBuffer
                : _deferredLabelBuffer == copy.DestinationBuffer ? _deferredLabelBuffer : -1;
            _deferredLabelDestinationLow = Math.Min(_deferredLabelDestinationLow, copy.DestinationOffset);
            _deferredLabelDestinationHigh = Math.Max(_deferredLabelDestinationHigh, copy.DestinationOffset + (ulong)copy.Bytes);
            _deferredLabelCopies.Add(copy);
            if (copy.Kind is LabelCopyKind.CpWrite or LabelCopyKind.CpCausal)
            {
                _heldCpWrites++;
            }

            if (DeferredLabelFilterEnabled)
            {
                _deferredGuestPages.Add(copy.GuestAddress, (ulong)copy.Bytes);
                _deferredBufferPages.Add(copy.DestinationOffset, (ulong)copy.Bytes, unchecked((ulong)copy.DestinationBuffer));
            }
            if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled)
                _labelMaxHeldCopies = Math.Max(_labelMaxHeldCopies, _deferredLabelCopies.Count);
        }
    }

    private void ClearHeldLabelCopies()
    {
        _deferredLabelCopies.Clear();
        _causalCpWriteHeld = false;
        _heldCpWrites = 0;
        _labelScanEpoch++;
        if (DeferredLabelFilterEnabled)
        {
            _deferredGuestPages.Clear();
            _deferredBufferPages.Clear();
        }
        _deferredLabelLow = ulong.MaxValue;
        _deferredLabelHigh = 0;
        _deferredLabelBuffer = 0;
        _deferredLabelDestinationLow = ulong.MaxValue;
        _deferredLabelDestinationHigh = 0;
    }

    // Label copies wait for the command buffer's commit instead of the next encoder boundary,
    // and land there behind one barrier. The barrier is a shared event (EncodeLabelBarrier),
    // which publishes the earlier stores before the label but costs far more than the encoder
    // boundary it sits at: GTA V's prologue wrote about 170 labels a frame, each behind its own
    // barrier, and ran at 16 fps against 22.5 with no barrier at all. Work that binds a held
    // copy's bytes lands it first (OrderAfterDeferredCopies), as does a depth-only join or a
    // transfer sharing the compute encoder over them, and a commit lands whatever is left. A
    // label that lands later still only says that the work before it has finished.
    // SHARPEMU_METAL_V2_LABELS_AT_COMMIT=0 lands them at each encoder boundary again.
    internal static readonly bool DefaultLabelsAtCommit =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABELS_AT_COMMIT") != "0";

    internal bool LabelsAtCommit { get; set; } = DefaultLabelsAtCommit;

    // Set by whatever needs the held copies in the stream now; the next encode lands them.
    private bool _landDeferredLabels;
    private long _deferredLabelWrites;

    /// <summary>Labels whose bytes waited for a boundary instead of ending a pass.</summary>
    public long TakeDeferredLabelWrites() => Interlocked.Exchange(ref _deferredLabelWrites, 0);

    // SHARPEMU_METAL_V2_LABEL_BARRIER=0 encodes label copies with no barrier ahead of them;
    // =event uses a device-only MTLEvent, which orders the copy after the work but does not
    // make that work's stores visible to the CPU first (see EncodeLabelBarrier).
    private static readonly string? LabelBarrierMode =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_BARRIER");

    private static readonly bool LabelBarrierEnabled = LabelBarrierMode != "0";

    private static readonly bool LabelBarrierShared = LabelBarrierMode != "event";

    private static readonly nint SelNewEvent = MetalNative.Selector("newEvent");

    private nint _labelBarrierEvent;
    private ulong _labelBarrierValue;

    // The value the event had when the current command buffer took it: its barriers count from here (the stall report).
    private ulong _labelBarrierBefore;
    private long _labelBarriers;

    // The command buffer the current event belongs to, its serial, and the events of earlier
    // command buffers, released once those are done.
    private MetalCommandBuffer _labelBarrierCommandBuffer;
    private ulong _labelBarrierSerial;
    private readonly List<(nint Event, ulong Serial, bool Shared, ulong Value)> _retiredLabelBarrierEvents = [];

    // ---- reusing label-barrier events (SHARPEMU_METAL_V2_LABEL_EVENT_POOL) ----
    //
    // Every command buffer with a label barrier made a new MTLSharedEvent and MTLEvent and released them once it had
    // completed (Demon's Souls: ~20 buffers a frame, ~40 event objects), and that turned out right. An object that only one
    // command buffer signals, however often, costs the GPU nothing extra (a command buffer is one submission here: Metal 4
    // splits it at every signal). One that an earlier command buffer signalled, even one long completed, costs an idle gap
    // of 15-60 us per signal, measured with a synthetic bench by ring size 1 to 64 (subcost/ring.m); depth.m's ~57 us for a
    // label barrier and ~20 us for a write fence, both reusing one object for the run, agree. How much of it a game pays is
    // not measured. SHARPEMU_METAL_V2_LABEL_EVENT_POOL=1 keeps the old pool, for comparison; off by default. At most
    // LabelEventPoolLimit of each kind are kept when it is on.
    internal static readonly bool DefaultLabelEventPool =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_EVENT_POOL") == "1";

    internal bool LabelEventPool { get; set; } = DefaultLabelEventPool;

    private const int LabelEventPoolLimit = 8;
    private readonly Stack<(nint Event, ulong Value)> _sharedLabelEvents = new();
    private readonly Stack<(nint Event, ulong Value)> _deviceLabelEvents = new();
    private long _labelEventsMade;
    private long _labelEventsReused;

    /// <summary>Label-barrier events made and reused, since the last take.</summary>
    internal (long Made, long Reused) TakeLabelEventCounts() =>
        (Interlocked.Exchange(ref _labelEventsMade, 0), Interlocked.Exchange(ref _labelEventsReused, 0));

    private string FormatLabelEventCounts()
    {
        var (made, reused) = TakeLabelEventCounts();
        return $"[made:{made},reused:{reused}]";
    }

    // An event for a new command buffer's barriers and the value last signalled on it (0 for a new one).
    private (nint Event, ulong Value) TakeLabelEvent(bool shared)
    {
        var pool = shared ? _sharedLabelEvents : _deviceLabelEvents;
        ReleaseCompletedLabelBarrierEvents();
        if (pool.TryPop(out var pooled))
        {
            _labelEventsReused++;
            return pooled;
        }

        var made = MetalNative.Send(_device, shared ? SelNewSharedEvent : SelNewEvent);
        if (made != 0)
        {
            _labelEventsMade++;
        }

        return (made, 0);
    }

    private void ReleaseLabelEventPool()
    {
        foreach (var pool in new[] { _sharedLabelEvents, _deviceLabelEvents })
        {
            while (pool.TryPop(out var pooled))
            {
                MetalNative.SendVoid(pooled.Event, SelReleaseLabelEvent);
            }
        }
    }
    private static readonly nint SelReleaseLabelEvent = MetalNative.Selector("release");

    /// <summary>Barriers encoded ahead of label copies since the last call.</summary>
    internal long TakeLabelBarriers() => Interlocked.Exchange(ref _labelBarriers, 0);

    /// <summary>The event label barriers signal and wait on; zero until the first one.</summary>
    internal nint LabelBarrierEvent => _labelBarrierEvent;

    /// <summary>The serials of the command buffers the current label and device barrier events belong to.</summary>
    internal (ulong Label, ulong Device) LabelBarrierSerials => (_labelBarrierSerial, _deviceBarrierSerial);

    /// <summary>
    /// Test seam: makes the barrier events look as if they belonged to the open command buffer's pointer, which is
    /// what Metal does when it allocates a new buffer at the address of a completed one.
    /// </summary>
    internal void AliasLabelBarrierBuffersForTest()
    {
        _labelBarrierCommandBuffer = _commandBuffer;
        _deviceBarrierCommandBuffer = _commandBuffer;
    }

    // The windows are untracked, so Metal orders nothing between the encoders of a
    // command buffer: Apple silicon starts an encoder while the ones before it are still
    // running (the pass profile shows compute encoders starting more than a millisecond
    // before the render pass ahead of them ends). A label copy is an encoder of its own,
    // and without this it could land while the work it reports was still storing. A guest
    // that frees memory on the label then has those stores land in what it freed: Silent
    // Hill's virtual-texture feedback copy wrote 0xFFFFFFFF over a freed block's free-list
    // link and the allocator crashed on the render thread. Signalling an event once all
    // the earlier work has finished and waiting for it makes the copy wait for that work.
    //
    // The event is a shared one because finishing is not the same as being seen. A shader's
    // stores reach memory the CPU reads tens to hundreds of microseconds after the work
    // ends, and a device-only MTLEvent lets the copy run in that gap: measured on an M-series
    // GPU, a label copied behind one was in memory before a fragment shader's earlier store
    // in a quarter of tries and before a compute store in one in twenty, and every CPU store
    // made on seeing the label was then overwritten by the late one. Silent Hill's render
    // thread freed a block that way and its free-list link became feedback-buffer words
    // (0x0400E00EFFFFFFFF). Signalling an MTLSharedEvent - one the CPU can observe - makes
    // the earlier stores visible first; none landed late in hundreds of tries.
    // cpuOrdered: the copies hold a label that must not reach the CPU before the stores encoded ahead of this barrier
    // (CpuOrderedLabels), so the barrier is the shared event whatever the copies' own cache action.
    private void EncodeLabelBarrier(MetalCommandBuffer commandBuffer, ReadOnlySpan<DeferredLabelCopy> copies, bool cpuOrdered = false)
    {
        if (!LabelBarrierEnabled)
        {
            return;
        }

        var cpuVisible = cpuOrdered || !LabelBarrierByCacheAction;
        foreach (ref readonly var copy in copies)
        {
            cpuVisible |= copy.CpuVisible;
        }

        if (cpuVisible)
        {
            EncodeEventBarrier(commandBuffer);
            _labelBarrierKinds[BarrierKindShared]++;
        }
        else
        {
            EncodeDeviceEventBarrier(commandBuffer);
            _labelBarrierKinds[BarrierKindDevice]++;
        }

        Interlocked.Increment(ref _labelBarriers);
    }

    // SHARPEMU_METAL_V2_LABEL_BARRIER_BY_CACHE_ACTION (on; =0 off) orders a batch of label copies none of which the
    // guest asked to be written back for the CPU (RELEASE_MEM / EVENT_WRITE_EOP with no cache action) behind a
    // device-only MTLEvent: the copies still wait for all the work before them, without the shared event's flush
    // for the CPU. Ghost of Tsushima lands ~450 label batches a second for its own dispatches to read; with no
    // shared-event barrier at all it ran ~9% faster (12.46 vs 11.46 fps).
    private static readonly bool LabelBarrierByCacheAction =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_BARRIER_BY_CACHE_ACTION") != "0";

    // A label that raises an interrupt wakes the CPU on it, so it keeps the shared event whatever its cache action.
    private static bool WritesBackForCpu(EndOfPipeWriteKind kind) => kind is not
        (EndOfPipeWriteKind.Write32 or EndOfPipeWriteKind.Write64 or EndOfPipeWriteKind.ClockWrite);

    private nint _deviceBarrierEvent;
    private ulong _deviceBarrierValue;
    private ulong _deviceBarrierBefore;
    private MetalCommandBuffer _deviceBarrierCommandBuffer;
    private ulong _deviceBarrierSerial;

    // EncodeEventBarrier's ordering without its visibility: one device-only event per command buffer.
    private void EncodeDeviceEventBarrier(MetalCommandBuffer commandBuffer)
    {
        var value = NextDeviceBarrierValue(commandBuffer);
        commandBuffer.SignalEvent(_deviceBarrierEvent, value);
        commandBuffer.WaitForEvent(_deviceBarrierEvent, value);
    }

    // The command buffer's device-only event (made on first use in it) and the next value to signal on it.
    private ulong NextDeviceBarrierValue(MetalCommandBuffer commandBuffer)
    {
        if (_deviceBarrierEvent == 0 || commandBuffer != _deviceBarrierCommandBuffer || _deviceBarrierSerial != _submissionSerial)
        {
            if (_deviceBarrierEvent != 0)
            {
                _retiredLabelBarrierEvents.Add((_deviceBarrierEvent, _deviceBarrierSerial, false, _deviceBarrierValue));
            }

            (_deviceBarrierEvent, _deviceBarrierValue) = TakeLabelEvent(shared: false);
            _deviceBarrierBefore = _deviceBarrierValue;
            if (_deviceBarrierEvent == 0)
            {
                throw GpuFatal.Fatal("Metal v2 needs an MTLEvent to order label copies after the work before them.");
            }

            _deviceBarrierCommandBuffer = commandBuffer;
            _deviceBarrierSerial = SubmissionSerial;
        }

        return ++_deviceBarrierValue;
    }

    // Work encoded after this point starts only when everything encoded before it in the
    // command buffer has finished and its stores are visible.
    private void EncodeEventBarrier(MetalCommandBuffer commandBuffer)
    {
        // One event per command buffer. Command buffers overlap on the GPU, and with one event
        // across all of them a later buffer's signal of a lower value could land between an
        // earlier one's signal and its wait, which then waited for a value no one signals
        // again: Black Myth: Wukong's save load stopped with every guest thread waiting on a
        // label and the GPU idle. Within one command buffer the barriers run in order.
        //
        // A command buffer is known by its serial as well as its pointer: a buffer allocated later at a completed
        // buffer's address is a new buffer, and keeping the event (and the old serial it would be retired with) let
        // the pool hand that event to the next buffer while this one still ran on it.
        if (_labelBarrierEvent == 0 || commandBuffer != _labelBarrierCommandBuffer || _labelBarrierSerial != _submissionSerial)
        {
            if (_labelBarrierEvent != 0)
            {
                _retiredLabelBarrierEvents.Add((_labelBarrierEvent, _labelBarrierSerial, LabelBarrierShared, _labelBarrierValue));
            }

            (_labelBarrierEvent, _labelBarrierValue) = TakeLabelEvent(LabelBarrierShared);
            _labelBarrierBefore = _labelBarrierValue;
            if (_labelBarrierEvent == 0)
            {
                throw GpuFatal.Fatal("Metal v2 needs an MTLEvent to order work after the work before it.");
            }

            _labelBarrierCommandBuffer = commandBuffer;
            _labelBarrierSerial = SubmissionSerial;
        }

        var value = ++_labelBarrierValue;
        if (LabelBarrierShared && CpuBarrierWaitsOnDevice)
        {
            EncodeCpuVisibleBarrier(commandBuffer, _labelBarrierEvent, value, EnsureDeviceBarrierEvent(commandBuffer, out var deviceValue), deviceValue, waitOnDevice: true);
            Interlocked.Increment(ref _cpuBarrierWaits[1]);
        }
        else
        {
            EncodeCpuVisibleBarrier(commandBuffer, _labelBarrierEvent, value, 0, 0, waitOnDevice: false);
            if (LabelBarrierShared) Interlocked.Increment(ref _cpuBarrierWaits[0]);
        }

        // Every store encoded before this point is now published for the CPU (a shared event; =event is device-only).
        if (LabelBarrierShared)
        {
            _storesAwaitCpuBarrier = false;
        }
    }

    // SHARPEMU_METAL_V2_LABEL_BARRIER_DEVICE_WAIT (on before macOS 27.3, off from there; =1 on, =0 off): a CPU-visible barrier signals its shared event and then
    // waits on a device-only event signalled right after it, instead of waiting on the shared event itself. The shared
    // signal is what publishes the earlier stores; the wait only has to start the next pass after that signal has run.
    // Apple documents that Metal updates an event "after the GPU finishes the buffer's prior commands"
    // (encodeSignalEvent:value:), but not that a signal waits for an earlier signal's publication, and not that either
    // form makes stores visible to a CPU polling memory mid-buffer: like the shared wait before it, this rests on driver
    // behaviour, measured on an M-series GPU (macOS 27.2) with raw Metal (MetalEndOfPipeOrderTests.LabelRace and
    // probes beyond it). A label copied behind this pair never reached the CPU before an earlier fragment or compute
    // store in 60,000 tries (idle, ten busy CPU threads, a second queue submitting 64 MB stores), and the shared
    // event's value was set every time the CPU saw the label. It is ordering, not delay: the device pair costs nothing
    // on its own and 65-115 us right after a shared signal, so the driver holds it until that signal has finished; a
    // device-only pair with up to 5 ms of added GPU work stays stale in ~all tries, and the shared signal followed by
    // the same GPU time as a delay still lets tries through. Do not reorder (device pair first: 500 of 500 stale) and
    // do not drop the wait (shared signal alone: stale in most tries). The pair costs 60-100 us less GPU time than a
    // wait on the shared event, which goes through the event's CPU side. Demon's Souls pays ~43 of them a frame.
    // Off by default from macOS 27.3 (26C62, M5 Pro) on: there the CPU saw the label before an earlier store in 290-300 of 300
    // tries of this form, and in none of 300 of the wait on the shared event (the same test). A guest that polls such a label
    // then reads results the GPU has not published: one title built broken BVHs from unsorted keys and followed
    // pointers that were still vertex data.
    internal static readonly bool DefaultCpuBarrierWaitsOnDevice = CpuBarrierWaitsOnDeviceBy(
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_BARRIER_DEVICE_WAIT"),
        OperatingSystem.IsMacOSVersionAtLeast(27, 3));

    internal static bool CpuBarrierWaitsOnDeviceBy(string? value, bool deviceWaitLosesOrder) => value switch
    {
        "1" => true,
        "0" => false,
        _ => !deviceWaitLosesOrder,
    };

    internal bool CpuBarrierWaitsOnDevice { get; set; } = DefaultCpuBarrierWaitsOnDevice;

    // shared: waited on the shared event; device: shared signal, device-event wait (CpuBarrierWaitsOnDevice).
    private static readonly string[] CpuBarrierWaitNames = ["shared", "device"];
    private readonly long[] _cpuBarrierWaits = new long[CpuBarrierWaitNames.Length];

    /// <summary>CPU-visible barriers since the last take by how they waited: on the shared event, on a device event.</summary>
    internal long[] TakeCpuBarrierWaits()
    {
        var counts = new long[_cpuBarrierWaits.Length];
        for (var index = 0; index < counts.Length; index++) counts[index] = Interlocked.Exchange(ref _cpuBarrierWaits[index], 0);
        return counts;
    }

    private nint EnsureDeviceBarrierEvent(MetalCommandBuffer commandBuffer, out ulong value)
    {
        value = NextDeviceBarrierValue(commandBuffer);
        return _deviceBarrierEvent;
    }

    /// <summary>
    /// A barrier after which every store encoded before it in the command buffer is visible to the CPU and the next pass
    /// starts only then: signal <paramref name="sharedEvent"/> (an MTLSharedEvent) with <paramref name="sharedValue"/>,
    /// then wait on it, or (<paramref name="waitOnDevice"/>) signal and wait on the device-only
    /// <paramref name="deviceEvent"/> with <paramref name="deviceValue"/> instead. Shared with the device race test.
    /// </summary>
    internal static void EncodeCpuVisibleBarrier(
        MetalCommandBuffer commandBuffer, nint sharedEvent, ulong sharedValue, nint deviceEvent, ulong deviceValue, bool waitOnDevice)
    {
        commandBuffer.SignalEvent(sharedEvent, sharedValue);
        if (!waitOnDevice)
        {
            commandBuffer.WaitForEvent(sharedEvent, sharedValue);
            return;
        }

        commandBuffer.SignalEvent(deviceEvent, deviceValue);
        commandBuffer.WaitForEvent(deviceEvent, deviceValue);
    }

    private void ReleaseCompletedLabelBarrierEvents()
    {
        if (_retiredLabelBarrierEvents.Count == 0)
        {
            return;
        }

        var completed = CompletedSerial;
        _retiredLabelBarrierEvents.RemoveAll(retired =>
        {
            if (retired.Serial > completed)
            {
                return false;
            }

            var pool = retired.Shared ? _sharedLabelEvents : _deviceLabelEvents;
            if (LabelEventPool && pool.Count < LabelEventPoolLimit)
            {
                pool.Push((retired.Event, retired.Value));
            }
            else
            {
                MetalNative.SendVoid(retired.Event, SelReleaseLabelEvent);
            }

            return true;
        });
    }

    private void EncodeLabelCopies(MetalCommandBuffer commandBuffer, ReadOnlySpan<DeferredLabelCopy> copies)
    {
        using var encodeScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandLabelEncode);
        // An occlusion dump's copy reads the prefix sum of the passes before it.
        EncodePendingOcclusionReductions();
        if (!LabelsCpuOrderedNow || !NeedsCpuOrderedLabels(copies, _storesAwaitCpuBarrier))
        {
            EncodeLabelCopySegment(commandBuffer, copies, cpuOrdered: false);
            return;
        }

        // A label after a store the CPU cannot see yet lands behind a CPU-visible barrier recorded after that store.
        PlanCpuOrderedLabels(copies, _storesAwaitCpuBarrier, _cpuOrderedCopies, _cpuOrderedBarriers);
        var ordered = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_cpuOrderedCopies);
        var start = 0;
        var startOrdered = false;
        foreach (var barrier in _cpuOrderedBarriers)
        {
            if (barrier != start)
            {
                EncodeLabelCopySegment(commandBuffer, ordered[start..barrier], startOrdered);
                start = barrier;
            }

            startOrdered = true;
        }

        EncodeLabelCopySegment(commandBuffer, ordered[start..], startOrdered);
        Interlocked.Increment(ref _cpuOrderedLandings);
        _cpuOrderedCopies.Clear();
    }

    private readonly List<DeferredLabelCopy> _cpuOrderedCopies = [];
    private readonly List<int> _cpuOrderedBarriers = [];
    private long _cpuOrderedLandings;

    /// <summary>Landings whose labels waited behind a CPU-visible barrier for a store before them (CpuOrderedLabels).</summary>
    internal long CpuOrderedLandings => Interlocked.Read(ref _cpuOrderedLandings);

    // One barrier, then the copies in order, in one blit encoder or one scatter dispatch.
    private void EncodeLabelCopySegment(MetalCommandBuffer commandBuffer, ReadOnlySpan<DeferredLabelCopy> copies, bool cpuOrdered)
    {
        if (copies.IsEmpty)
        {
            return;
        }

        try
        {
            EncodeLabelCopySegmentCore(commandBuffer, copies, cpuOrdered);
        }
        finally
        {
            // After the barrier (which clears it): the stores of this segment are not published by it.
            _storesAwaitCpuBarrier |= HasStore(copies);
        }
    }

    private void EncodeLabelCopySegmentCore(MetalCommandBuffer commandBuffer, ReadOnlySpan<DeferredLabelCopy> copies, bool cpuOrdered)
    {
        if (TryEncodeLabelScatter(commandBuffer, copies, cpuOrdered))
        {
            return;
        }

        EncodeLabelBarrier(commandBuffer, copies, cpuOrdered);
        var encoder = PassProfileEnabled
            ? PassProfileOpenEncoder(commandBuffer, MetalProfiledEncoder.Blit, $"label-copies n={copies.Length}")
            : commandBuffer.BlitEncoder();
        MetalMemoryTelemetry.BlitEncoders.Add();
        if (encoder.IsNull)
        {
            throw GpuFatal.Fatal("A Metal blit encoder could not be created for an end-of-pipe label.");
        }

        WaitForPreviousEncoder(encoder, render: false);
        try
        {
            foreach (ref readonly var copy in copies)
            {
                encoder.CopyBuffer(
                    copy.StagingBuffer,
                    (nuint)copy.StagingOffset,
                    copy.DestinationBuffer,
                    (nuint)copy.DestinationOffset,
                    (nuint)copy.Bytes);
            }
        }
        finally
        {
            UpdateEncoderFence(encoder, render: false);
            encoder.EndEncoding();
        }
    }

    /// <summary>
    /// Copies every label that waited for a boundary. Called where no encoder is open and
    /// before the next one is created, so the bytes land after the work the labels report
    /// and before whatever follows them.
    /// </summary>
    // Whether a copy waiting for the end of the open encoder lands in these guest bytes.
    private bool DeferredLabelCopiesTouch(ulong address, ulong size)
    {
        if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) _labelLookupQueries++;
        if (address >= _deferredLabelHigh || address + size <= _deferredLabelLow)
        {
            if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) _labelHullRejects++;
            return false;
        }

        var held = _deferredLabelCopies.Count;
        ref var memo = ref _labelScanMemo[
            LabelScanMemoEnabled
                ? (int)(((address ^ (size * 0x9E3779B97F4A7C15UL)) * 0xFF51AFD7ED558CCDUL) >> (64 - LabelScanMemoBits))
                : 0];
        var from = 0;
        if (LabelScanMemoEnabled && memo.Epoch == _labelScanEpoch && memo.Address == address && memo.Size == size)
        {
            from = memo.Scanned;
            if (from == held)
            {
                return false;
            }
        }

        if (DeferredLabelFilterEnabled && !_deferredGuestPages.MayOverlap(address, size))
        {
            if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) _labelPageRejects++;
            RememberLabelScan(ref memo, address, size, held);
            return false;
        }

        var copies = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_deferredLabelCopies);
        for (var index = from; index < copies.Length; index++)
        {
            ref readonly var copy = ref copies[index];
            if (copy.GuestAddress < address + size && address < copy.GuestAddress + (ulong)copy.Bytes)
            {
                NoteLabelScan(index + 1 - from);
                _labelTouchClass = LabelForceIndex(in copy);
                return true;
            }
        }

        NoteLabelScan(copies.Length - from);
        RememberLabelScan(ref memo, address, size, held);
        return false;
    }

    // Only an answer of "no copy touches it" is kept: a touch lands the copies, which clears them.
    private void RememberLabelScan(ref LabelScanMemo memo, ulong address, ulong size, int scanned)
    {
        if (!LabelScanMemoEnabled)
        {
            return;
        }

        memo.Address = address;
        memo.Size = size;
        memo.Epoch = _labelScanEpoch;
        memo.Scanned = scanned;
    }

    // Buffer identity is part of the page key: aliases with different guest addresses
    // must still land before a binding to the same native buffer bytes.
    private bool DeferredLabelCopiesTouch(in MetalGuestRange range)
    {
        if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) _labelLookupQueries++;
        if (_deferredLabelBuffer != -1 &&
            (range.Buffer != _deferredLabelBuffer ||
             range.Offset >= _deferredLabelDestinationHigh || range.Offset + range.Size <= _deferredLabelDestinationLow))
        {
            if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) _labelHullRejects++;
            return false;
        }
        if (DeferredLabelFilterEnabled &&
            !_deferredBufferPages.MayOverlap(range.Offset, range.Size, unchecked((ulong)range.Buffer)))
        {
            if (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled) _labelPageRejects++;
            return false;
        }

        var copies = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_deferredLabelCopies);
        for (var index = 0; index < copies.Length; index++)
        {
            ref readonly var copy = ref copies[index];
            if (copy.DestinationBuffer == range.Buffer &&
                copy.DestinationOffset < range.Offset + range.Size &&
                range.Offset < copy.DestinationOffset + (ulong)copy.Bytes)
            {
                NoteLabelScan(index + 1);
                return true;
            }
        }

        NoteLabelScan(copies.Length);
        return false;
    }

    /// <summary>
    /// Whether a binding over a held copy's bytes lands it first (OrderAfterDeferredCopies): held to
    /// the commit, or held for an open compute encoder or render pass the work records into. With
    /// no encoder open and copies held to an encoder boundary, the next encoder lands them before
    /// any work. The read-binding memo refuses a hit exactly where this holds, so a hit never
    /// skips a landing the full path makes.
    /// </summary>
    internal bool HeldCopiesOrderBeforeBinds => !_computeEncoder.IsNull || !_renderEncoder.IsNull || LabelsAtCommit;

    /// <summary>
    /// A draw or dispatch about to bind these guest bytes runs after the command-processor
    /// writes recorded before it: one still waiting for the open encoder to end - a compute
    /// encoder, or a render pass the draw itself records into - would land after the work
    /// instead, so the encoder ends here and the copies are encoded at that boundary.
    /// </summary>
    internal void OrderAfterDeferredCopies(ulong address, ulong size, LabelLandCause cause = LabelLandCause.Other)
    {
        // A fill the open pass holds is ordered the same way (MetalRenderHost.DeferredFills.cs).
        LandDeferredFillsOver(address, size);
        _labelTouchClass = -1;
        // Held for the open render pass too (SHARPEMU_METAL_V2_LABELS_AT_COMMIT=0): a draw of that pass that reads the bytes
        // (a buffer binding, indirect arguments, a texture over the guest window) ran before the copy.
        if (_deferredLabelCopies.Count == 0 || !HeldCopiesOrderBeforeBinds ||
            (size != ulong.MaxValue && !DeferredLabelCopiesTouch(address, size)))
        {
            return;
        }

        if (size != ulong.MaxValue)
        {
            NoteLabelForce(size);
        }

        // Held to the commit, a copy whose bytes this work binds lands here instead: the work
        // reads or writes them, and must see the copy, or overwrite it, in stream order.
        _landDeferredLabels = true;
        _labelLandCause = cause;
        if (!_computeEncoder.IsNull && TryLandHeldCopiesInComputeEncoder())
        {
            // Copies the CPU need not see first land in the open compute encoder (MetalRenderHost.LabelScatter.cs).
            return;
        }

        if (!_computeEncoder.IsNull || !_renderEncoder.IsNull)
        {
            EndEncoders(PassEndCause.Other);
        }

        EncodeDeferredLabelCopies();
    }

    // boundary: what the landing is counted as when no site asked for it (copies held to encoder boundaries).
    private void EncodeDeferredLabelCopies(LabelLandCause boundary = LabelLandCause.Other)
    {
        if (_encodingDeferredLabels)
        {
            return;
        }

        if (_deferredLabelCopies.Count == 0)
        {
            _labelLandCause = LabelLandCause.None;
            return;
        }

        if (LabelsAtCommit && !_landDeferredLabels)
        {
            return;
        }

        _landDeferredLabels = false;
        var cause = _labelLandCause == LabelLandCause.None ? boundary : _labelLandCause;
        _labelLandCause = LabelLandCause.None;

        _encodingDeferredLabels = true;
        try
        {
            var copies = _deferredLabelCopies.Count;
            var held = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_deferredLabelCopies);
            NoteLabelLanding(held, cause);
            EncodeLabelCopies(EnsureCommandBuffer(), held);
            ClearHeldLabelCopies();
            // Names the blit or scatter encoder's own record; the event barrier before it is gap.
            if (PassProfileEnabled)
            {
                PassProfileNoteBetween($"label-copies n={copies}");
            }
        }
        finally
        {
            _encodingDeferredLabels = false;
        }
    }

    private ulong _pendingLabelWrites;
    private ulong _labelWakeSerial;

    // DSTRACE §4.7 LENC: how the label just recorded was encoded, and into which serial.
    private ulong _dsLabelDeferred;
    private ulong _dsLabelSerial;

    // DSTRACE §4.7 LLAND: the highest serial the host has been told completed, from either the
    // completion thread (label wake) or the worker (completion poll). One record per advance:
    // a label recorded into serial s has landed at the first LLAND whose serial is >= s.
    private long _dsLandedSerial;

    private void DsNoteLabelsLanded(ulong serial)
    {
        if (!DsTrace.Armed)
        {
            return;
        }

        var landed = (long)serial;
        var previous = Volatile.Read(ref _dsLandedSerial);
        while (landed > previous)
        {
            var seen = Interlocked.CompareExchange(ref _dsLandedSerial, landed, previous);
            if (seen == previous)
            {
                DsTrace.Emit(DsEv.LLAND, serial);
                return;
            }

            previous = seen;
        }
    }
    private long _gpuTimedLabels;
    private long _labelsWithoutWindow;

    /// <summary>Labels the GPU wrote itself, and labels with no window to write.</summary>
    public (long GpuTimed, long WithoutWindow) TakeLabelCounters() =>
        (Interlocked.Exchange(ref _gpuTimedLabels, 0), Interlocked.Exchange(ref _labelsWithoutWindow, 0));

    /// <summary>
    /// Writes an end-of-pipe label's bytes into guest memory. The interpreter leaves
    /// them to the host (<see cref="DefersEndOfPipeLabels"/>) because it runs ahead of
    /// the GPU by design: publishing a label when its packet is parsed tells the guest
    /// that work still queued has finished, and the guest then overwrites the constants
    /// and vertex data that work has yet to read. Superliminal's level rendered from
    /// whatever had replaced its view-projection matrix by the time the GPU got to it,
    /// which came out as a degenerate clip position and an empty G-buffer.
    /// </summary>
    private void PublishEndOfPipeLabel(in EndOfPipeWrite write)
    {
        var bytes = EndOfPipeLabelBytes(write.Kind);
        if (bytes == 0 || !DefersEndOfPipeLabel(write.Kind))
        {
            // No payload, or the interpreter already wrote these bytes.
            return;
        }

        if (write.Destination == 0 || (ulong)bytes > ulong.MaxValue - write.Destination)
        {
            throw Fatal(
                $"An end-of-pipe label has an invalid range: address=0x{write.Destination:X16} bytes={bytes}.");
        }

        Span<byte> payload = stackalloc byte[8];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(payload, write.Value);
        if (!StoreGuest(write.Destination, payload[..bytes]))
        {
            throw Fatal(
                $"An end-of-pipe label cannot be written to guest memory: " +
                $"address=0x{write.Destination:X16} bytes={bytes}.");
        }

        if (CommandProcessorWriteHistory.Enabled)
        {
            CommandProcessorWriteHistory.Record(-1, write.Destination, bytes,
                bytes == sizeof(uint) ? (uint)write.Value : write.Value, GpuClobberDiagnostics.LandedKind(write.Kind), deferred: true);
        }
    }

    /// <summary>
    /// Publishes a label the GPU did not write, from the completion that reports its work,
    /// and stops owing it.
    /// </summary>
    private void PublishHostLabel(in EndOfPipeWrite label, CompletionStore owed)
    {
        var published = label;
        LandOwedStore(owed, () =>
        {
            if (published.ReferenceClock)
            {
                PublishClockAtCompletion(in published);
            }
            else
            {
                PublishEndOfPipeLabel(in published);
            }
        });
    }

    /// <summary>
    /// Publishes a clock label with the reference clock as it is now, from the completion
    /// of the work recorded before it.
    /// </summary>
    /// <remarks>
    /// The completion runs once the GPU signalled that submission, so the value is at least
    /// the time that work finished, plus the time the host took to notice. Completions run
    /// one at a time in submission order, so clocks published here never go backwards.
    /// </remarks>
    private void PublishClockAtCompletion(in EndOfPipeWrite label)
    {
        var sampled = label with { Value = GpuReferenceClock.Read() };
        PublishEndOfPipeLabel(in sampled);
        Interlocked.Increment(ref _clockCompletionLabels);
        if (EndOfPipeTrace)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][EOP] clock kind={label.Kind} address=0x{label.Destination:X16} " +
                $"value=0x{sampled.Value:X16} parsed=0x{label.Value:X16} " +
                $"late_us={(long)(sampled.Value - label.Value) / 100} sampling=completion");
        }
    }

    // Labels a completion still has to publish; nonzero sends every later label there too.
    private long _owedHostLabels;
    private long _orderedHostLabels;

    /// <summary>Labels published by a completion only to stay behind an older owed one.</summary>
    public long TakeOrderedHostLabels() => Interlocked.Exchange(ref _orderedHostLabels, 0);

    /// <summary>
    /// End-of-pipe writes of a stream land in the order they were recorded.
    /// </summary>
    /// <remarks>
    /// A label the GPU cannot write - no window covers it, or the GPU copy was refused - is
    /// published by the completion of its submission, which runs after the GPU finished it
    /// and the host noticed. A later label the GPU writes itself lands as soon as the GPU
    /// reaches it, which is earlier, so without this the newer signal is in memory first:
    /// a guest that recycles memory on it (Demon's Souls gates command memory on GPU-written
    /// signals) then has the older label land in what it already reused. Completions run in
    /// submission order, so while any label is owed, later ones are published there as well.
    /// SHARPEMU_METAL_V2_EOP_ORDERED=0 lets a later label be written by the GPU regardless.
    /// </remarks>
    internal bool OrderedEndOfPipe { get; set; } = OrderedEndOfPipeDefault;

    private static readonly bool OrderedEndOfPipeDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_EOP_ORDERED") != "0";

    internal static bool MayEncodeLabelOnGpu(bool ordered, long owedHostLabels) => !ordered || owedHostLabels == 0;

    // SHARPEMU_METAL_V2_GPU_LABELS=0 goes back to publishing every label from the
    // completion that reports its work. That is correct, but a
    // completion costs a command buffer flush and then waits to be told the submission
    // finished, so a title that writes a label per render pass pays both per pass:
    // measured at 9.5 fps against 24. The GPU writing the label where its packet sits
    // says the same thing and costs neither, which is why it is the default.
    // SHARPEMU_FRAME_OVERLAP_PROBE=1 forces host-landed labels: the probe publishes what completions land.
    // Settable so tests run the completion-landed path without the environment variable.
    internal bool GpuTimedLabels { get; set; } = GpuTimedLabelsDefault;

    private static readonly bool GpuTimedLabelsDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GPU_LABELS") != "0" &&
        !SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled;

    // SHARPEMU_END_OF_PIPE_SOFT_WAITS: another queue's wait met by a label this host defers (read from the queue's
    // pending labels at parse time, long before the GPU reaches the label) waits softly for the release as it would
    // for a label written as parsed: the label takes a landing, RecordEndOfPipe names the serial the label rides and
    // that serial's completion reaches the queue (RecordLanding). SHARPEMU_METAL_V2_DEFERRED_LABEL_LANDINGS=0 gives
    // deferred labels no landing again (soft waits then only follow labels published as parsed).
    private static readonly bool DeferredLabelLandings =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DEFERRED_LABEL_LANDINGS") != "0";

    public bool RecordsDeferredLabelLandings => DeferredLabelLandings;

    // Worker, where the release is recorded: the buffer being recorded holds it, so the release has completed once
    // that serial has; its completion tells the queue (the soft wait then passes as complete, not at its cap).
    private void RecordLanding(EndOfPipeLanding landing)
    {
        var serial = SubmissionSerial;
        landing.Recorded(serial);
        QueueOperandWake(serial);
        Interlocked.Increment(ref _recordedLandings);
    }

    private long _recordedLandings;

    internal long RecordedLandings => Interlocked.Read(ref _recordedLandings);

    /// <summary>
    /// The interpreter must never publish label bytes itself on this host: it parses a
    /// packet long before the GPU runs the work the label reports, and a guest told that
    /// work has finished reuses the memory it still has to read. See
    /// <see cref="TryEncodeEndOfPipeLabel"/> and <see cref="PublishEndOfPipeLabel"/>.
    /// </summary>
    public bool DefersEndOfPipeLabels => !PublishLabelsWhenParsed;

    // Precise GPU snapshots preserve query ordering. The disable switch retains
    // conservative pairs; the diagnostic audit changes no guest dumps.
    public bool PublishesSyntheticOcclusionDumps => !NativeOcclusionEnabled;

    // A deferred label is encoded into the command buffer being recorded, before it is
    // committed, so it has landed once that submission completes.
    // On the command thread the buffer the label will ride is not open yet: the worker's serial is a
    // provisional tick (too early only makes a wait read memory again), and the worker gives the real
    // one when it records the label (RecordEndOfPipe).
    // SHARPEMU_FRAME_OVERLAP_PROBE=1: no completion tick lands a host-published label; its publication does
    // (QueueCompletion lands it in the queue once it wrote the bytes).
    public ulong PendingLabelTick => !PendingLabelsVisible ? 0 :
        SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled ? ulong.MaxValue :
        OnCommandThread ? Volatile.Read(ref _submissionSerial) : SubmissionSerial;

    private static readonly bool PendingLabelsVisible =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_PENDING_LABELS") != "0";

    /// <summary>
    /// Every end-of-pipe write waits for the work it reports, a clock included.
    /// </summary>
    /// <remarks>
    /// End-of-pipe writes of a queue retire in order, so a clock lands with the labels before
    /// it. Guests (Demon's Souls) gate memory reuse on it: published at parse time it let a
    /// command buffer be recycled while an older deferred label to it was still owed.
    /// SHARPEMU_METAL_V2_EOP_CLOCKS=parse opts back into publishing clocks as parsed.
    /// </remarks>
    public bool DefersEndOfPipeLabel(EndOfPipeWriteKind kind) =>
        DefersLabelKind(kind, DefersEndOfPipeLabels, ClockSampling == EndOfPipeClockSampling.Parse);

    internal static bool DefersLabelKind(EndOfPipeWriteKind kind, bool defersLabels, bool publishClocksWhenParsed) =>
        defersLabels &&
        (!publishClocksWhenParsed || kind is not (EndOfPipeWriteKind.ClockWrite or EndOfPipeWriteKind.ClockWriteBack));

    /// <summary>
    /// When a clock label's value is sampled: SHARPEMU_METAL_V2_EOP_CLOCKS=deferred (the
    /// default), =completion, =completion-strict or =parse.
    /// </summary>
    /// <remarks>
    /// An end-of-pipe timestamp is the time the work before it finished. The interpreter
    /// samples the clock as it parses the packet, which on this host is well before the GPU
    /// runs that work, so a frame bracketed by two such stamps measures how long the stream
    /// took to parse rather than to render. Demon's Souls feeds them to its dynamic
    /// resolution: it saw a GPU frame far below the real ~38 ms and stayed at 3840x2160.
    /// Completion leaves the label to the completion of the work before it, which samples
    /// the clock again. That costs what any host-published label costs: a command buffer
    /// flush unless the work already went out, the wait for the host to notice, and every
    /// later label and command-processor write sent through completions while the clock is
    /// owed, so a guest that sees a later fence never reads an older clock.
    /// Deferred lands the parse-time value in order with the labels, as the GPU reaches it;
    /// parse writes it as parsed. Measured on Demon's Souls (2026-10-15, runs
    /// goal-phase-9-clock-*): completion did not change the game's render resolution in
    /// the cinematic, title or character creation (the scene stays 2560x1440 and character
    /// creation 3840x2160 in both modes) while the worker's host waits doubled (host_wait_ms
    /// 1380 vs 730 per 2 s) and the title lost ~20% frame rate, so deferred is the default
    /// until gameplay shows the scaler reacting to completion-time stamps.
    /// </remarks>
    internal EndOfPipeClockSampling ClockSampling { get; set; } = ClockSamplingDefault;

    internal static EndOfPipeClockSampling ParseClockSampling(string? value) => value switch
    {
        "completion" => EndOfPipeClockSampling.Completion,
        "completion-strict" => EndOfPipeClockSampling.CompletionStrict,
        "parse" => EndOfPipeClockSampling.Parse,
        _ => EndOfPipeClockSampling.Deferred,
    };

    private static readonly EndOfPipeClockSampling ClockSamplingDefault =
        ParseClockSampling(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_EOP_CLOCKS"));

    internal static bool IsClockLabel(in EndOfPipeWrite write) =>
        write.ReferenceClock || write.Kind is EndOfPipeWriteKind.ClockWrite or EndOfPipeWriteKind.ClockWriteBack;

    private bool SamplesClockAtCompletion(in EndOfPipeWrite write) =>
        ClockSampling is EndOfPipeClockSampling.Completion or EndOfPipeClockSampling.CompletionStrict &&
        IsClockLabel(in write) &&
        EndOfPipeLabelBytes(write.Kind) != 0 && DefersEndOfPipeLabel(write.Kind);

    private string ClockSamplingTrace(in EndOfPipeWrite write) => IsClockLabel(in write)
        ? " sampling=" + (SamplesClockAtCompletion(in write) ? "completion"
            : DefersEndOfPipeLabel(write.Kind) ? "deferred" : "parse")
        : string.Empty;

    /// <summary>
    /// Whether a host label's completion may wait for the next commit instead of forcing one.
    /// </summary>
    /// <remarks>
    /// In completion mode a clock never commits the buffer: its completion rides the next
    /// commit that carries the work before it, and its value is when the GPU finished that
    /// whole submission. That can overstate the work by the rest of the buffer, but the
    /// frame's first and last stamps move the same way, so the gap between them still
    /// tracks the GPU frame. A label held behind an owed clock cannot land before the clock
    /// does, so committing for it buys nothing either. Commits still come from the frame
    /// flush, coalescing limits, the worker parking, and a wait packet polling the bytes.
    /// </remarks>
    private bool RidesNextCommit(bool clock) =>
        ClockSampling == EndOfPipeClockSampling.Completion &&
        (clock || Volatile.Read(ref _owedClockLabels) != 0);

    // Host labels in the open buffer whose completions wait for its commit; cleared by it.
    private readonly List<(ulong Address, int Bytes)> _lazyLabelRanges = [];
    private long _lazyLabelCompletions;

    /// <summary>Host label completions that rode the next commit instead of forcing one.</summary>
    public long TakeLazyLabelCompletions() => Interlocked.Exchange(ref _lazyLabelCompletions, 0);

    private bool CoversLazyLabel(ulong address, ulong size)
    {
        foreach (var (start, bytes) in _lazyLabelRanges)
        {
            if (address < start + (ulong)bytes && start < address + size)
            {
                return true;
            }
        }

        return false;
    }

    // Clock labels a completion owes; nonzero means a label refused the GPU is held behind one.
    private long _owedClockLabels;
    private long _clockCompletionLabels;
    private long _clockForcedLabels;

    private void CountClockForcedLabel()
    {
        if (Volatile.Read(ref _owedClockLabels) != 0)
        {
            Interlocked.Increment(ref _clockForcedLabels);
        }
    }

    /// <summary>
    /// Clock labels sampled and written at completion, and labels or command-processor
    /// writes sent through completions because a clock was owed.
    /// </summary>
    public (long Completion, long Forced) TakeClockLabelCounters() =>
        (Interlocked.Exchange(ref _clockCompletionLabels, 0), Interlocked.Exchange(ref _clockForcedLabels, 0));

    // SHARPEMU_METAL_V2_EOP_TRACE=1 names every label: what it is, where it goes, which
    // submission carries it and how long that submission took to land. A title that gives
    // up waiting for one is only diagnosable against that list.
    private static readonly bool EndOfPipeTrace =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_EOP_TRACE") == "1";

    // SHARPEMU_METAL_V2_EOP_IMMEDIATE=1 restores publishing a label as its packet is
    // parsed. It is wrong — it tells the guest that work still queued has finished — and
    // it is here to tell a title that depends on the early value apart from one that
    // merely runs slower without it.
    private static readonly bool PublishLabelsWhenParsed =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_EOP_IMMEDIATE") == "1";

    // The completion runs once the GPU finishes everything recorded so far, so the
    // command buffer is committed right away instead of waiting for the next flush.
    // An end-of-pipe write the guest waits on only has to wait for the GPU work
    // recorded before it. When every submission that carries work has already
    // finished, "after the GPU drains" is true now, and running the completion here
    // saves the guest a whole submission round trip: on this host that is tens of
    // milliseconds even when nothing is wrong, and far more when something is.
    // Ordering is kept by only doing it while no earlier completion is outstanding.
    private static readonly bool InlineCompletions =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_INLINE_EOP") != "0";

    private long _inlineCompletionCount;

    /// <summary>End-of-pipe completions that ran without a GPU round trip.</summary>
    public long TakeInlineCompletions() => Interlocked.Exchange(ref _inlineCompletionCount, 0);

    /// <param name="lazyLabel">
    /// A label whose completion may ride the next commit instead of forcing one (see
    /// <see cref="RidesNextCommit"/>): the worker commits it when it parks, and a wait
    /// packet polling these bytes commits it through the Poll cause.
    /// </param>
    /// <param name="atRealCompletion">
    /// SHARPEMU_FRAME_OVERLAP_PROBE=1 only: work that runs at the real completion, after
    /// <paramref name="work"/>, and is never published early.
    /// </param>
    /// <param name="probeRange">SHARPEMU_FRAME_OVERLAP_PROBE=1 only: the bytes the work writes.</param>
    /// <returns>The serial whose completion runs the work, or 0 when it ran here already.</returns>
    private ulong QueueCompletion(
        Action work,
        (ulong Address, int Bytes)? lazyLabel = null,
        Action? atRealCompletion = null,
        (ulong Address, int Bytes) probeRange = default)
    {
        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled && probeRange.Bytes > 0)
        {
            // SHARPEMU_FRAME_OVERLAP_PROBE=1: the queue holds what these bytes will be (a pending label with
            // no completion tick) until this publication has written them, whenever it runs.
            var publish = work;
            var landed = probeRange;
            work = () =>
            {
                publish();
                _commandStream?.LandPendingLabels(landed.Address, (ulong)landed.Bytes, _memory);
            };
        }

        if (InlineCompletions && LastWorkSerial <= CompletedSerial && _completions.PendingCount == 0)
        {
            Interlocked.Increment(ref _inlineCompletionCount);
            work();
            atRealCompletion?.Invoke();
            return 0;
        }

        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled)
        {
            // SHARPEMU_FRAME_OVERLAP_PROBE=1 (unguarded): the open frame may publish it early.
            work = _overlapProbe!.Track(work, atRealCompletion, probeRange.Address, (ulong)Math.Max(0, probeRange.Bytes));
        }

        // Nothing has been recorded since the last flush, so everything this completion
        // waits for is in the submission already committed: it rides that one's serial
        // and needs no flush of its own. A run of end-of-pipe labels with no work
        // between them is the common shape, and flushing once per label turned a frame
        // into hundreds of empty submissions.
        var pending = LastWorkSerial;
        var queued = System.Diagnostics.Stopwatch.GetTimestamp();
        if (pending != 0 && pending <= _previousSerial)
        {
            Enqueue(pending);
            return pending;
        }

        var serial = SubmissionSerial;
        Enqueue(serial);
        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled)
        {
            // SHARPEMU_FRAME_OVERLAP_PROBE=1: a record-time-known publication never commits the buffer for
            // itself; it rides the next commit (stream coalescing, the frame flush, the worker parking, a poll).
            if (probeRange.Bytes > 0)
            {
                _lazyLabelRanges.Add(probeRange);
            }

            _pendingLabelWrites++;
            Interlocked.Increment(ref _lazyLabelCompletions);
            return serial;
        }

        if (lazyLabel is { } open && pending == serial)
        {
            // The work before it is in the open buffer, which some commit takes out anyway.
            _lazyLabelRanges.Add(open);
            _pendingLabelWrites++;
            Interlocked.Increment(ref _lazyLabelCompletions);
            return serial;
        }

        FlushCommandBuffer(MetalFlushCause.Completion);
        return serial;

        void Enqueue(ulong on) => _completions.Enqueue(on, () =>
        {
            var ran = System.Diagnostics.Stopwatch.GetTimestamp();
            Interlocked.Add(ref _completionLatencyTicks, ran - queued);
            Interlocked.Increment(ref _completionCount);
            ReportSlowCompletion(on, queued, ran);
            work();
        });
    }

    // An end-of-pipe completion the guest is waiting on that took long enough to cost
    // frames. The two halves are what separate the causes: the GPU not having
    // finished the submission, and the host not having noticed that it had.
    private void ReportSlowCompletion(ulong serial, long queued, long ran)
    {
        var frequency = System.Diagnostics.Stopwatch.Frequency;
        if (ran - queued <= frequency / 20 || _slowCompletionReports >= 4)
        {
            return;
        }

        Interlocked.Increment(ref _slowCompletionReports);
        var observed = _completions.LastSignalObservedTimestamp;
        var noticedMs = observed == 0 ? -1.0 : (ran - observed) * 1000.0 / frequency;
        Console.Error.WriteLine(
            $"[METAL-V2][SLOW-EOP] serial={serial} latency_ms={(ran - queued) * 1000.0 / frequency:F1} " +
            $"gpu_ms={(observed == 0 ? -1.0 : (observed - queued) * 1000.0 / frequency):F1} " +
            $"noticed_ms={noticedMs:F1} signalled={_completions.SignaledValue} " +
            $"pending={_completions.PendingCount}");
    }

    private int _slowCompletionReports;

    /// <summary>Resets the per-window budget for slow end-of-pipe reports.</summary>
    public void ResetSlowCompletionReports() => Interlocked.Exchange(ref _slowCompletionReports, 0);

    private long _completionLatencyTicks;
    private long _completionCount;

    /// <summary>How long end-of-pipe completions waited for the GPU since the last read.</summary>
    public (long Count, double Milliseconds) TakeCompletionLatency()
    {
        var count = Interlocked.Exchange(ref _completionCount, 0);
        var ticks = Interlocked.Exchange(ref _completionLatencyTicks, 0);
        return (count, ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
    }

    private readonly EndOfPipeEvents _endOfPipeEvents = new();

    public void TriggerInterrupt(int eventId, uint contextId)
    {
        if (PostToWorker(() => TriggerInterrupt(eventId, contextId), SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.GateItemKind.Event))
        {
            return;
        }

        DrainDraws();
        _endOfPipeEvents.TriggerInterrupt(eventId, contextId);
    }

    public bool HasFlipSlot()
    {
        if (OnCommandThread)
        {
            if (AsyncFlip)
            {
                // The flips posted and not yet captured will each take a slot when the worker reaches them.
                return HasFlipSlotWithPostedFlips();
            }

            var hasSlot = false;
            RunTagged(() => hasSlot = HasFlipSlot());
            return hasSlot;
        }

        return _flipTarget?.HasFlipSlot() ?? true;
    }

    // Where each flip this interval ended up. Every flip that reaches CaptureFlip counts
    // as an attempt and then lands in exactly one of the three outcomes, so attempts
    // staying at zero means the guest never asked for a flip at all.
    private long _flipAttempts;
    private long _flipsWithoutBuffer;
    private long _flipsDiscarded;
    private long _flipsPublished;
    private long _flipsRefreshed;

    internal readonly record struct FlipCounters(
        long Attempts, long WithoutBuffer, long Discarded, long Published, long Refreshed);

    internal FlipCounters TakeFlipCounters() => new(
        Interlocked.Exchange(ref _flipAttempts, 0),
        Interlocked.Exchange(ref _flipsWithoutBuffer, 0),
        Interlocked.Exchange(ref _flipsDiscarded, 0),
        Interlocked.Exchange(ref _flipsPublished, 0),
        Interlocked.Exchange(ref _flipsRefreshed, 0));

    public ulong PrepareFlip(int handle, int index, int flipMode, long flipArgument)
    {
        if (OnCommandThread)
        {
            if (AsyncFlip)
            {
                // The capture is queued at the flip's place in the stream; the parser goes on (FlipCopy.cs).
                return PostFlipCapture(handle, index, flipMode, flipArgument);
            }

            var request = 0UL;
            RunTagged(() => request = PrepareFlip(handle, index, flipMode, flipArgument));
            return request;
        }

        DrainDraws();
        var result = VideoOutBackendServices.TryReserveFlipRequest(
            handle, index, flipMode, flipArgument, gpuQueued: true, out var requestId);
        if (result != 0)
        {
            throw Fatal(
                $"Could not submit the GPU flip: result=0x{result:X8} handle={handle} index={index} mode={flipMode} arg={flipArgument}.");
        }

        if (requestId == 0)
        {
            throw Fatal("The GPU flip submission returned a request id of zero.");
        }

        try
        {
            CaptureFlip(handle, index, requestId, flipMode, flipArgument, gpuQueued: true);
        }
        catch
        {
            VideoOutBackendServices.CancelFlip(requestId);
            throw;
        }

        return requestId;
    }

    public bool IsFlipDone(int handle, int index) => VideoOutBackendServices.IsFlipDone(handle, index);

    // A recorded end-of-pipe flip (sceAgcDcbSetFlip) reached its place in the stream: video-out reserved it as a
    // GPU-queued flip and the interpreter released it (VideoOutBackendServices.ReleaseAgcFlip). Captured like any GPU
    // flip, with its mode and argument, under the request it already has: posted to the worker with
    // SHARPEMU_METAL_V2_ASYNC_FLIP (the parser goes on), at once otherwise. Upstream's Vulkan presenter does the same.
    public void PrepareRecordedGpuFlip(int queueId, int handle, int index, ulong requestId, int mode, long argument)
    {
        if (requestId == 0)
        {
            throw Fatal($"A recorded GPU flip has no request: handle={handle} index={index} mode={mode} arg={argument}.");
        }

        if (OnCommandThread)
        {
            if (AsyncFlip)
            {
                _ = PostFlipCapture(handle, index, mode, argument, recordedId: requestId);
                return;
            }

            RunTagged(() => PrepareRecordedGpuFlip(queueId, handle, index, requestId, mode, argument));
            return;
        }

        DrainDraws();
        CaptureFlip(handle, index, requestId, mode, argument, gpuQueued: true);
    }

    public void PrepareCpuFlip(int handle, int index, ulong requestId)
    {
        if (RunOnWorker(() => PrepareCpuFlip(handle, index, requestId)))
        {
            return;
        }

        DrainDraws();
        CaptureFlip(handle, index, requestId, flipMode: 0, flipArg: 0, gpuQueued: false);
    }

    // The display surface is a cached image like any other; the flip hands its
    // MTLTexture to the presenter, so no pixel ever travels through the CPU.
    // Where a flip stops before it reaches the presenter. A title that shows a
    // frame while guest_fps stays zero is presenting through the CPU path, and
    // these say which step dropped the GPU one.
    internal static long FlipsCaptured;
    internal static long FlipsWithoutBuffer;
    internal static long FlipsDiscarded;
    internal static long FlipsPublished;

    // A flip to buffer -2 blanks the display (upstream's PresentSpecialFlip): while its presentation is still pending the
    // presenter shows a black frame, in stream order after the frames before it; -1 leaves the last frame on screen. The
    // black texture has the size of the last flipped frame (1280x720 before any), is made once per size and is only read,
    // so the presenter's retain is all a frame on screen needs.
    private nint _blankFlipTexture;
    private uint _blankFlipWidth;
    private uint _blankFlipHeight;
    private uint _lastFlipWidth = 1280;
    private uint _lastFlipHeight = 720;
    internal long BlankFlipsPresented;

    private void PresentBlankFlip(ulong requestId)
    {
        if (_flipTarget is null || !VideoOutBackendServices.IsFlipPresentationPending(requestId))
        {
            return;
        }

        var width = _lastFlipWidth;
        var height = _lastFlipHeight;
        if (_blankFlipTexture == 0 || _blankFlipWidth != width || _blankFlipHeight != height)
        {
            ReleaseBlankFlipTexture();
            _blankFlipTexture = CreateBlackTexture(width, height);
            _blankFlipWidth = width;
            _blankFlipHeight = height;
        }

        var serial = SubmissionSerial;
        FlushCommandBuffer(PassEndCause.Present);
        Interlocked.Increment(ref BlankFlipsPresented);
        _flipTarget.PublishGuestFrame(_blankFlipTexture, width, height, requestId: 0, serial, isHdr: false);
        // The picture before the black one is not what the next flip follows.
        _interpolator?.Skip();
    }

    private unsafe nint CreateBlackTexture(uint width, uint height)
    {
        var descriptor = MetalNative.SendTextureDescriptor(
            MetalNative.Class("MTLTextureDescriptor"), SelTexture2DDescriptor, (nuint)MtlFormat.Bgra8Unorm, width, height,
            mipmapped: false);
        if (descriptor == 0)
        {
            throw Fatal($"The blank flip's texture descriptor could not be created: {width}x{height}.");
        }

        MetalV2Native.SendVoidValue(
            descriptor, SelMovieSetUsage, (nuint)(Mtl.TextureUsageShaderRead | Mtl.TextureUsagePixelFormatView));
        var texture = MetalNative.Send(_device, SelMovieNewTexture, descriptor);
        if (texture == 0)
        {
            throw Fatal($"The blank flip's texture could not be created: {width}x{height}.");
        }

        // Opaque black, one row at a time (a 4K frame's rows are 15 KiB).
        var row = new byte[checked((int)width * 4)];
        for (var pixel = 3; pixel < row.Length; pixel += 4)
        {
            row[pixel] = 0xFF;
        }

        fixed (byte* source = row)
        {
            for (uint y = 0; y < height; y++)
            {
                MetalNative.SendReplaceRegion(texture, SelReplaceRegion,
                    new MtlRegion { Y = y, Width = width, Height = 1, Depth = 1 }, 0, (nint)source, width * 4);
            }
        }

        return texture;
    }

    private void ReleaseBlankFlipTexture()
    {
        if (_blankFlipTexture != 0)
        {
            MetalNative.SendVoid(_blankFlipTexture, SelRelease);
            _blankFlipTexture = 0;
        }
    }

    private void CaptureFlip(int handle, int index, ulong requestId, int flipMode, long flipArg, bool gpuQueued)
    {
        Interlocked.Increment(ref _flipAttempts);
        Interlocked.Increment(ref FlipsCaptured);
        ManagedHeapRelief.FrameCaptured();
        // The stream reached a guest flip (a no-buffer one too): the frame pacer's next budget starts now.
        _framePacer?.OnGuestFlip();
        NoteFlipForCompilingDraws();
        NoteSuperResolutionFlip();
        // The one point in the frame that is outside a flush, so the safe place to read
        // back everything the passes since the last flip wrote.
        DrainPendingDumps();
        if (index == -2)
        {
            PresentBlankFlip(requestId);
        }

        if (VideoOutBackendServices.ReleaseNoBufferFlip(index, requestId))
        {
            // The guest flipped without naming a new buffer. Legitimate on its own, but a
            // title whose every flip goes this way never publishes a frame, and that used
            // to look exactly like no flip arriving at all.
            Interlocked.Increment(ref _flipsWithoutBuffer);
            Interlocked.Increment(ref FlipsWithoutBuffer);
            MetalV2Diagnostics.InfoOnce(
                "flip-no-buffer",
                $"A flip named no display buffer and was released without a frame: " +
                $"handle={handle} index={index} request={requestId}.");
            return;
        }

        if (!VideoOutBackendServices.TryGetDisplayBufferInfo(handle, index, out var displayBuffer))
        {
            throw Fatal(
                $"The flip names a display buffer that is not registered: handle={handle} index={index} request={requestId}.");
        }

        var surface = new DisplaySurfaceWords(
            displayBuffer.Address,
            0,
            displayBuffer.PixelFormat,
            displayBuffer.Width,
            displayBuffer.Height,
            displayBuffer.TilingMode,
            displayBuffer.Option,
            0,
            0,
            false);
        var request = ImageRequestBuilders.DisplaySurface(surface);
        var imageIdentifier = _imageCache.FindImage(ref request);
        var image = _imageCache.GetImage(imageIdentifier);
        image.Uses.VideoOut = true;
        // A display surface the GPU just composited into must not be refilled from guest
        // memory on the way to the screen: those bytes are whatever was there before the
        // composite, and uploading them replaces the frame with the old one. Report it
        // when it happens rather than presenting the result silently.
        if (image.IsCpuDirty)
        {
            Interlocked.Increment(ref _flipsRefreshed);
            MetalV2Diagnostics.WarnOnce(
                "flip-refresh",
                $"A flip's display surface was CPU-dirty, so it is uploaded from guest memory before " +
                $"presenting: cause={image.DirtyCause} address=0x{displayBuffer.Address:X16} " +
                $"{displayBuffer.Width}x{displayBuffer.Height} gpuWritten={image.IsGpuModified}.");
        }

        // Before and after, so an upload that replaces a composited frame with the bytes
        // that were in guest memory before it shows up as the two differing.
        if (_dumpThisFlip && !DumpFlipsOnly) { DumpTexture(image.Texture, "flip-before-refresh"); }
        _imageCache.RefreshImage(imageIdentifier, readRole: "present");
        if (_dumpThisFlip && !DumpFlipsOnly) { DumpTexture(image.Texture, "flip-after-refresh"); }
        SampleFlipLuma(image.Texture);
        var texture = PresentationViewOf(imageIdentifier, image, in request);
        // The presenter gets a copy taken here, in the stream, instead of the display image the
        // guest may render into while it is on screen (MetalRenderHost.FlipCopy.cs).
        var presented = texture;
        var copied = false;
        if (_flipTarget is not null && texture != 0)
        {
            presented = FlipFrameForPresenter(texture, gpuQueued, out copied);
        }

        // The frame between the last flip and this one, in the same command buffer (MetalRenderHost.FrameInterpolation.cs).
        var generated = FrameInterpolation && _flipTarget is not null && texture != 0 ? InterpolateFlip(image, presented, copied) : 0;

        // The serial of the command buffer holding the copy: the presenter promotes the frame
        // only once it completed, so it never samples a copy still being written.
        var serial = SubmissionSerial;
        FlushCommandBuffer(PassEndCause.Present);
        if (_flipTarget is null || texture == 0)
        {
            // The display surface resolved to no presentable texture, so there is nothing
            // to hand the presenter. Silent until now, which made it indistinguishable
            // from a title that never flips at all.
            Interlocked.Increment(ref _flipsDiscarded);
            Interlocked.Increment(ref FlipsDiscarded);
            MetalV2Diagnostics.WarnOnce(
                "flip-discarded",
                $"A flip had no presentable texture and was discarded: handle={handle} index={index} " +
                $"request={requestId} target={(_flipTarget is null ? "none" : "present")} " +
                $"address=0x{displayBuffer.Address:X16} {displayBuffer.Width}x{displayBuffer.Height} " +
                $"format={displayBuffer.PixelFormat} tiling={displayBuffer.TilingMode} " +
                $"view={request.View.Format}.");
            VideoOutBackendServices.DiscardFlip(requestId);
            return;
        }

        Interlocked.Increment(ref _flipsPublished);
        Interlocked.Increment(ref FlipsPublished);
        _lastFlipWidth = Math.Max(displayBuffer.Width, 1);
        _lastFlipHeight = Math.Max(displayBuffer.Height, 1);
        ReportFlipSurface(in displayBuffer, in request, imageIdentifier, image, texture);
        _flipTarget.PublishGuestFrame(
            presented,
            Math.Max(displayBuffer.Width, 1),
            Math.Max(displayBuffer.Height, 1),
            requestId,
            serial,
            VideoOutBackendServices.IsHdrPixelFormat(displayBuffer.PixelFormat),
            generated);
        if (MetalV2Diagnostics.FlipAhead)
        {
            // Only GPU flips are published ahead; a CPU flip counts as live, as before the snapshot.
            NoteFlipFrameCaptured(requestId, copied && gpuQueued);
        }

        VideoOutBackendServices.TraceGpuFlip(
            _memory, handle, index, flipMode, flipArg, displayBuffer.Address, requestId);
        // The shared phase profile measures the whole draw translation path, which v2
        // runs on this thread exactly as the Vulkan render loop does on its own. A
        // flip is this host's frame boundary, so SHARPEMU_PROFILE_RENDER=1 reports the
        // same breakdown here without any Metal-specific instrumentation.
        SharpEmu.Libs.VideoOut.RenderPhaseProfile.RecordFrame();
        SharpEmu.Libs.VideoOut.PresentTimeLog.Record();
        if (MetalStaticPrecompile.MeasuresHeadroom)
        {
            var (freeTicks, gpuMs) = HeadroomCounters();
            PrecompileHeadroom.Shared.NoteFrame(System.Diagnostics.Stopwatch.GetTimestamp(), freeTicks, gpuMs);
        }

        // The worker's frame boundary: live switches it owns change here, between this frame's items and the next's.
        if (SharpEmu.HLE.Diagnostics.LiveAb.Enabled || SharpEmu.HLE.Diagnostics.DiagDelay.WorkerFrame ||
            SharpEmu.HLE.Diagnostics.DiagDelay.Idle)
        {
            SharpEmu.HLE.Diagnostics.LiveAb.WorkerFrame();
        }
    }

    // What the flip actually resolved to. A title whose frames come out black has either
    // drawn nothing or had its flip resolve to a different cached image from the one the
    // render passes wrote, and the flip counters alone cannot tell those apart: this says
    // which image, which view, and whether the GPU ever wrote it.
    private void ReportFlipSurface(
        in VideoOutExports.DisplayBufferInfo displayBuffer,
        in ImageRequest request,
        SharpEmu.Libs.Gpu.Buffers.ResourceSlotIdentifier identifier,
        MetalCachedImage image,
        nint texture)
    {
        MetalV2Diagnostics.InfoOnce(
            "flip-surface",
            $"The first published flip resolved to image={identifier} texture=0x{texture:X} " +
            $"address=0x{displayBuffer.Address:X16} {displayBuffer.Width}x{displayBuffer.Height} " +
            $"guestFormat={displayBuffer.PixelFormat} tiling={displayBuffer.TilingMode} " +
            $"hdr={VideoOutBackendServices.IsHdrPixelFormat(displayBuffer.PixelFormat)} " +
            $"description={image.Description.PixelFormat} tile={image.Description.TileMode} " +
            $"extent={image.Description.Extent.Width}x{image.Description.Extent.Height} " +
            $"view={request.View.Format} gpuWritten={image.IsGpuModified} renderTarget={image.Uses.RenderTarget}.");
        if (_dumpThisFlip) { DumpTexture(texture, "flip"); }
    }

    // The presenter samples the flip texture and writes the result into a plain
    // BGRA8 drawable, so an sRGB surface has to be read through a linear view:
    // sampling it as sRGB would convert to linear and show the frame far too dark.
    private nint PresentationViewOf(
        ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, in ImageRequest request)
    {
        var view = request.View;
        var linear = MetalV2Formats.LinearCounterpart(view.Format);
        if (linear != view.Format)
        {
            view = view with { Format = linear };
        }

        view = view with { Mapping = PresentSwizzle(request.Description.Bgra16, image.Description.Bgra16) };
        image.FlipView = view;
        return _imageCache.AcquirePresentationView(imageIdentifier, in view);
    }

    // A Bgra16 image has its guest bytes swapped on upload and download, so its texture
    // holds logical R,G,B,A. A render target in the same B-first order is not swapped: its
    // texture keeps memory order, channel 0 being blue. The flip's request resolves to
    // either one (HasSameBacking ignores Bgra16), and the presenter must sample logical
    // R,G,B,A from both, so a request and an image that disagree on the order read through
    // a B,G,R,A view. The exchange is its own inverse, so the same view serves either
    // direction of the disagreement.
    internal static GpuComponentMapping PresentSwizzle(bool requestBgra16, bool imageBgra16) =>
        requestBgra16 != imageBgra16
            ? new GpuComponentMapping(
                GpuComponentSwizzle.B, GpuComponentSwizzle.G, GpuComponentSwizzle.R, GpuComponentSwizzle.A)
            : default;

    public void DrawIndexed(ulong submitId, in DrawIndexedArguments arguments)
    {
        using var entryScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandDrawEntry);
        _translation!.DrawIndexed(submitId, in arguments);
    }

    /// <summary>
    /// Upstream c30081163/cb790c35e indexed draw runs: consecutive DRAW_INDEX_INDIRECT packets under the same registers
    /// whose records lie in one page reach the translation as one deferred draw carrying the records' offsets
    /// (CommandStreamTranslation.TryDrawIndexedRun), resolved once where it runs; the recorder binds once and issues one
    /// indirect draw per record when the host can share the bindings (CanShareIndexedBindings), else it records each
    /// offset in full. SHARPEMU_METAL_V2_INDEXED_RUNS=0 leaves every packet to its own handler.
    /// </summary>
    internal bool IndexedRunsEnabled { get; set; } = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_INDEXED_RUNS") != "0";

    // Runs the translation took and the draws in them (stream thread); stages of runs whose bindings the host shared or
    // refused to share, the run then recorded per offset (render worker, CanShareIndexedBindings).
    private long _indexedRunsTaken;
    private long _indexedRunDraws;
    private long _indexedRunsShared;
    private long _indexedRunsRefused;

    /// <summary>Indexed draw runs taken, their draws, and run stages whose bindings were shared or refused, for tests.</summary>
    internal (long Taken, long Draws, long Shared, long Refused) IndexedRunCounts =>
        (Interlocked.Read(ref _indexedRunsTaken), Interlocked.Read(ref _indexedRunDraws), Interlocked.Read(ref _indexedRunsShared),
         Interlocked.Read(ref _indexedRunsRefused));

    // The [METAL-V2][TBDR] line's part; resets the counts.
    private string TakeIndexedRunReport() => string.Create(System.Globalization.CultureInfo.InvariantCulture,
        $"indexed_runs=(taken={Interlocked.Exchange(ref _indexedRunsTaken, 0)},draws={Interlocked.Exchange(ref _indexedRunDraws, 0)},shared_stages={Interlocked.Exchange(ref _indexedRunsShared, 0)},refused_stages={Interlocked.Exchange(ref _indexedRunsRefused, 0)})");

    bool ICommandStreamHost.TryDrawIndexedRun(ulong submitId, in DrawIndexedArguments first, ReadOnlySpan<uint> offsets)
    {
        if (!IndexedRunsEnabled)
        {
            return false;
        }

        using var entryScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandDrawEntry);
        if (!_translation!.TryDrawIndexedRun(submitId, in first, offsets))
        {
            return false;
        }

        Interlocked.Increment(ref _indexedRunsTaken);
        Interlocked.Add(ref _indexedRunDraws, offsets.Length);
        return true;
    }

    public void DrawAuto(ulong submitId, in DrawAutoArguments arguments)
    {
        using var entryScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandDrawEntry);
        _translation!.DrawAuto(submitId, in arguments);
    }

    public void DispatchDirect(
        ulong submitId,
        uint groupsX,
        uint groupsY,
        uint groupsZ,
        uint dispatchInitiator,
        ulong indirectArgumentsAddress = 0)
    {
        DrainDraws();
        _translation!.Dispatch(submitId, groupsX, groupsY, groupsZ, dispatchInitiator, indirectArgumentsAddress);
    }

    // The dispatches after one that waits on its pipeline compile beside it (GpuCommandInterpreter.PrefetchPipelinesAhead).
    public bool PrefetchesPipelines => SupportsPipelineSuspend;

    public void PrefetchDispatchPipeline(
        SharpEmu.Libs.Gpu.GpuCommands.Registers.RegisterBanks banks,
        uint groupsX,
        uint groupsY,
        uint groupsZ,
        uint dispatchInitiator)
    {
        _prefetchingPipeline = true;
        var abandoned = Interlocked.Read(ref _speculativeWaitsAbandoned);
        try
        {
            _translation?.PrefetchDispatchPipeline(banks, groupsX, groupsY, groupsZ, dispatchInitiator);
        }
        catch (SharpEmu.Libs.Gpu.Scheduling.GpuFatal.AbandonedWorkException) when (
            Interlocked.Read(ref _speculativeWaitsAbandoned) != abandoned)
        {
            // This dispatch reads bytes the GPU is still writing (AbandonSpeculativeWait): its
            // pipeline is left to the dispatch itself, and the look-ahead goes on to the next one.
        }
        finally
        {
            _prefetchingPipeline = false;
        }
    }

    public bool ResolvesIndirectDispatchOnGpu => true;

    public bool ResolvesIndirectDrawOnGpu => true;

    // MetalRenderHost rewrites last-provoking and point polygon-mode draws on the CPU (IRenderHost.RewritesVertexOrderOnCpu).
    bool ICommandStreamHost.RewritesVertexOrderOnCpu => true;

    public void OnQueueReset(int queueId)
    {
        // The translation state belongs to the interpreting thread.
        DrainDraws();
        _translation!.QueueReset(queueId);
    }

    public void ReleaseShaderWrites()
    {
        // Ordered behind the draws before it, and nothing the stream waits for: queued, not waited on.
        if (PostOrderingToWorker(_releaseShaderWrites ??= ReleaseShaderWrites))
        {
            return;
        }

        if (TryDeferBehindDraws(_releaseOrderedShaderWrites ??= () => _translation?.ReleaseShaderWrites()))
        {
            return;
        }

        DrainDraws();
        _translation?.ReleaseShaderWrites();
    }

    private Action? _releaseShaderWrites;
    private Action? _releaseOrderedShaderWrites;

    /// <summary>
    /// Runs interpreter slices until nothing is runnable or the budget ends; blocked
    /// heads retry on the shared interval, exactly as the Vulkan worker does.
    /// </summary>
    public void RunCommandStreamSlices(int maxSlices)
    {
        if (UsesCommandThread)
        {
            RunCommandThreadBatch();
            return;
        }

        var stream = CommandStream;
        // A title stuck before its first flip never reaches the frame boundary below, and
        // that is the title whose breakdown is wanted: the report is driven from here too.
        SharpEmu.Libs.VideoOut.RenderPhaseProfile.RecordProgress();
        for (var slice = 0; slice < maxSlices; slice++)
        {
            // A stopping session gets its teardown now, not after the rest of the budget:
            // while a title loads, one slice can spend seconds building pipelines, and
            // the worker's drain has to fit in the host's bounded shutdown window.
            if (HostSessionControl.IsShutdownRequested)
            {
                break;
            }

            // The shared profile only charges its detail phases inside an enclosing
            // scope, so that cache work on other threads stays out of the render
            // thread's counters. This is the v2 worker's equivalent of the Vulkan
            // render loop's outer scope, and it is what makes
            // SHARPEMU_PROFILE_RENDER=1 attribute the draw path on this backend.
            using var sliceScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.Measure(
                SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandStream);
            var result = stream.ProcessOne();
            // A slice that ends suspended or between submissions leaves no draw unrecorded.
            DrainDraws();
            switch (result)
            {
                case SliceResult.NoWork:
                    CommitCoalescedFlush();
                    FlushPendingLabelWrites();
                    return;
                case SliceResult.AllBlocked:
                    RetryBlockedIfDue();
                    CommitCoalescedFlush();
                    CommitRecordedWhileBlocked();
                    FlushPendingLabelWrites();
                    return;
                case SliceResult.BlockedWithoutProgress:
                    if (!stream.HasUnblockedPending)
                    {
                        RetryBlockedIfDue();
                        CommitCoalescedFlush();
                        CommitRecordedWhileBlocked();
                        FlushPendingLabelWrites();
                        return;
                    }

                    break;
                default:
                    _lastProgressTicks = System.Diagnostics.Stopwatch.GetTimestamp();
                    break;
            }
        }

        // The batch can also end with its slice budget spent, and the worker then parks
        // without coming back through the cases above. A label left in an uncommitted
        // command buffer at that point is one the GPU never writes and the guest waits
        // for: Quake's engine gave up and called abort. A deferred Stream flush is held
        // only while more work is runnable; the worker commits it before it parks.
        CommitCoalescedIfOverdue();
        FlushPendingLabelWrites();
    }

    // The presenter freed the flip slot: retry suspended heads now instead of at the
    // next blocked-retry interval. Runs on the GPU worker thread.
    internal void RetryBlockedFlips()
    {
        CommandStream.NotifyFlipSlotAvailable();
        _lastProgressTicks = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    /// <summary>
    /// The GPU finished everything up to this serial, so a compare against bytes a
    /// shader, a fill or an image writeback produced may pass now. Without this a
    /// wait on GPU-written memory would only be retried by the blocked-retry timer.
    /// </summary>
    internal void NotifyGpuCompleted(ulong completedSerial)
    {
        if (DsTrace.Gpu)
        {
            DsNoteLabelsLanded(completedSerial);
        }

        if (_commandStream is { } stream)
        {
            stream.NotifyCompletedGpuTick(completedSerial);
        }
    }

    // Every head waits, and what they wait for may be work this buffer already holds: a
    // dispatch on one queue whose shader stores the flag another queue's WAIT_REG_MEM reads.
    // Only a completion re-checks such a wait, so a buffer left open here is never run and
    // the waits pass only when something else commits it (Ghost of Tsushima's title screen:
    // one frame every few seconds, every queue parked on another's flag).
    private void CommitRecordedWhileBlocked()
    {
        if (!_commandBuffer.IsNull && _encodersInBuffer != 0)
        {
            FlushCommandBuffer(MetalFlushCause.WaitUncommitted);
        }
    }

    private void RetryBlockedIfDue()
    {
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (now - _lastProgressTicks < _blockedRetryTicks)
        {
            return;
        }

        CommandStream.RetryBlocked();
        _lastProgressTicks = now;
    }

    public ulong SubmissionsStarted => _submissionsStarted;
}

// What a flip needs from the presenter: a slot check and the published frame.
internal interface IMetalFlipTarget
{
    bool HasFlipSlot();

    // Whether a slot is free once <paramref name="reserved"/> more frames, flips posted to the worker and not
    // yet captured, have been published (SHARPEMU_METAL_V2_ASYNC_FLIP). Zero answers as HasFlipSlot().
    bool HasFlipSlot(int reserved);

    // The texture is presented once the submission serial completes; the presenter
    // retains it until the frame it belongs to has been shown. <paramref name="generated"/> is the frame halfway
    // between the previous flip's and this one, shown first, or zero (SHARPEMU_FRAME_INTERPOLATION).
    void PublishGuestFrame(nint texture, uint width, uint height, ulong requestId, ulong serial, bool isHdr, nint generated = 0);
}

/// <summary>When a clock label's value is sampled (see MetalRenderHost.ClockSampling).</summary>
internal enum EndOfPipeClockSampling
{
    /// <summary>
    /// Sampled by the completion of the work before it and published there, riding the next
    /// commit that carries that work.
    /// </summary>
    Completion,

    /// <summary>As Completion, but the clock commits the buffer it is in at once.</summary>
    CompletionStrict,

    /// <summary>Sampled as parsed and landed in order with the labels, as the GPU reaches it.</summary>
    Deferred,

    /// <summary>Sampled and written as parsed.</summary>
    Parse,
}
