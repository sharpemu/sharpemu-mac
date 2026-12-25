// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Diagnostics;
using SharpEmu.HLE;
using SharpEmu.HLE.DsTrace;
using SharpEmu.Libs.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Libs.VideoOut;

// Keep each flip until completion and presentation finish.
// Cancellation removes an abandoned request without publishing completion.
public static partial class VideoOutExports
{
    private enum FlipRequestState
    {
        Reserved,

        // The GPU finished the work before the flip; the guest is told at presentation.
        GpuDone,
        Completed,
    }

    internal enum FlipOutcome
    {
        Pending,
        Presented,
        Discarded,
        Cancelled,
    }

    private sealed class FlipRequest
    {
        public ulong RequestId;
        public bool RecordedEop;
        public ulong ReleaseOrder;
        public int Handle;
        public int BufferIndex;
        public int FlipMode;
        public long FlipArg;
        public ulong SubmitProcessTimeCounter;
        public bool GpuQueued;
        public long? ReadyTimestamp;
        // When a queued flip could first be presented, once the presenter has taken it; -1 before.
        public long DueTimestamp = -1;
        // When the presenter first found this queued flip rendered and first in line; -1 before.
        public long RenderedAt = -1;
        public ulong EventHint;
        public FlipEventRegistration[]? FlipEvents;
        public int FlipEventCount;
        public FlipRequestState State;
        public FlipOutcome Outcome;

        // SHARPEMU_FLIP_AHEAD (see VideoOutExports.FlipAhead.cs). The GPU host recorded the flip,
        // committed the buffer carrying it and handed the presenter a copy of its frame.
        public bool AheadRecorded;
        // The GPU really finished the submission carrying the flip (CompleteFlipOnGpu ran).
        public bool GpuCompleted;
        // The flip events of the published flip have been triggered.
        public bool EventsTriggered;
        // When the guest-visible completion was published ahead of the GPU; zero otherwise.
        public long AheadPublishedAt;
        // The GPU-queued flip reserved before this one on the same handle, until this one is published.
        public FlipRequest? AheadPrevious;
    }

    private static readonly Dictionary<ulong, FlipRequest> _flipRequests = new();
    // Parser admission only. WaitFlipDone must see this buffer until capture accepts the
    // request under the same lock. Guest video-out status is published by capture.
    private static readonly Dictionary<ulong, (int Handle, int Index)> _unpublishedGpuFlips = new();
    private static readonly ulong[] _lastRecordedFlipByToken = new ulong[byte.MaxValue + 1];
    private static ulong _nextFlipRequestId;
    private static ulong _lastReleaseOrder;
    private static long _discardedFlipCount;
    private static long _completedFlips;

    /// <summary>Flips the game has seen complete, on every port.</summary>
    public static long CompletedFlips => Interlocked.Read(ref _completedFlips);
    // Where the buffers' holds are published for the split's GPU process (AgcBufferStateTable); null in one process.
    private static AgcBufferStateTable? _agcBufferState;

    // The flip target of hosts that present without a GPU tick: a completed flip is presented at once.
    private sealed class CommandStreamFlipTarget : ICommandStreamFlipTarget
    {
        public ulong Prepare(int handle, int index, int flipMode, long flipArgument)
        {
            var result = TryReserveFlipRequest(handle, index, flipMode, flipArgument, gpuQueued: true, out var requestId);
            if (result != 0)
            {
                throw GpuFatal.Fatal(
                    $"Could not submit the GPU flip: result=0x{result:X8} handle={handle} index={index} mode={flipMode} arg={flipArgument}");
            }

            return requestId;
        }

        public void Complete(ulong requestId)
        {
            CompleteFlip(requestId);
            MarkFlipPresented(requestId);
        }

        public void Presented(ulong requestId) => MarkFlipPresented(requestId);

        public bool IsDone(int handle, int index) => IsFlipDone(handle, index);
    }

    internal static ICommandStreamFlipTarget HeadlessFlipTarget { get; } = new CommandStreamFlipTarget();

    internal static ulong AllocateGpuFlipId(int handle, int bufferIndex)
    {
        lock (_stateGate)
        {
            var id = ++_nextFlipRequestId;
            _unpublishedGpuFlips.Add(id, (handle, bufferIndex));
            PublishBufferStateLocked(handle, bufferIndex);
            return id;
        }
    }

    private static ulong AllocateFlipRequestIdLocked(bool recordedEop)
    {
        var id = ++_nextFlipRequestId;
        if (recordedEop)
        {
            // The packet carries only the low byte. A token becomes free on release or removal.
            // At most MaxOpenPorts * MaxDisplayBuffers recorded flips can be waiting for release.
            while (_flipRequests.TryGetValue(_lastRecordedFlipByToken[(byte)id], out var previous) &&
                previous.ReleaseOrder == 0)
            {
                id = ++_nextFlipRequestId;
            }
            _lastRecordedFlipByToken[(byte)id] = id;
        }
        return id;
    }

    // Validates the flip and takes its counters; returns a video-out error or zero.
    internal static int TryReserveFlipRequest(
        int handle,
        int bufferIndex,
        int flipMode,
        long flipArg,
        bool gpuQueued,
        out ulong requestId,
        ulong allocatedId = 0, bool recordedEop = false)
    {
        requestId = 0;
        if (bufferIndex < (recordedEop ? -2 : -1) || bufferIndex >= MaxDisplayBuffers)
        {
            return OrbisVideoOutErrorInvalidIndex;
        }

        FlipRequest request;
        lock (_stateGate)
        {
            (int Handle, int Index) allocated = default;
            if (allocatedId != 0 && !_unpublishedGpuFlips.Remove(allocatedId, out allocated))
                throw new InvalidOperationException("The GPU flip was cancelled before capture.");

            if (!_ports.TryGetValue(handle, out var port))
            {
                if (allocatedId != 0) PublishBufferStateLocked(allocated.Handle, allocated.Index);
                return OrbisVideoOutErrorInvalidHandle;
            }

            if (bufferIndex >= 0 && port.BufferSlots[bufferIndex].GroupIndex < 0)
            {
                if (allocatedId != 0) PublishBufferStateLocked(allocated.Handle, allocated.Index);
                return OrbisVideoOutErrorInvalidIndex;
            }

            if (recordedEop)
            {
                while (port.FlipPendingCount >= MaxDisplayBuffers)
                {
                    Monitor.Wait(_stateGate);
                    if (!_ports.TryGetValue(handle, out var current) || current != port)
                        return OrbisVideoOutErrorInvalidHandle;
                    if (bufferIndex >= 0 && port.BufferSlots[bufferIndex].GroupIndex < 0)
                        return OrbisVideoOutErrorInvalidIndex;
                }
            }
            var submittedAt = Stopwatch.GetTimestamp();
            if (port.LatencyStartPoints.Remove(flipArg, out var startedAt))
            {
                port.LastLatencyFirstSectionUsec = (long)Math.Max(
                    0,
                    Math.Floor((submittedAt - startedAt) * 1_000_000d / Stopwatch.Frequency));
            }

            port.FlipPendingCount++;
            if (gpuQueued)
            {
                port.GpuQueueCount++;
            }

            port.SubmitProcessTimeCounter = KernelRuntimeCompatExports.ReadProcessTimeCounter();
            request = new FlipRequest
            {
                RequestId = allocatedId != 0 ? allocatedId : AllocateFlipRequestIdLocked(recordedEop),
                RecordedEop = recordedEop,
                Handle = handle,
                BufferIndex = bufferIndex,
                FlipMode = flipMode,
                FlipArg = flipArg,
                SubmitProcessTimeCounter = port.SubmitProcessTimeCounter,
                GpuQueued = gpuQueued,
                EventHint = SceVideoOutInternalEventFlip |
                    ((unchecked((ulong)flipArg) & 0x0000_FFFF_FFFF_FFFFUL) << 16),
                FlipEventCount = port.FlipEvents.Count,
                State = FlipRequestState.Reserved,
                Outcome = FlipOutcome.Pending,
            };
            if (request.FlipEventCount != 0)
            {
                // Reuse event storage. Trigger events outside the state lock.
                request.FlipEvents = ArrayPool<FlipEventRegistration>.Shared.Rent(request.FlipEventCount);
                port.FlipEvents.CopyTo(request.FlipEvents);
            }

            _flipRequests.Add(request.RequestId, request);
            if (gpuQueued && FlipAheadEnabled)
            {
                NoteGpuQueuedFlipLocked(request);
            }
            if (!recordedEop) RefreshLabelLocked(port, bufferIndex);
            if (allocatedId != 0 && allocated != (handle, bufferIndex))
                PublishBufferStateLocked(allocated.Handle, allocated.Index);
        }

        if (bufferIndex >= 0 && TryGetDisplayBufferInfo(handle, bufferIndex, out var displayBuffer))
        {
            Interlocked.Exchange(ref _hdrOutputRequested, IsHdrPixelFormat(displayBuffer.PixelFormat) ? 1 : 0);
        }

        requestId = request.RequestId;
        _frameTimes?.Record();
        if (SharpEmu.HLE.Diagnostics.LiveAb.Enabled)
        {
            SharpEmu.HLE.Diagnostics.LiveAb.GuestFrame();
        }

        // The CPU export and GPU capture can process the same request; count its acceptance once.
        PerfOverlay.RecordSubmit();
        ReportFrameRate(presented: false);
        return 0;
    }

    internal static bool IsFlipPresentationPending(ulong requestId)
    {
        if (requestId == 0)
        {
            return true;
        }
        lock (_stateGate)
        {
            return _flipRequests.TryGetValue(requestId, out var request) &&
                request.Outcome == FlipOutcome.Pending && _ports.ContainsKey(request.Handle);
        }
    }

    // Ordinary flips consume a refresh at presentation; multiple flips share a readiness boundary.
    internal static bool CanPresentFlip(ulong requestId, long timestamp)
    {
        if (requestId == 0)
        {
            return true;
        }
        lock (_stateGate)
        {
            if (!_flipRequests.TryGetValue(requestId, out var request) ||
                request.Outcome != FlipOutcome.Pending || !_ports.TryGetValue(request.Handle, out var port))
            {
                return false;
            }
            if (_flipPacingDisabled || !request.GpuQueued) return true;
            // The presenter asks only once the frame is rendered and first in line.
            if (request.RenderedAt < 0) request.RenderedAt = timestamp;
            if (FlipDueLocked(request, port, timestamp) is not { } due || due > timestamp) return false;
            // The next limited interval counts from when this flip could first be presented, not from when
            // the presenter noticed: the render loop wakes a little late, and in an ASAP mode the due time
            // is the moment of asking, so counting from it would add that delay to every frame.
            request.DueTimestamp = FlipDueLocked(request, port, request.RenderedAt) ?? due;
            return true;
        }
    }

    // The earliest timestamp at which CanPresentFlip can become true for this request;
    // long.MaxValue while the request still waits on its ready signal or is gone.
    internal static long NextFlipPresentTimestamp(ulong requestId, long timestamp)
    {
        if (requestId == 0)
        {
            return timestamp;
        }
        return FlipPresentableAt(requestId, timestamp) ?? long.MaxValue;
    }

    // When a queued flip that may not be presented yet becomes presentable; null when it is no longer
    // pending or waits for its readiness rather than for a time. The presenter sleeps until then.
    internal static long? FlipPresentableAt(ulong requestId, long timestamp)
    {
        lock (_stateGate)
        {
            if (requestId == 0 || !_flipRequests.TryGetValue(requestId, out var request) ||
                request.Outcome != FlipOutcome.Pending || !_ports.TryGetValue(request.Handle, out var port))
            {
                return null;
            }
            return _flipPacingDisabled || !request.GpuQueued ? timestamp : FlipDueLocked(request, port, timestamp);
        }
    }

    // The vblank grid starts at the clock's anchor (the open, or the last vblank before a refresh-rate change), and the
    // FPS limit is a floor on the time between two presented flips.
    private static long? FlipDueLocked(FlipRequest request, VideoOutPortState port, long timestamp)
    {
        if (request.FlipMode == VideoOutDisplayClock.FlipModeVsyncMultiple && request.ReadyTimestamp is null)
            return null;
        return VideoOutDisplayClock.NextFlipTimestamp(port.DisplayClock.AnchorTimestamp, port.LastPresentationTimestamp,
            timestamp, port.RefreshRate, port.FlipRate, request.FlipMode, port.OutputHeight,
            port.WindowTop, port.WindowBottom, request.ReadyTimestamp ?? timestamp,
            VideoOutDisplayClock.FpsLimitInterval(HostVideoHost.EffectiveFpsLimit(port.RefreshRate)));
    }

    internal static bool IsRefreshAvailable(long openedAt, long lastPresentedAt, long timestamp, uint refreshRate, int flipRate)
        => VideoOutDisplayClock.NextFlipTimestamp(openedAt, lastPresentedAt, timestamp,
            refreshRate, flipRate, 1, 0, 0, 0, timestamp) <= timestamp;

    // Publish completion counters and events unless the request was cancelled.
    internal static void CompleteFlip(ulong requestId)
    {
        FlipRequest request;
        lock (_stateGate)
        {
            if (!_flipRequests.TryGetValue(requestId, out request!) || request.State != FlipRequestState.Reserved)
            {
                return;
            }

            ReleaseGpuQueueSlotLocked(request);
            request.GpuCompleted = true;
            PublishFlipLocked(request);
        }

        TriggerPublishedFlip(request);
    }

    /// <summary>
    /// The GPU finished the submission that ends in the flip. Only the GPU-side state moves:
    /// the request becomes ready for the pacer and leaves the GPU queue count. The flip
    /// count, current buffer, flip arg and the flip event are the guest's view of the
    /// display, so they are published when the presenter shows (or drops) the frame; a
    /// presenter that already decided publishes them here.
    /// </summary>
    internal static void CompleteFlipOnGpu(ulong requestId)
    {
        FlipRequest request;
        var aheadAlready = false;
        lock (_stateGate)
        {
            if (!_flipRequests.TryGetValue(requestId, out request!))
            {
                return;
            }

            if (request.State != FlipRequestState.Reserved)
            {
                // A flip published ahead still owes its GPU-side state; the guest was told already,
                // so neither the counters nor the events are published again.
                if (request.AheadPublishedAt == 0 || request.GpuCompleted)
                {
                    return;
                }

                CompleteAheadFlipOnGpuLocked(request);
                aheadAlready = true;
            }
            else
            {
                ReleaseGpuQueueSlotLocked(request);
                request.GpuCompleted = true;
                if (request.Outcome == FlipOutcome.Pending)
                {
                    request.State = FlipRequestState.GpuDone;
                    Monitor.PulseAll(_stateGate);
                    return;
                }

                PublishFlipLocked(request);
            }
        }

        if (aheadAlready)
        {
            // The flip after this one may be waiting for this real completion.
            DrainFlipAhead(request.Handle, noticed: 0);
            return;
        }

        TriggerPublishedFlip(request);
    }

    // Caller holds the state gate. The GPU no longer holds the request.
    private static void ReleaseGpuQueueSlotLocked(FlipRequest request)
    {
        request.ReadyTimestamp = Stopwatch.GetTimestamp();
        if (request.GpuQueued && _ports.TryGetValue(request.Handle, out var port))
        {
            port.GpuQueueCount = Math.Max(0, port.GpuQueueCount - 1);
        }
    }

    // Caller holds the state gate. Publishes the counters the guest reads for a done flip.
    private static void PublishFlipLocked(FlipRequest request)
    {
        Interlocked.Increment(ref _completedFlips);
        request.State = FlipRequestState.Completed;
        request.AheadPrevious = null;
        if (_ports.TryGetValue(request.Handle, out var port))
        {
            port.FlipCount++;
            port.FlipProcessTime = KernelRuntimeCompatExports.ReadProcessTimeMicroseconds();
            port.FlipProcessTimeCounter = KernelRuntimeCompatExports.ReadProcessTimeCounter();
            port.SubmitProcessTimeCounter = request.SubmitProcessTimeCounter;
            port.FlipArg = request.FlipArg;
            ReleaseBufferLabelLocked(port, port.CurrentBuffer);
            port.CurrentBuffer = request.BufferIndex;
            port.FlipPendingCount = Math.Max(0, port.FlipPendingCount - 1);
            var completedAt = Stopwatch.GetTimestamp();
            port.CompletedLatencyFlipArgs[request.FlipArg] = completedAt;
            port.CompletedLatencyFlipArgOrder.Enqueue((request.FlipArg, completedAt));
            PruneTimestampHistory(port.CompletedLatencyFlipArgs, port.CompletedLatencyFlipArgOrder);
        }

        RemoveIfFinishedLocked(request);
        Monitor.PulseAll(_stateGate);
    }

    // Outside the state gate: the equeue takes its own locks.
    private static void TriggerFlipEvents(FlipRequest request)
    {
        if (DsTrace.Gpu && DsTrace.Armed)
        {
            DsTrace.Emit(DsEv.FLIPDONE, request.RequestId, (ulong)request.BufferIndex);
        }

        var flipEvents = request.FlipEvents;
        if (flipEvents is null)
        {
            return;
        }

        try
        {
            for (var eventIndex = 0; eventIndex < request.FlipEventCount; eventIndex++)
            {
                _ = KernelEventQueueCompatExports.TriggerDisplayEvent(
                    flipEvents[eventIndex].Equeue,
                    SceVideoOutInternalEventFlip,
                    OrbisKernelEventFilterVideoOut,
                    request.EventHint,
                    flipEvents[eventIndex].UserData, flipEvents[eventIndex].Subscription);
            }
        }
        finally
        {
            ArrayPool<FlipEventRegistration>.Shared.Return(flipEvents, clearArray: true);
            request.FlipEvents = null;
        }
    }

    // The presenter showed the frame.
    internal static void MarkFlipPresented(ulong requestId) => SetFlipOutcome(requestId, FlipOutcome.Presented);

    // The presenter will never show the frame (dropped, trimmed, device lost, window gone).
    internal static void DiscardFlip(ulong requestId)
    {
        if (SetFlipOutcome(requestId, FlipOutcome.Discarded))
        {
            Interlocked.Increment(ref _discardedFlipCount);
        }
    }

    private static bool SetFlipOutcome(ulong requestId, FlipOutcome outcome)
    {
        FlipRequest? published = null;
        lock (_stateGate)
        {
            if (!_flipRequests.TryGetValue(requestId, out var request) || request.Outcome != FlipOutcome.Pending)
            {
                return false;
            }

            request.Outcome = outcome;
            if (_ports.TryGetValue(request.Handle, out var owner))
            {
                RefreshLabelLocked(owner, request.BufferIndex);
            }
            if (outcome == FlipOutcome.Presented && request.BufferIndex >= 0 &&
                _ports.TryGetValue(request.Handle, out var port))
            {
                port.LastPresentationTimestamp = VideoOutDisplayClock.FlipAnchor(Stopwatch.GetTimestamp(),
                    request.DueTimestamp >= 0 ? request.DueTimestamp : null,
                    VideoOutDisplayClock.FpsLimitInterval(HostVideoHost.EffectiveFpsLimit(port.RefreshRate)));
            }

            if (request.State == FlipRequestState.GpuDone)
            {
                // The GPU finished first; the guest learns of the flip now. A dropped
                // frame is still a done flip to the guest, which waits on its event.
                PublishFlipLocked(request);
                published = request;
            }
            else
            {
                RemoveIfFinishedLocked(request);
                Monitor.PulseAll(_stateGate);
            }
        }

        if (published is not null)
        {
            TriggerPublishedFlip(published);
        }

        return true;
    }

    // Both responsibilities are done: the retirement ran and the presenter released the frame.
    private static void RemoveIfFinishedLocked(FlipRequest request)
    {
        // A flip published ahead of the GPU stays until its real completion has released its GPU slot.
        if (request.State == FlipRequestState.Completed && request.Outcome != FlipOutcome.Pending &&
            (request.AheadPublishedAt == 0 || request.GpuCompleted))
        {
            _flipRequests.Remove(request.RequestId);
        }
    }

    // True when no flip still waits for the presenter on the buffer; a discarded or cancelled flip no longer does.
    internal static bool IsFlipDone(int handle, int bufferIndex)
    {
        lock (_stateGate)
        {
            if (_unpublishedGpuFlips.ContainsValue((handle, bufferIndex))) return false;
            foreach (var request in _flipRequests.Values)
            {
                if (request.Handle == handle && request.BufferIndex == bufferIndex && request.Outcome == FlipOutcome.Pending)
                {
                    return false;
                }
            }

            return true;
        }
    }

    // Teardown cancels reservations without publishing successful completion.
    internal static void CancelOutstandingFlips()
    {
        lock (_stateGate)
        {
            var unpublished = _unpublishedGpuFlips.Values.ToArray();
            _unpublishedGpuFlips.Clear();
            foreach (var (handle, index) in unpublished)
            {
                PublishBufferStateLocked(handle, index);
            }

            foreach (var request in _flipRequests.Values.ToArray())
            {
                CancelFlipLocked(request);
            }

            Monitor.PulseAll(_stateGate);
        }
    }

    internal static void CancelFlip(ulong requestId)
    {
        lock (_stateGate)
        {
            if (_unpublishedGpuFlips.Remove(requestId, out var unpublished))
                PublishBufferStateLocked(unpublished.Handle, unpublished.Index);
            if (_flipRequests.TryGetValue(requestId, out var request))
            {
                CancelFlipLocked(request);
            }
            Monitor.PulseAll(_stateGate);
        }
    }

    private static void CancelFlipLocked(FlipRequest request)
    {
        if (request.State is FlipRequestState.Reserved or FlipRequestState.GpuDone)
        {
            if (_ports.TryGetValue(request.Handle, out var port))
            {
                port.FlipPendingCount = Math.Max(0, port.FlipPendingCount - 1);
                if (request.GpuQueued && request.State == FlipRequestState.Reserved)
                {
                    port.GpuQueueCount = Math.Max(0, port.GpuQueueCount - 1);
                }
            }
            if (request.FlipEvents is { } flipEvents)
            {
                ArrayPool<FlipEventRegistration>.Shared.Return(flipEvents, clearArray: true);
                request.FlipEvents = null;
            }
        }
        else if (request.AheadPublishedAt != 0 && !request.GpuCompleted && request.GpuQueued &&
            _ports.TryGetValue(request.Handle, out var aheadPort))
        {
            // Published ahead of the GPU: the guest was told, the GPU slot was still held.
            aheadPort.GpuQueueCount = Math.Max(0, aheadPort.GpuQueueCount - 1);
        }

        request.AheadPrevious = null;
        // Completed requests leave event-array ownership with the completion caller.
        request.Outcome = FlipOutcome.Cancelled;
        _flipRequests.Remove(request.RequestId);
        if (_ports.TryGetValue(request.Handle, out var owner)) RefreshLabelLocked(owner, request.BufferIndex);
    }

    internal static bool TryGetAgcBufferLabel(CpuContext ctx, int handle, int index, out ulong label)
    {
        label = 0;
        if (index is < -2 or >= MaxDisplayBuffers) return false;
        if (index < 0) return true;
        lock (_stateGate)
        {
            if (!_ports.TryGetValue(handle, out var port)) return false;
            if (port.Labels == 0)
            {
                var memory = ctx.Memory;
                while (memory is ICpuMemoryWrapper wrapper) memory = wrapper.Inner;
                if (memory is not IGuestMemoryAllocator allocator ||
                    !allocator.TryAllocateGuestMemory(MaxDisplayBuffers * sizeof(ulong), 8, out var address)) return false;
                Span<byte> labels = stackalloc byte[MaxDisplayBuffers * sizeof(ulong)];
                labels.Clear();
                for (var i = 0; i < MaxDisplayBuffers; i++)
                    if (BufferHeldLocked(port, i, ulong.MaxValue, ulong.MaxValue)) labels[i * sizeof(ulong)] = 1;
                if (!memory.TryWrite(address, labels))
                {
                    allocator.TryFreeGuestMemory(address);
                    return false;
                }
                port.LabelMemory = memory;
                port.LabelAllocator = allocator;
                port.Labels = address;
            }
            label = port.Labels + (uint)(index * sizeof(ulong));
            return true;
        }
    }

    internal const uint WaitFlipPadMagic = 0x4b46574b;
    internal static ulong NextFlipRequestId { get { lock (_stateGate) return _nextFlipRequestId + 1; } }
    internal static ulong CurrentEopOrder { get { lock (_stateGate) return _lastReleaseOrder; } }

    internal static bool ReserveAgcFlip(int handle, int index, int mode, long arg, out ulong id)
    {
        id = 0;
        if (mode is < 1 or > 4) return false; // The emulator exposes independent display ports.
        return TryReserveFlipRequest(handle, index, mode, arg, true, out id, recordedEop: true) == 0;
    }

    internal static ulong FindAgcFlip(uint context, ulong label)
    {
        lock (_stateGate)
        {
            foreach (var request in _flipRequests.Values)
            {
                if (!request.RecordedEop || request.ReleaseOrder != 0 ||
                    context != (0x08000000u | (uint)(request.RequestId & 255))) continue;
                var port = _ports[request.Handle];
                var expected = request.BufferIndex < 0 ? 0 : port.Labels + (uint)(request.BufferIndex * sizeof(ulong));
                if (label == expected) return request.RequestId;
            }
            return 0;
        }
    }

    internal static bool ReleaseAgcFlip(ulong id, out FlipRequestInfo info)
    {
        lock (_stateGate)
        {
            // The reservation may have been cancelled or released while checking presenter capacity.
            info = default;
            if (!_flipRequests.TryGetValue(id, out var request) || !request.RecordedEop || request.ReleaseOrder != 0)
                return false;

            request.ReleaseOrder = ++_lastReleaseOrder;
            info = new(request.Handle, request.BufferIndex, request.FlipMode, request.FlipArg);
            _agcBufferState?.PublishEopOrder(_lastReleaseOrder);
            RefreshLabelLocked(_ports[request.Handle], request.BufferIndex);
            return true;
        }
    }

    /// <summary>A recorded flip the command stream released: its port, buffer, mode and argument.</summary>
    public readonly record struct FlipRequestInfo(int Handle, int Index, int Mode, long Arg);

    internal static bool IsAgcBufferSafe(int handle, int index, ulong before, ulong order)
    {
        lock (_stateGate) return !_ports.TryGetValue(handle, out var port) ||
            !BufferHeldLocked(port, index, before, order);
    }

    private static bool BufferHeldLocked(VideoOutPortState port, int index, ulong before, ulong order)
    {
        // Presentation uses a captured image, so only pending flips still need the guest surface.
        foreach (var request in _flipRequests.Values)
        {
            if (request.Handle == port.Handle && request.BufferIndex == index && request.Outcome == FlipOutcome.Pending &&
                (request.RecordedEop ? request.ReleaseOrder != 0 && request.ReleaseOrder <= order : request.RequestId < before))
                return true;
        }
        foreach (var pending in _unpublishedGpuFlips)
            if (pending.Key < before && pending.Value == (port.Handle, index)) return true;
        return false;
    }

    private static void RefreshLabelLocked(VideoOutPortState port, int index)
    {
        PublishBufferStateLocked(port.Handle, index);
        if (port.Labels == 0 || index < 0) return;
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes,
            BufferHeldLocked(port, index, ulong.MaxValue, ulong.MaxValue) ? 1ul : 0ul);
        if (!port.LabelMemory!.TryWrite(port.Labels + (uint)(index * sizeof(ulong)), bytes))
            throw new InvalidOperationException("Cannot publish the display buffer label.");
    }

    // Caller holds the state gate. Publishes one buffer's hold for the split's GPU process: the same answer
    // BufferHeldLocked gives, for any thresholds (AgcBufferStateTable).
    private static void PublishBufferStateLocked(int handle, int index)
    {
        if (_agcBufferState is not { } table || index is < 0 or >= MaxDisplayBuffers || !_ports.ContainsKey(handle)) return;
        ulong minimumRelease = 0, minimumRequest = 0;
        foreach (var request in _flipRequests.Values)
        {
            if (request.Handle != handle || request.BufferIndex != index || request.Outcome != FlipOutcome.Pending) continue;
            if (request.RecordedEop)
            {
                if (request.ReleaseOrder != 0 && (minimumRelease == 0 || request.ReleaseOrder < minimumRelease))
                    minimumRelease = request.ReleaseOrder;
            }
            else if (minimumRequest == 0 || request.RequestId < minimumRequest)
            {
                minimumRequest = request.RequestId;
            }
        }
        foreach (var pending in _unpublishedGpuFlips)
        {
            if (pending.Value == (handle, index) && (minimumRequest == 0 || pending.Key < minimumRequest))
                minimumRequest = pending.Key;
        }
        table.PublishBuffer(handle, index, minimumRelease, minimumRequest);
    }

    // Publishes every buffer's hold and the release order into the table, and keeps it published until detached (null).
    internal static void AttachAgcBufferState(AgcBufferStateTable? table)
    {
        lock (_stateGate)
        {
            _agcBufferState = table;
            if (table is null) return;
            table.Clear();
            table.PublishEopOrder(_lastReleaseOrder);
            foreach (var handle in _ports.Keys)
            {
                for (var index = 0; index < MaxDisplayBuffers; index++)
                {
                    PublishBufferStateLocked(handle, index);
                }
            }
        }
    }

    internal static bool ReleaseNoBufferFlip(int bufferIndex, ulong requestId)
    {
        if (bufferIndex is not (-1 or -2)) return false;
        MarkFlipPresented(requestId);
        return true;
    }

    internal static int PendingFlipRequestCount
    {
        get
        {
            lock (_stateGate)
            {
                return _unpublishedGpuFlips.Count + _flipRequests.Count;
            }
        }
    }

    internal static long DiscardedFlipCount => Interlocked.Read(ref _discardedFlipCount);

    internal static FlipOutcome? GetFlipOutcomeForTests(ulong requestId)
    {
        lock (_stateGate)
        {
            return _flipRequests.TryGetValue(requestId, out var request) ? request.Outcome : null;
        }
    }

    // Diagnostics for a GPU flip; the CPU export path traces in its own body.
    internal static void TraceGpuFlip(ICpuMemory memory, int handle, int bufferIndex, int flipMode, long flipArg, ulong address, int flipEventCount)
    {
        if (_dumpVideoOut && TryGetPort(handle, out var port))
        {
            _ = TryDumpFrame(memory, port, bufferIndex, flipMode, flipArg);
        }

        TraceVideoOut(
            $"videoout.submit_flip handle={handle} index={bufferIndex} mode={flipMode} " +
            $"arg={flipArg} addr=0x{address:X16} submitted=True events={flipEventCount} ordered_completion=True");
        LoadProgressDiagnostics.TraceFlipSubmit(handle, bufferIndex, flipMode, false, true, address, flipEventCount);
        LoadProgressDiagnostics.TraceGpuWaitSnapshot(memory);
    }

    internal static int GetFlipEventCount(ulong requestId)
    {
        lock (_stateGate)
        {
            return _flipRequests.TryGetValue(requestId, out var request) ? request.FlipEventCount : 0;
        }
    }
}
