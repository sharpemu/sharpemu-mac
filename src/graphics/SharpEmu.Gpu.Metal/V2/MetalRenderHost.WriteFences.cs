// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

// A host read of guest bytes recorded work still writes waits for the submission serial of
// that work, and a serial is signalled only at the end of its command buffer. The coalescer
// keeps one command buffer open across guest submissions, so a word an early submission
// wrote was waited for together with everything recorded after it: the later submissions'
// whole GPU time, on top of the GPU work queued ahead.
//
// A write fence is a second shared event the command buffer signals between two guest
// submissions. It is planted only where the coalescer chose not to commit - a point where a
// commit was legal, so every write noted so far has its work encoded ahead of the signal -
// only when no render pass is open (ending one would store and reload its attachments), and
// only when a write since the last fence touched guest memory the CPU has waited on before
// (64 KiB blocks learned from those waits). Each live write range of that command buffer
// takes the fence's value (MetalGpuWriteRanges.StampFence); a range noted later starts over.
//
// A read waits for the fence when every pending write over its bytes in the newest pending
// serial carries one, and for the serial before it to complete. The guest sees the same bytes
// it would after the whole buffer: the writes it waits for are exactly the ones over its
// bytes, and the older serial covers every write over them from earlier buffers. Ordering with
// CPU writes is unchanged: pending command-processor and label bytes are still applied by the
// callers, and every other user of the write ranges still sees the serial pending.
//
// Eager fences: a block is learned only after a read of it has waited for the whole buffer, so
// the first read of a word, and every read of a word a ring buffer moves to a new block, paid the
// full wait. By default any recorded write since the last fence asks for one, so the first read
// waits for its writer too. The fence is still planted only where a commit was legal and no render
// pass is open, so what it orders is exactly what the learned fence orders; only how often one is
// planted changes (at most once per coalesced submission, CoalesceMaxSubmissions per buffer).
//
// Lazy eager fences: a fence asked for only by the eager rule (no write since the last one touched a block a
// read waited on) does not end an open encoder. Demon's Souls planted ~70 such fences a frame, each ending the
// concurrent compute encoder its coalesced submissions shared, and no read waited on one in 108 s of gameplay.
// The submission boundary is remembered instead (the write-record sequence at that point, a point where a commit
// was legal) and the fence is planted at the next point where no encoder is open and the staged stores are encoded
// anyway (EndEncoders, a render or compute encoder about to open); only records noted up to the boundary take it,
// so what a fence orders is still exactly what the boundary's fence ordered, it just signals later. A commit drops
// a remembered boundary: the serial's own signal follows at once. A write into a learned block still ends the
// encoder at the boundary, as before, so a word the CPU has waited on keeps its narrow wait.
//
// SHARPEMU_METAL_V2_WRITE_FENCES=0 plants none and waits for whole command buffers again.
// SHARPEMU_METAL_V2_EAGER_WRITE_FENCES=0 plants them only for blocks reads have waited on.
// SHARPEMU_METAL_V2_LAZY_WRITE_FENCES=0 ends the open compute encoder for an eager fence too (the old behaviour).
internal sealed partial class MetalRenderHost
{
    private static readonly bool WriteFencesDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WRITE_FENCES") != "0";

    private static readonly bool EagerWriteFencesDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_EAGER_WRITE_FENCES") != "0";

    private static readonly nint SelNotifyListener = MetalNative.Selector("notifyListener:atValue:block:");

    private const int ObservedBlockShift = 16;
    private const int MaxObservedBlocks = 256;

    // A read wider than this is a table or a buffer, not a polled word or an operand.
    private const ulong MaxObservedReadBlocks = 4;

    // How long a fence wait goes before saying, once, that it is still waiting.
    private const int WriteFenceStallMilliseconds = 5000;

    private readonly HashSet<ulong> _observedReadBlocks = [];
    private bool _writeFenceWanted;
    // A write into a block a read waited on: this want ends the open compute encoder at the boundary.
    private bool _writeFenceObservedWanted;
    // A boundary whose eager fence waits for the next point with no encoder open (lazy eager fences).
    private bool _writeFenceDeferred;
    private ulong _writeFenceDeferredSerial;
    private ulong _writeFenceDeferredSequence;
    private long _writeFencesDeferred;
    private long _writeFencesDropped;
    private nint _writeFenceEvent;
    private nint _writeFenceListener;
    private bool _writeFenceUnavailable;
    private ulong _writeFencePlanted;
    private long _writeFencesPlanted;
    private long _writeFenceWaits;
    private long _writeFenceReads;
    private long _writeFenceRenderSkips;

    /// <summary>Whether reads may wait for a write fence instead of the whole command buffer.</summary>
    internal bool WriteFences { get; set; } = WriteFencesDefault;

    /// <summary>Whether any recorded write asks for a fence, not only one into a block a read waited on.</summary>
    internal bool EagerWriteFences { get; set; } = EagerWriteFencesDefault;

    /// <summary>Whether a fence only the eager rule wants waits for the next encoder end instead of ending one.</summary>
    // A live switch (LiveSwitches.LazyWriteFences): the worker sets it at its frame boundary (MetalRenderHost.Live.cs).
    internal bool LazyWriteFences { get; set; } = SharpEmu.HLE.Diagnostics.LiveSwitches.LazyWriteFences.Value != 0;

    /// <summary>Boundaries whose fence was left for a later encoder end, and those a commit dropped.</summary>
    internal (long Deferred, long Dropped) LazyWriteFenceCounters =>
        (Interlocked.Read(ref _writeFencesDeferred), Interlocked.Read(ref _writeFencesDropped));

    /// <summary>Tests only: runs with the command buffer just after a fence is planted.</summary>
    internal Action<nint>? WriteFencePlantedHook { get; set; }

    /// <summary>Host waits for the GPU since the last PERF report (tests read it).</summary>
    internal long HostGpuWaits => Interlocked.Read(ref _gpuWaits);

    internal (long Planted, long Waits, long Reads, long RenderSkips) WriteFenceCounters =>
        (Interlocked.Read(ref _writeFencesPlanted), Interlocked.Read(ref _writeFenceWaits),
            Interlocked.Read(ref _writeFenceReads), Interlocked.Read(ref _writeFenceRenderSkips));

    private string TakeWriteFenceCounters() =>
        $" write_fences={Interlocked.Exchange(ref _writeFencesPlanted, 0)}" +
        $" write_fence_waits={Interlocked.Exchange(ref _writeFenceWaits, 0)}" +
        $" write_fence_reads={Interlocked.Exchange(ref _writeFenceReads, 0)}" +
        $" write_fence_render_skips={Interlocked.Exchange(ref _writeFenceRenderSkips, 0)}" +
        $" write_fence_deferred={Interlocked.Exchange(ref _writeFencesDeferred, 0)}" +
        $" write_fence_dropped={Interlocked.Exchange(ref _writeFencesDropped, 0)}" +
        $" context_encoder_imbalances={ContextEncoderImbalances}";

    // A read that had to wait for recorded work: its bytes are worth a fence next time.
    private void NoteObservedRead(ulong address, ulong size)
    {
        if (!WriteFences || _writeFenceUnavailable || size == 0 || address > ulong.MaxValue - size)
        {
            return;
        }

        var first = address >> ObservedBlockShift;
        var last = (address + size - 1) >> ObservedBlockShift;
        if (last - first >= MaxObservedReadBlocks)
        {
            return;
        }

        if (_observedReadBlocks.Count + (int)(last - first + 1) > MaxObservedBlocks)
        {
            _observedReadBlocks.Clear();
        }

        for (var block = first; block <= last; block++)
        {
            _observedReadBlocks.Add(block);
        }
    }

    // A recorded write: any one (eager), or one into a block the CPU has waited on, asks for a fence
    // at the next boundary. Only the second kind ends an open encoder for it when fences are lazy.
    private void NoteFencedWrite(ulong address, ulong size)
    {
        if (_writeFenceObservedWanted || !WriteFences || size == 0 || address > ulong.MaxValue - size)
        {
            return;
        }

        var lazy = LazyWriteFences;
        if (EagerWriteFences && !_writeFenceUnavailable)
        {
            _writeFenceWanted = true;
            if (!lazy)
            {
                _writeFenceObservedWanted = true;
                return;
            }
        }

        if (_observedReadBlocks.Count == 0)
        {
            return;
        }

        if (WritesObservedBlock(address, size))
        {
            _writeFenceWanted = true;
            _writeFenceObservedWanted = true;
        }
    }

    private bool WritesObservedBlock(ulong address, ulong size)
    {
        var first = address >> ObservedBlockShift;
        var last = (address + size - 1) >> ObservedBlockShift;
        if ((ulong)_observedReadBlocks.Count <= last - first)
        {
            foreach (var block in _observedReadBlocks)
            {
                if (block >= first && block <= last)
                {
                    return true;
                }
            }

            return false;
        }

        for (var block = first; block <= last; block++)
        {
            if (_observedReadBlocks.Contains(block))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// A guest submission ended and the coalescer keeps the command buffer open: plants a write
    /// fence when a write since the last one touched memory the CPU reads.
    /// </summary>
    private void PlantWriteFenceIfWanted()
    {
        if (!_writeFenceWanted || !WriteFences || _commandBuffer == 0)
        {
            return;
        }

        var encoderOpen = _renderEncoder != 0 || _computeEncoder != 0;
        if (encoderOpen && !_writeFenceObservedWanted)
        {
            // Only the eager rule wants this one: remember the boundary (a commit is legal here, so every
            // write noted so far is encoded or owed to the staged stores the next encoder end encodes) and
            // plant at that end instead of cutting the encoder now.
            if (!EnsureWriteFenceEvent())
            {
                _writeFenceWanted = false;
                return;
            }

            _writeFenceDeferred = true;
            _writeFenceDeferredSerial = _submissionSerial;
            _writeFenceDeferredSequence = _gpuWrites.Sequence;
            _writeFenceWanted = false;
            Interlocked.Increment(ref _writeFencesDeferred);
            return;
        }

        if (_renderEncoder != 0)
        {
            // Ending the pass costs more than the narrower wait saves; the want stays for the
            // next boundary, and a read before it waits for the whole buffer as before.
            Interlocked.Increment(ref _writeFenceRenderSkips);
            return;
        }

        if (!EnsureWriteFenceEvent())
        {
            _writeFenceWanted = false;
            _writeFenceObservedWanted = false;
            return;
        }

        // The signal goes between encoders, after the staged stores and label copies the
        // encoders owe, which ending them encodes. The fence below covers a remembered boundary too.
        _writeFenceDeferred = false;
        EndEncoders(PassEndCause.Other);
        if (_renderEncoder != 0 || _computeEncoder != 0)
        {
            return;
        }

        SignalWriteFence(maxSequence: ulong.MaxValue);
        _writeFenceWanted = false;
        _writeFenceObservedWanted = false;
        _writeFenceDeferred = false;
    }

    private Func<ulong, ulong, bool>? _heldCopyLandsAfterFence;

    /// <summary>Tests: plants a write fence at this point, as a boundary that wanted one does.</summary>
    internal bool PlantWriteFenceForTest()
    {
        if (!EnsureWriteFenceEvent())
        {
            return false;
        }

        EndEncoders(PassEndCause.Other);
        SignalWriteFence(maxSequence: ulong.MaxValue);
        return true;
    }

    /// <summary>Tests: the write fence a read of the range in the open buffer would wait for (0: the whole serial).</summary>
    internal ulong WriteFenceOfForTest(ulong address, ulong size) => _gpuWrites.WriteFence(address, size, _submissionSerial);

    private void SignalWriteFence(ulong maxSequence)
    {
        var value = ++_writeFencePlanted;
        MetalV2Native.SendEventValue(_commandBuffer, SelEncodeSignalEvent, _writeFenceEvent, value);
        // A copy still held for the commit (LabelsAtCommit: a held occlusion dump, a label, a CP store) was noted when
        // it was recorded but is encoded after this signal: its record keeps waiting for the serial, or a read at the
        // fence would see the bytes from before the copy.
        _gpuWrites.StampFence(_submissionSerial, value, maxSequence,
            _deferredLabelCopies.Count != 0 ? _heldCopyLandsAfterFence ??= DeferredLabelCopiesTouch : null);
        Interlocked.Increment(ref _writeFencesPlanted);
        WriteFencePlantedHook?.Invoke(_commandBuffer);
    }

    /// <summary>
    /// A point with no encoder open and the staged stores encoded: plants the fence a boundary left
    /// for it. Only the records noted up to that boundary take it.
    /// </summary>
    private void PlantDeferredWriteFence()
    {
        if (!_writeFenceDeferred || _renderEncoder != 0 || _computeEncoder != 0 || _contextEncodersOpen != 0)
        {
            return;
        }

        _writeFenceDeferred = false;
        if (_commandBuffer == 0 || _writeFenceDeferredSerial != _submissionSerial || _writeFenceEvent == 0)
        {
            // The boundary's command buffer was committed without passing here: its serial says it all.
            Interlocked.Increment(ref _writeFencesDropped);
            return;
        }

        SignalWriteFence(_writeFenceDeferredSequence);
    }

    /// <summary>The command buffer is being committed: its own signal follows, so a remembered boundary needs no fence.</summary>
    private void DropDeferredWriteFence()
    {
        if (_writeFenceDeferred)
        {
            _writeFenceDeferred = false;
            Interlocked.Increment(ref _writeFencesDropped);
        }
    }

    private bool EnsureWriteFenceEvent()
    {
        if (_writeFenceEvent != 0)
        {
            return true;
        }

        if (_writeFenceUnavailable)
        {
            return false;
        }

        // A fence is signalled in the middle of a command buffer, where no completion handler
        // runs; without a listener to wake the waiter it would be found by a timed poll, which
        // is slower than waiting for the buffer.
        var block = MetalCompletionSignal.Block;
        var listenerClass = MetalNative.Class("MTLSharedEventListener");
        if (!_completions.WantsCompletionHandler || block == 0 || listenerClass == 0)
        {
            _writeFenceUnavailable = true;
            return false;
        }

        var listener = MetalNative.Send(MetalNative.Send(listenerClass, MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        var sharedEvent = MetalNative.Send(_device, SelNewSharedEvent);
        if (listener == 0 || sharedEvent == 0)
        {
            if (listener != 0)
            {
                MetalNative.SendVoid(listener, SelRelease);
            }

            if (sharedEvent != 0)
            {
                MetalNative.SendVoid(sharedEvent, SelRelease);
            }

            _writeFenceUnavailable = true;
            return false;
        }

        _writeFenceListener = listener;
        _writeFenceEvent = sharedEvent;
        return true;
    }

    private bool WriteFenceReached(ulong value) =>
        MetalV2Native.SendValue64(_writeFenceEvent, SelSignaledValue) >= value;

    /// <summary>
    /// Waits for the write fence that covers every pending write over the range in
    /// <paramref name="pending"/>, the newest serial writing it, and for the serial before it.
    /// False when no fence covers them all; the caller then waits for the serial.
    /// </summary>
    private bool TryWaitForWriteFence(ulong address, ulong size, ulong pending)
    {
        if (!WriteFences || _writeFencePlanted == 0 || _writeFenceEvent == 0)
        {
            return false;
        }

        var fence = _gpuWrites.WriteFence(address, size, pending);
        if (fence == 0)
        {
            return false;
        }

        // The fence was planted in the serial's own command buffer: it signals once that runs.
        if (_commandBuffer != 0 && pending >= _submissionSerial)
        {
            FlushCommandBuffer(MetalFlushCause.WaitGpu);
        }

        var older = pending - 1;
        bool Landed() => (WriteFenceReached(fence) && _completions.SignaledValue >= older) ||
            _completions.SignaledValue >= pending;
        if (Landed())
        {
            Interlocked.Increment(ref _writeFenceReads);
            return true;
        }

        using var waitProfile = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandGpuWait);
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        // One notification for this value; the block is the completion handler's, so it wakes
        // the same waiters a finished command buffer does.
        SendNotifyListener(_writeFenceEvent, SelNotifyListener, _writeFenceListener, fence, MetalCompletionSignal.Block);
        while (!_completions.WaitUntil(Landed, WriteFenceStallMilliseconds))
        {
            MetalV2Diagnostics.WarnOnce(
                "write-fence-stall",
                $"A write-fence wait has not finished in {WriteFenceStallMilliseconds} ms and is still waiting: " +
                $"fence={fence} reached={MetalV2Native.SendValue64(_writeFenceEvent, SelSignaledValue)} serial={pending} " +
                $"completed={CompletedSerial}.");
        }

        if (!Landed())
        {
            // The wait was cancelled (the presenter stops the worker) before the GPU got there: the bytes are not written,
            // so this is no fence answer. The caller's serial wait owns what a cancelled wait means (it retires by what
            // the GPU really completed); counted here as a read the fence answered, the bytes were taken as landed.
            return false;
        }

        var buffer = InFlightBufferFor(pending, out var commitTime);
        var signalled = System.Diagnostics.Stopwatch.GetTimestamp() - started;
        ReportWait(pending, started, started, buffer, commitTime, new MetalCompletionWait(signalled, 0),
            MetalWaitReason.ReadRange, partial: true);
        Interlocked.Increment(ref _writeFenceWaits);
        Interlocked.Increment(ref _partialWaits);
        var completed = CompletedSerial;
        _guestMemory.NoteCompleted(completed);
        _gpuWrites.Retire(completed);
        RetirePendingCopies(completed);
        _cpOverlay.Retire(completed);
        _labelOverlay.Retire(completed);
        InvalidateWordLines();
        return true;
    }

    private void DisposeWriteFences()
    {
        if (_writeFenceEvent != 0)
        {
            MetalNative.SendVoid(_writeFenceEvent, SelRelease);
            _writeFenceEvent = 0;
        }

        if (_writeFenceListener != 0)
        {
            MetalNative.SendVoid(_writeFenceListener, SelRelease);
            _writeFenceListener = 0;
        }
    }

    // -notifyListener:atValue:block:
    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static partial void SendNotifyListener(nint receiver, nint selector, nint listener, ulong value, nint block);
}
