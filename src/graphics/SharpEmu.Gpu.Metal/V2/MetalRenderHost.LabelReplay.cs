// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// The labels and command-processor stores a submission carries, kept until it has finished:
// a submission the GPU discards (one that hung, or an innocent victim of another's hang)
// copies none of them, and a guest that waits on one of those labels then waits forever.
// Ghost of Tsushima's title screen and a Black Myth: Wukong fight froze that way after a
// single GPU hang. Their bytes were staged by the host, so the host can still write them:
// in stream order, and only where no later submission has written since, which a replay of
// an older value would undo. SHARPEMU_METAL_V2_LABEL_REPLAY=0 drops them as before.
internal sealed partial class MetalRenderHost
{
    private static readonly bool LabelReplayEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_REPLAY") != "0";

    private readonly record struct LabelReplay(ulong Serial, ulong GuestAddress, byte[] Bytes);

    private readonly Queue<LabelReplay> _labelReplays = new();

    // The worker records and settles replays; the completion thread settles them too (SettleLabelReplaysOnCompletion).
    // The queue and the newest map change under this lock. The writes run outside it, but never two settles at once
    // (_labelReplaySettleGate): a settle dequeues and writes before the other may dequeue, so the bytes of two replays
    // to one address land in serial order.
    private readonly object _labelReplayGate = new();

    // Held across a whole settle, dequeue and write. Outside every other lock it takes (_labelReplayGate, the
    // completion queue's track lock, the image cache's).
    private readonly object _labelReplaySettleGate = new();

    // The newest submission to carry a store to each address the queue holds one for.
    private readonly Dictionary<ulong, ulong> _labelReplayNewest = [];

    private long _replayedLabels;
    private int _replayReports;

    // Called as the copies are recorded: their staging bytes are what the host wrote there.
    private unsafe void KeepLabelReplays(ReadOnlySpan<DeferredLabelCopy> copies, ulong serial)
    {
        if (!LabelReplayEnabled)
        {
            return;
        }

        foreach (ref readonly var copy in copies)
        {
            var contents = MetalNative.Send(copy.StagingBuffer, SelBufferContents);
            if (contents == 0 || copy.Bytes <= 0 || copy.Bytes > 256)
            {
                continue;
            }

            var bytes = new ReadOnlySpan<byte>((byte*)contents + copy.StagingOffset, copy.Bytes).ToArray();
            lock (_labelReplayGate)
            {
                _labelReplays.Enqueue(new LabelReplay(serial, copy.GuestAddress, bytes));
                _labelReplayNewest[copy.GuestAddress] = serial;
            }
        }
    }

    // With the completion handler: every submission up to completed whose handler has run is
    // settled, in serial order. A failed one (the handler said so) has its stores written;
    // the others drop theirs. Sampling cannot decide this: the in-flight ring lets a
    // submission go unsampled when it is full, and a failed one the ring let go had its
    // stores dropped as if it had finished, so the guest waited on them forever.
    // The outcome is the one per-serial state the handler sets in a single step: a serial reads
    // pending until then, so it is never neither waiting for its handler nor failed.
    // The worker settles only through the serial whose completion work has all run (CompletionWorkRanThrough): a failed
    // serial's labels are written by its own label completion, after every earlier serial's interrupts, flips and stores,
    // and the worker writes only what that left (its handler had not run yet) or drops a completed one's.
    private void SettleLabelReplaysThrough(ulong completed)
    {
        var settledThrough = SettleKnownLabelReplaysThrough(_completions.CompletionWorkRanThrough(completed));
        // Every serial below the first unsettled replay is settled: its outcome is no longer needed.
        _completions.ForgetSettledThrough(settledThrough);
    }

    // On the completion thread, as the completion work of a serial that carries labels runs (in serial order with its
    // stores, host labels and interrupts): a failed one the handler recorded before the serial was reached - the only
    // way a serial the event never passes is reached (MetalCompletionQueue.ReleaseFailedThrough) - has its labels
    // written here, after every earlier serial's completion work and before any later one's. A serial whose handler has
    // not run yet (the common case: its own signal ran) stops the walk; the worker settles it as before.
    private void SettleLabelReplaysOnCompletion(ulong serial) => _ = SettleKnownLabelReplaysThrough(serial);

    // Settles the replays through serial whose submission's outcome is known, in order, each once; stops at the first
    // still waiting for its handler. Returns the serial through which every replay is settled.
    private ulong SettleKnownLabelReplaysThrough(ulong serial)
    {
        lock (_labelReplaySettleGate)
        {
            return SettleKnownLabelReplaysThroughLocked(serial);
        }
    }

    private ulong SettleKnownLabelReplaysThroughLocked(ulong serial)
    {
        while (true)
        {
            LabelReplay replay;
            bool write;
            lock (_labelReplayGate)
            {
                if (!_labelReplays.TryPeek(out replay) || replay.Serial > serial)
                {
                    return _labelReplays.TryPeek(out var next) ? Math.Min(next.Serial - 1, serial) : serial;
                }

                var outcome = _completions.OutcomeOf(replay.Serial);
                if (outcome == MetalSubmissionOutcome.Pending)
                {
                    return Math.Min(replay.Serial - 1, serial);
                }

                _labelReplays.Dequeue();
                var newest = _labelReplayNewest.TryGetValue(replay.GuestAddress, out var latest) ? latest : 0;
                write = newest == replay.Serial && outcome == MetalSubmissionOutcome.Failed;
                if (newest <= replay.Serial)
                {
                    _labelReplayNewest.Remove(replay.GuestAddress);
                }
            }

            if (write)
            {
                WriteReplay(replay);
            }
        }
    }

    // A replay is the host landing a GPU copy the submission recorded and the GPU discarded: when the copy was recorded the
    // cache was told as for any GPU-copied store (InvalidateMemoryFromGpu, InvalidateImagesUnderGpuLabel: the bytes dirty in
    // the images over them, the rest of a GPU-written texture kept). So it notes the store as a
    // completion-landed one does (NoteCompletionLandedStore); a full host write (InvalidateMemory) would refresh such an
    // image from guest memory and drop what the GPU rendered into the rest of it and never published.
    private void WriteReplay(LabelReplay replay)
    {
        bool written;
        using (MetalImageCache.LandToldStore())
        {
            written = _memory.TryWrite(replay.GuestAddress, replay.Bytes);
        }

        if (written)
        {
            _imageCache.NoteCompletionLandedStore(replay.GuestAddress, (ulong)replay.Bytes.Length);
            Interlocked.Increment(ref _replayedLabels);
            if (Interlocked.Increment(ref _replayReports) <= 32)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] A label the failed submission {replay.Serial} carried is written by the host: " +
                    $"address=0x{replay.GuestAddress:X16} bytes={replay.Bytes.Length}.");
            }
        }
    }

    // Without the completion handler (SHARPEMU_METAL_V2_POLL_COMPLETIONS=1): called as each
    // submission is sampled, in serial order: a finished one drops what it carried, a failed
    // one writes it.
    private void SettleLabelReplays(ulong serial, bool failed)
    {
        lock (_labelReplaySettleGate)
        {
            SettleLabelReplaysLocked(serial, failed);
        }
    }

    private void SettleLabelReplaysLocked(ulong serial, bool failed)
    {
        while (true)
        {
            LabelReplay replay;
            bool write;
            lock (_labelReplayGate)
            {
                if (!_labelReplays.TryPeek(out replay) || replay.Serial > serial)
                {
                    return;
                }

                _labelReplays.Dequeue();
                var newest = _labelReplayNewest.TryGetValue(replay.GuestAddress, out var latest) ? latest : 0;
                write = failed && replay.Serial == serial && newest == serial;
                if (newest <= replay.Serial)
                {
                    _labelReplayNewest.Remove(replay.GuestAddress);
                }
            }

            if (write)
            {
                WriteReplay(replay);
            }
        }
    }
}
