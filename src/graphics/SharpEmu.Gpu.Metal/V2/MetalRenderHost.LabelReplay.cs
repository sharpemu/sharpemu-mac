// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// The labels and command-processor stores a submission carries, kept until it has finished:
// a submission the GPU discards (one that hung, or an innocent victim of another's hang)
// copies none of them, and a guest that waits on one of those labels then waits forever.
// Ghost of Tsushima's title screen and a Black Myth: Wukong fight froze that way after a
// single GPU hang. Their bytes were staged by the host, so the host can still write them:
// in stream order, and only where no later submission has written since, which a replay of
// an older value would undo. A submission may store to one address many times (a queue that
// counts its flushes in one label): each of those lands, in order, so the last one stays.
// SHARPEMU_METAL_V2_LABEL_REPLAY=0 drops them as before.
internal sealed partial class MetalRenderHost
{
    private static readonly bool LabelReplayEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_LABEL_REPLAY") != "0";

    private const int LongestLabelReplayBytes = 256;

    // Order tells the stores of one submission apart.
    private readonly record struct LabelReplay(ulong Serial, long Order, ulong GuestAddress, byte[] Bytes);

    private readonly Queue<LabelReplay> _labelReplays = new();

    // The worker records and settles replays; the completion thread settles them too (SettleLabelReplaysOnCompletion).
    // The queue and the newest map change under this lock. The writes run outside it, but never two settles at once
    // (_labelReplaySettleGate): a settle dequeues and writes before the other may dequeue, so the bytes of two replays
    // to one address land in serial order.
    private readonly object _labelReplayGate = new();

    // Held across a whole settle, dequeue and write. Outside every other lock it takes (_labelReplayGate, the
    // completion queue's track lock, the image cache's).
    private readonly object _labelReplaySettleGate = new();

    // The newest store to each four-byte word the queue holds one for: stores are whole words, and two that overlap need
    // not start at the same address or be of one size.
    private readonly Dictionary<ulong, (ulong Serial, long Order)> _labelReplayNewest = [];
    private long _labelReplayOrder;

    private long _replayedLabels;
    private long _refusedReplays;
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
            if (contents == 0 || copy.Bytes <= 0 || copy.Bytes > LongestLabelReplayBytes)
            {
                continue;
            }

            var bytes = new ReadOnlySpan<byte>((byte*)contents + copy.StagingOffset, copy.Bytes).ToArray();
            lock (_labelReplayGate)
            {
                var order = ++_labelReplayOrder;
                _labelReplays.Enqueue(new LabelReplay(serial, order, copy.GuestAddress, bytes));
                for (var word = copy.GuestAddress & ~3UL; word < copy.GuestAddress + (ulong)bytes.Length; word += 4)
                {
                    _labelReplayNewest[word] = (serial, order);
                }
            }
        }
    }

    // Under _labelReplayGate, as a replay leaves the queue: whether each word it covers is still its submission's to
    // write, first word first. Returns how many words it covers.
    private int TakeReplayWordsLocked(in LabelReplay replay, Span<bool> writes)
    {
        var count = 0;
        for (var word = replay.GuestAddress & ~3UL; word < replay.GuestAddress + (ulong)replay.Bytes.Length; word += 4)
        {
            // The entry stays until the newest store to the word leaves the queue, which is in recorded order.
            var newest = _labelReplayNewest.GetValueOrDefault(word);
            writes[count++] = newest.Serial == replay.Serial;
            if (newest.Order == replay.Order)
            {
                _labelReplayNewest.Remove(word);
            }
        }

        return count;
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
        Span<bool> words = stackalloc bool[LongestLabelReplayBytes / 4 + 1];
        while (true)
        {
            LabelReplay replay;
            bool write;
            int count;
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
                count = TakeReplayWordsLocked(replay, words);
                write = outcome == MetalSubmissionOutcome.Failed;
            }

            if (write)
            {
                WriteReplay(replay, words[..count]);
            }
        }
    }

    // A replay is the host landing a GPU copy the submission recorded and the GPU discarded: when the copy was recorded the
    // cache was told as for any GPU-copied store (InvalidateMemoryFromGpu, InvalidateImagesUnderGpuLabel: the bytes dirty in
    // the images over them, the rest of a GPU-written texture kept). So it notes the store as a
    // completion-landed one does (NoteCompletionLandedStore); a full host write (InvalidateMemory) would refresh such an
    // image from guest memory and drop what the GPU rendered into the rest of it and never published.
    // words says which of its words no later submission has stored to: each run of those is one write.
    private void WriteReplay(in LabelReplay replay, ReadOnlySpan<bool> words)
    {
        var start = replay.GuestAddress;
        var end = start + (ulong)replay.Bytes.Length;
        var firstWord = start & ~3UL;
        for (var word = 0; word < words.Length; word++)
        {
            if (!words[word])
            {
                continue;
            }

            var run = word;
            while (word + 1 < words.Length && words[word + 1])
            {
                word++;
            }

            var from = Math.Max(firstWord + (ulong)run * 4, start);
            var to = Math.Min(firstWord + (ulong)(word + 1) * 4, end);
            WriteReplayedBytes(replay.Serial, from, replay.Bytes.AsSpan((int)(from - start), (int)(to - from)));
        }
    }

    private void WriteReplayedBytes(ulong serial, ulong address, ReadOnlySpan<byte> bytes)
    {
        bool written;
        using (MetalImageCache.LandToldStore())
        {
            written = _memory.TryWrite(address, bytes);
        }

        if (!written)
        {
            // A guest that waits for these bytes waits forever.
            Interlocked.Increment(ref _refusedReplays);
            MetalV2Diagnostics.WarnOnce(
                "label-replay-refused",
                $"A label the failed submission {serial} carried could not be written: address=0x{address:X16} " +
                $"bytes={bytes.Length}. Later ones are counted on the PERF line.");
            return;
        }

        _imageCache.NoteCompletionLandedStore(address, (ulong)bytes.Length);
        Interlocked.Increment(ref _replayedLabels);
        if (Interlocked.Increment(ref _replayReports) <= 32)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] A label the failed submission {serial} carried is written by the host: " +
                $"address=0x{address:X16} bytes={bytes.Length}.");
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
        Span<bool> words = stackalloc bool[LongestLabelReplayBytes / 4 + 1];
        while (true)
        {
            LabelReplay replay;
            int count;
            lock (_labelReplayGate)
            {
                if (!_labelReplays.TryPeek(out replay) || replay.Serial > serial)
                {
                    return;
                }

                _labelReplays.Dequeue();
                count = TakeReplayWordsLocked(replay, words);
            }

            if (failed && replay.Serial == serial)
            {
                WriteReplay(replay, words[..count]);
            }
        }
    }
}
