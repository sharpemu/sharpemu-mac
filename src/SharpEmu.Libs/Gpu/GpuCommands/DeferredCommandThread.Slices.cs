// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.GpuCommands;

public sealed partial class DeferredCommandThread
{
    // ---- slice prologues ----
    //
    // Every slice the queue runs begins with host work for the consumer (MetalRenderHost.BeginSubmission: the heap and
    // label-staged epochs, the occlusion queue, the coalescing deadline, the command buffer). Most slices resume a head
    // whose wait is still unmet and post nothing else (Demon's Souls: ~750 of ~790 a frame), so the prologue is not
    // posted at BeginSlice: the first item the slice posts puts it in front of itself, and a slice that posts nothing
    // posts no prologue (EndSlice). Every item the slice posts still runs after its prologue, in the order they were
    // posted, so nothing the consumer runs for the slice sees a state the eager post would not have given it.

    private Action<int, ulong>? _slicePrologue;
    private bool _slicePrologueOwed;
    private int _sliceQueue;
    private ulong _sliceSubmission;
    private long _slicesBegun;
    private long _slicePrologues;
    private long _sliceProloguesSkipped;

    // Items enqueued since the thread was made, on the producer's side. Never reset.
    private long _postSequence;

    /// <summary>
    /// The consumer's side of a slice's beginning, given its queue and submission. Set once, before the first slice.
    /// </summary>
    public Action<int, ulong>? SlicePrologue
    {
        get => _slicePrologue;
        set => _slicePrologue = value;
    }

    /// <summary>On the producer thread: a slice of this queue's submission begins. Its prologue is owed.</summary>
    public void BeginSlice(int queueId, ulong submissionId)
    {
        if (_slicePrologue is null)
        {
            throw GpuFatal.Fatal("A slice began on the command thread with no slice prologue set.");
        }

        _slicesBegun++;
        _slicePrologueOwed = true;
        _sliceQueue = queueId;
        _sliceSubmission = submissionId;
    }

    /// <summary>
    /// On the producer thread: the slice begun last has ended. Returns whether it posted anything (its prologue went out
    /// in front of its first item); a slice that posted nothing leaves nothing for the consumer.
    /// </summary>
    public bool EndSlice()
    {
        if (!_slicePrologueOwed)
        {
            return true;
        }

        _slicePrologueOwed = false;
        _sliceProloguesSkipped++;
        return false;
    }

    /// <summary>Whether the slice begun last has posted nothing yet (its prologue is still owed).</summary>
    public bool SlicePrologueOwed => _slicePrologueOwed;

    /// <summary>
    /// Items enqueued so far, on the producer thread. Two reads that agree say nothing was posted between them, the
    /// slice prologue included.
    /// </summary>
    public long PostSequence => _postSequence;

    /// <summary>Slices begun, prologues posted and prologues left out (the slice posted nothing), since the last take.</summary>
    public (long Begun, long Posted, long Skipped) TakeSliceCounters() =>
        (Interlocked.Exchange(ref _slicesBegun, 0), Interlocked.Exchange(ref _slicePrologues, 0),
            Interlocked.Exchange(ref _sliceProloguesSkipped, 0));

    private void EnqueueSlicePrologue()
    {
        _slicePrologueOwed = false;
        _slicePrologues++;
        var item = RentAsyncItem(Kind.SlicePrologue);
        item.SliceQueue = _sliceQueue;
        item.Address = _sliceSubmission;
        // It orders GPU commands and reads nothing a program resolution reads (as PostOrdering).
        item.Ungated = true;
        Enqueue(item);
    }
}
