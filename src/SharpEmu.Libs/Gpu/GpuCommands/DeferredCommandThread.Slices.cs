// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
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

    // ---- the consumer's park ----
    //
    // The consumer announces it is about to sleep (ConsumerIdle), then checks for work; the producer counts its item,
    // then reads the flag and wakes it. That is a store-then-load on each side, which only a full fence orders: without
    // one the consumer's check can be satisfied before its flag is visible, the producer reads the flag as clear and
    // skips the wake, and the consumer sleeps through a queued item until its timeout (100 ms for the GPU worker).
    // The producer's side is the Interlocked increment of _outstanding (a full fence); this is the consumer's.

    private long _parks;
    private long _parkSpinHits;
    private long _parkTimeoutsWithWork;

    /// <summary>
    /// Parks the consumer until an item is queued, <paramref name="wake"/> is set by someone else, or the timeout. With
    /// <paramref name="spinTicks"/> above zero it first spins that long for an item, without sleeping. Returns whether
    /// work was there (or arrived) before the timeout.
    /// </summary>
    public bool ParkConsumer(WaitHandle wake, int milliseconds, long spinTicks = 0)
    {
        Interlocked.Increment(ref _parks);
        if (spinTicks > 0 && SpinForWork(spinTicks))
        {
            Interlocked.Increment(ref _parkSpinHits);
            return true;
        }

        _consumerIdle = true;
        // The store above must be visible before the load in HasWork (see above).
        Interlocked.MemoryBarrier();
        try
        {
            if (HasWork)
            {
                return true;
            }

            if (wake.WaitOne(milliseconds))
            {
                return true;
            }

            // A timeout with an item queued is a wake that was lost (or one that came at the deadline): counted, so a
            // run shows whether it happens.
            if (HasWork)
            {
                Interlocked.Increment(ref _parkTimeoutsWithWork);
            }

            return false;
        }
        finally
        {
            _consumerIdle = false;
        }
    }

    private bool SpinForWork(long spinTicks)
    {
        var deadline = Stopwatch.GetTimestamp() + spinTicks;
        var spinner = new SpinWait();
        while (!HasWork)
        {
            if (Stopwatch.GetTimestamp() >= deadline)
            {
                return false;
            }

            spinner.SpinOnce(sleep1Threshold: -1);
        }

        return true;
    }

    /// <summary>Parks, parks a spin ended, and timeouts that found an item queued, since the last take.</summary>
    public (long Parks, long SpinHits, long TimeoutsWithWork) TakeParkCounters() =>
        (Interlocked.Exchange(ref _parks, 0), Interlocked.Exchange(ref _parkSpinHits, 0),
            Interlocked.Exchange(ref _parkTimeoutsWithWork, 0));
}
