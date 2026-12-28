// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// A writeback is the GPU storing an image's bytes into guest memory, and it runs when the GPU
// reaches it - up to the GPU's lag after it was recorded, which in Silent Hill reached 200 ms.
// The guest decides when memory is free from labels, and a writeback is recorded behind the
// labels that report the image's last use: an image evicted for the budget (or written back
// because something new overlaps it) is published at the point the stream has reached, not
// where the guest last used it. In that window the guest may already have freed the block and
// built something else in it. Its stores no longer fault - a released image has no watch - so
// the writeback then lands over them: Silent Hill's emulation thread called through a vtable
// that had become a released render target's pixels (0xFF405460FF00010D).
//
// So the range a writeback stores into stays write-watched until the submission carrying it
// completes, and a guest store that faults there waits for that completion before it lands.
// The store then follows the writeback, as it followed the GPU's write on the hardware.
//
// A range written back again before the GPU reached the last writeback - a target flushed for
// a binding on every draw - extends its fence to the newer submission rather than adding one,
// and the fenced ranges share one page-guard watch per page (MetalPageWatchSet): the guard
// counts at most 127 watches a page, and Silent Hill, 400 ms behind on the GPU, reached that.
//
// The wait holds no cache lock and asks the worker to commit a submission it is still recording;
// a committed command buffer needs nothing more from the CPU to complete (or to fail, which
// counts as completed). So it waits until the submission completes, however long the GPU takes:
// it used to give up after SHARPEMU_METAL_V2_WRITEBACK_FENCE_TIMEOUT_MS (250 ms), let the write
// land, and the late writeback then landed over it - under load Demon's Souls' GPU ran 244-327 ms
// behind, a file read into a reused target's memory was replaced by its texels, and the load
// never finished. The timeout is now the point a wait is reported as stalled (once per wait,
// wb_fence_stalls, wb_fence_stall_max_ms) and keeps waiting. It returns early only when the host
// is stopping (shutdown, the cache stops watching, the completion waits are cancelled), and that
// is warned as a write that "did not wait for it". On the GPU worker, which cannot wait for a
// submission off itself, the wait is a commit and a wait for the GPU (WaitForGpu).
// SHARPEMU_METAL_V2_WRITEBACK_FENCE=0 keeps no watch at all.
//
// A managed (HLE) write never faults, so it asks before it lands instead: it waits for a
// fenced writeback over its exact bytes (WaitForFencedWritebacksUnder).
internal sealed partial class MetalImageCache
{
    private static readonly bool WritebackFenceDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WRITEBACK_FENCE") != "0";

    private static readonly int WritebackFenceTimeoutDefault =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WRITEBACK_FENCE_TIMEOUT_MS"), out var ms) && ms > 0
            ? ms
            : 250;

    private const int MaxFenceTimeoutReports = 8;

    private readonly object _fenceGate = new();
    private readonly List<FencedWriteback> _fencedWritebacks = [];
    private MetalPageWatchSet? _fencedPages;
    private int _fencedWritebackCount;
    private long _fencedWritebacksAdded;
    private long _fencesExtended;
    private long _fenceWaits;
    private long _fenceWaitTicks;
    private long _fenceTimeouts;
    private int _fenceTimeoutReports;
    private long _fenceStalls;
    private long _fenceStallMaxTicks;
    private long _fenceCompletionWrites;
    private long _fenceStoresUnderWritebacks;
    private int _fenceStallReports;
    // A negative page-filter answer avoids the monitor on unrelated guest stores.
    // Counts are published before installing a watch, and removed after dropping it. The pages are the
    // watch's own: a store beside the writeback in the same page faults on the watch too, and needs the answer.
    // Collisions and large queries take the original locked path.
    private const int FenceFilterBits = 14;
    private readonly int[]? _fencePageCounts =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_FENCE_PAGE_FILTER")
            ? new int[1 << FenceFilterBits] : null;
    private long _fenceFilterSkipped;
    private long _fenceFilterChecked;

    private static int FenceFilterSlot(ulong page) =>
        (int)((page * 0x9E3779B97F4A7C15UL) >> (64 - FenceFilterBits));

    private void UpdateFenceFilter(ulong address, ulong size, int delta)
    {
        if (_fencePageCounts is not { } counts) return;
        var last = (address + size - 1) / TrackerLayout.PageBytes;
        for (var page = address / TrackerLayout.PageBytes; page <= last; page++)
            Interlocked.Add(ref counts[FenceFilterSlot(page)], delta);
    }

    private bool MayOverlapFence(ulong address, ulong size)
    {
        if (_fencePageCounts is not { } counts || size == 0 || size > ulong.MaxValue - address)
            return true;
        var first = address / TrackerLayout.PageBytes;
        var last = (address + size - 1) / TrackerLayout.PageBytes;
        if (last - first < 64)
        {
            for (var page = first; page <= last; page++)
                if (Volatile.Read(ref counts[FenceFilterSlot(page)]) != 0)
                {
                    Interlocked.Increment(ref _fenceFilterChecked);
                    return true;
                }
            Interlocked.Increment(ref _fenceFilterSkipped);
            return false;
        }
        Interlocked.Increment(ref _fenceFilterChecked);
        return true;
    }

    private readonly record struct FencedWriteback(ulong Address, ulong Size, ulong Serial, MetalWritebackCause Cause);

    /// <summary>Whether a recorded writeback keeps its guest range watched until it completes.</summary>
    internal bool WritebackFenceEnabled { get; set; } = WritebackFenceDefault;

    /// <summary>How long a wait for a writeback's submission goes before it is reported as stalled; it keeps waiting.</summary>
    internal int WritebackFenceTimeoutMilliseconds { get; set; } = WritebackFenceTimeoutDefault;

    /// <summary>Writebacks whose range is still watched for their submission.</summary>
    internal int FencedWritebackCount => Volatile.Read(ref _fencedWritebackCount);

    /// <summary>
    /// Writeback runs staged because no window held them whole, writebacks that left some
    /// bytes behind, and writebacks that recorded nothing.
    /// </summary>
    /// <summary>Upload pieces the transfer refused, which reached nothing.</summary>
    internal long RefusedUploads => Interlocked.Read(ref _refusedUploads);

    internal (long StagedRuns, long Partial, long Unrecorded) WritebackCarryCounts =>
        (Interlocked.Read(ref _stagedWritebackRuns), Interlocked.Read(ref _shortWritebacks),
            Interlocked.Read(ref _unrecordedWritebacks));

    /// <summary>
    /// Writes that waited for a writeback, and the waits that gave up (only a stopping host ends a wait
    /// before the writeback completes).
    /// </summary>
    internal (long Waits, long Timeouts) FenceWaitCounts =>
        (Interlocked.Read(ref _fenceWaits), Interlocked.Read(ref _fenceTimeouts));

    /// <summary>Writes of the completion thread over a page some fence watches, which never wait for one.</summary>
    internal long FenceCompletionWrites => Interlocked.Read(ref _fenceCompletionWrites);

    /// <summary>
    /// Writes of the completion thread that found a writeback of their exact bytes in flight, which completes over them:
    /// order failures (<see cref="LandsAheadOfFences"/>), always 0 while the stores keep their order.
    /// </summary>
    internal long FenceStoresUnderWritebacks => Interlocked.Read(ref _fenceStoresUnderWritebacks);

    /// <summary>Waits that went past the stall report (and kept waiting).</summary>
    internal long FenceWaitStalls => Interlocked.Read(ref _fenceStalls);

    /// <summary>
    /// The page guard's write watches held now (every watcher's, one per page each), and the
    /// highest count one page reached since the last call; the guard fails past 127.
    /// </summary>
    public (long Live, int PeakPerPage) TakePageWatchCounters() =>
        (_pages.LiveWriteWatches, _pages.TakePeakPageWriteWatches());

    /// <summary>The CHURN line's fence counters since the last call.</summary>
    public string TakeWritebackFenceCounters()
    {
        FlushUnwrittenWritebackReports();
        var added = Interlocked.Exchange(ref _fencedWritebacksAdded, 0);
        long extended;
        lock (_fenceGate)
        {
            extended = _fencesExtended;
            _fencesExtended = 0;
        }

        var waits = Interlocked.Exchange(ref _fenceWaits, 0);
        var ticks = Interlocked.Exchange(ref _fenceWaitTicks, 0);
        var timeouts = Interlocked.Exchange(ref _fenceTimeouts, 0);
        var stalls = Interlocked.Exchange(ref _fenceStalls, 0);
        var stallMaxMs = Interlocked.Exchange(ref _fenceStallMaxTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        var waitMs = ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        return $" wb_fenced={added} wb_fence_extended={extended} wb_fence_live={FencedWritebackCount} wb_fence_waits={waits} " +
            $"wb_fence_wait_ms={waitMs:F1} wb_fence_timeouts={timeouts} wb_fence_stalls={stalls} wb_fence_stall_max_ms={stallMaxMs:F1} " +
            $"wb_fence_completion_writes_total={Interlocked.Read(ref _fenceCompletionWrites)} " +
            $"wb_fence_stores_under_total={Interlocked.Read(ref _fenceStoresUnderWritebacks)} " +
            $"wb_staged_runs_total={Interlocked.Read(ref _stagedWritebackRuns)} " +
            $"wb_partial_total={Interlocked.Read(ref _shortWritebacks)} " +
            $"wb_unrecorded_total={Interlocked.Read(ref _unrecordedWritebacks)} " +
            $"upload_refused_total={Interlocked.Read(ref _refusedUploads)} " +
            $"wb_fence_filter_skip={Interlocked.Exchange(ref _fenceFilterSkipped, 0)} " +
            $"wb_fence_filter_check={Interlocked.Exchange(ref _fenceFilterChecked, 0)}" +
            StorePublishCounterText() + TakeFenceHoldReport();
    }

    // The writeback of these bytes was just recorded into the submission with this serial.
    // Caller holds the lock, on the GPU worker.
    private void FenceWriteback(ulong address, ulong size, ulong serial, MetalWritebackCause cause)
    {
        if (size != 0 && Volatile.Read(ref PendingCompletionStores) != 0)
        {
            // Every recorded writeback comes through here: none may cover a store a completion still owes
            // (MetalImageCache.CompletionStores.cs).
            _owner.NoteWritebackRecorded(address, size, serial);
        }

        if (!WritebackFenceEnabled || _watchingStopped || size == 0 || serial <= _owner.CompletedSerial)
        {
            return;
        }

        ClaimPendingFence(address, size, serial);
        lock (_fenceGate)
        {
            using var fenceHold = MeasureFenceHold();
            PruneFencedWritebacksLocked(_owner.CompletedSerial);
            // Serials complete in order, so waiting for the newer writeback covers the older.
            var index = _fencedWritebacks.Count - 1;
            while (index >= 0 && (_fencedWritebacks[index].Address != address || _fencedWritebacks[index].Size != size))
            {
                index--;
            }

            if (index >= 0)
            {
                var entry = _fencedWritebacks[index];
                _fencedWritebacks[index] = entry with { Serial = Math.Max(entry.Serial, serial), Cause = cause };
                _fencesExtended++;
            }
            else
            {
                UpdateFenceFilter(address, size, 1);
                (_fencedPages ??= new MetalPageWatchSet(_pages)).Add(address, size);
                _fencedWritebacks.Add(new FencedWriteback(address, size, serial, cause));
                Volatile.Write(ref _fencedWritebackCount, _fencedWritebacks.Count);
            }
        }

        Interlocked.Increment(ref _fencedWritebacksAdded);
    }

    // Drops the watch of every writeback the GPU has finished.
    private void PruneFencedWritebacks()
    {
        if (Volatile.Read(ref _fencedWritebackCount) == 0)
        {
            return;
        }

        lock (_fenceGate)
        {
            using var fenceHold = MeasureFenceHold();
            PruneFencedWritebacksLocked(_owner.CompletedSerial);
        }
    }

    // A completed fence of a live image's writeback - for an alias or a binding, which the GPU
    // consumes - keeps its watch this many submissions, and at most this many fences are kept: a
    // range written back again soon (an alias written back for its partner every frame, which
    // Black Myth: Wukong does some 700 times a second) takes its entry back instead of the guard
    // unwatching and then watching every 4 KiB page of it again, two walks of thousands of pages
    // a writeback. A guest store that faults on a completed fence drops it at once
    // (WaitForFencedWritebacks), and a managed write waits only for one still pending. A released
    // image's range, which the guest is about to reuse, and a host read's lose the watch on completion.
    private const ulong RetainedFenceSerials = 64;
    private const int MaxRetainedFences = 256;

    private static bool RetainsFence(MetalWritebackCause cause) =>
        cause is MetalWritebackCause.ImageOverlap or MetalWritebackCause.BufferBinding or MetalWritebackCause.StorageDescriptor;

    private void PruneFencedWritebacksLocked(ulong completed)
    {
        var excess = _fencedWritebacks.Count - MaxRetainedFences;
        var kept = 0;
        for (var index = 0; index < _fencedWritebacks.Count; index++)
        {
            var entry = _fencedWritebacks[index];
            // Oldest first: the excess goes from the front, completed ones only.
            if (entry.Serial <= completed &&
                (!RetainsFence(entry.Cause) || completed - entry.Serial >= RetainedFenceSerials || excess > 0))
            {
                _fencedPages!.Remove(entry.Address, entry.Size);
                UpdateFenceFilter(entry.Address, entry.Size, -1);
                excess--;
                continue;
            }

            _fencedWritebacks[kept++] = entry;
        }

        _fencedWritebacks.RemoveRange(kept, _fencedWritebacks.Count - kept);
        Volatile.Write(ref _fencedWritebackCount, _fencedWritebacks.Count);
    }

    // Removes the watches of the fenced writebacks sharing a page with the range that are no
    // newer than the serial the store waited for (or gave up on). One recorded while it waited
    // keeps its watch, and the retried store faults again and waits for that one too.
    private void ReleaseFencesOverLocked(ulong address, ulong size, ulong upToSerial)
    {
        var kept = 0;
        for (var index = 0; index < _fencedWritebacks.Count; index++)
        {
            var entry = _fencedWritebacks[index];
            if (entry.Serial <= upToSerial && GuestRangeOverlap.Pages(entry.Address, entry.Size, address, size))
            {
                _fencedPages!.Remove(entry.Address, entry.Size);
                UpdateFenceFilter(entry.Address, entry.Size, -1);
                continue;
            }

            _fencedWritebacks[kept++] = entry;
        }

        _fencedWritebacks.RemoveRange(kept, _fencedWritebacks.Count - kept);
        Volatile.Write(ref _fencedWritebackCount, _fencedWritebacks.Count);
    }

    /// <summary>
    /// A guest store faulted in this range. When a recorded writeback still stores into its
    /// page, waits for that writeback's submission so the store lands after it, then drops the
    /// watch. True when a fence covered the page (the store can be retried). The completion thread
    /// drops the watches of completed writebacks like any other and waits for none
    /// (<see cref="LandsAheadOfFences"/>). Called without the cache lock.
    /// </summary>
    private bool WaitForFencedWritebacks(ulong address, ulong size)
    {
        if (!MayOverlapFence(address, size)) return false;
        var landsAhead = LandsAheadOfFences();
        ulong pending = 0;
        MetalWritebackCause cause = default;
        var covered = false;
        lock (_fenceGate)
        {
            using var fenceHold = MeasureFenceHold();
            var completed = _owner.CompletedSerial;
            foreach (var entry in _fencedWritebacks)
            {
                if (!GuestRangeOverlap.Pages(entry.Address, entry.Size, address, size))
                {
                    continue;
                }

                covered = true;
                if (entry.Serial > completed && entry.Serial > pending)
                {
                    pending = entry.Serial;
                    cause = entry.Cause;
                }
            }

            if (!covered)
            {
                return false;
            }

            if (pending == 0 || landsAhead)
            {
                ReleaseFencesOverLocked(address, size, completed);
                return pending == 0;
            }
        }

        // Kept until the submission completes: dropping the watch earlier lets the retried store land
        // under the writeback. A wait its thread's bound cut short (GuestWriteWait) keeps it too: the page
        // is still watched, so the retried store faults again and waits on. Only a stopping host drops it
        // first (warned in the wait).
        if (WaitForFencedSubmission(pending, cause, "A guest store", address, size, GuestWriteKind.GuestStore) ==
            FenceWaitEnd.CutShort)
        {
            return true;
        }

        lock (_fenceGate)
        {
            using var fenceHold = MeasureFenceHold();
            ReleaseFencesOverLocked(address, size, Math.Max(pending, _owner.CompletedSerial));
        }

        return true;
    }

    /// <summary>
    /// A managed write of exactly these bytes, about to land: waits for the newest recorded
    /// writeback still storing into them, which would otherwise complete after the write and
    /// land over it. A managed write never faults, so nothing retries it and no watch is
    /// dropped here; a fence ends when its submission completes. The wait is a faulting
    /// store's (WaitForFencedSubmission): until the submission completes, the worker's a
    /// commit and a wait for the GPU. The completion thread does not wait: a writeback it finds
    /// in flight is an order failure it reports (LandsAheadOfFences). Called without the cache lock.
    /// </summary>
    private void WaitForFencedWritebacksUnder(ulong address, ulong size)
    {
        if (!MayOverlapFence(address, size)) return;
        var landsAhead = LandsAheadOfFences();
        ulong pending = 0;
        MetalWritebackCause cause = default;
        lock (_fenceGate)
        {
            using var fenceHold = MeasureFenceHold();
            var completed = _owner.CompletedSerial;
            foreach (var entry in _fencedWritebacks)
            {
                if (entry.Serial > completed && entry.Serial > pending &&
                    GuestRangeOverlap.Bytes(entry.Address, entry.Size, address, size))
                {
                    pending = entry.Serial;
                    cause = entry.Cause;
                }
            }
        }

        if (pending == 0)
        {
            return;
        }

        if (landsAhead)
        {
            Interlocked.Increment(ref _fenceStoresUnderWritebacks);
            _owner.NoteStoreUnderWriteback(address, size, pending);
            return;
        }

        t_storeWaitedSerial = pending;
        _ = WaitForFencedSubmission(pending, cause, "A managed write", address, size, GuestWriteOrigin.Current);
    }

    // Whether the calling thread writes without waiting for a fenced writeback: the completion thread, which the worker
    // waits for while a submission is still open (MetalRenderHost.LandCompletionStores, WaitForCommittedSerial). Waiting for
    // that submission's writeback there would never end.
    //
    // It needs no wait because no writeback over the bytes it writes is in flight when it writes them. That does not
    // follow from the writeback's submission: one recorded after a store can carry pixels from before it, because a
    // release writes back what was rendered long ago. Who makes sure of it, for everything that thread writes:
    //
    // - WRITE_DATA landed at completion, end-of-pipe labels and clocks, GDS stores and atomic adds
    //   (MetalRenderHost.OweCompletionStore): the packet writes back every image over the bytes ahead of the store and
    //   takes their ownership, and no image takes it back before the store has landed (MetalImageCache.CompletionStores.cs).
    //   So a writeback of the bytes was recorded before the store, and has completed with the store's submission, or holds
    //   what was rendered after the store landed.
    // - The labels and copies of a failed submission (MetalRenderHost.WriteReplay): the images were told when the GPU's copy
    //   was recorded, but a writeback recorded since may have read the bytes the failed copy never wrote. Nothing orders
    //   that one; it is reported.
    // - A finished flip's display-buffer labels (VideoOutExports): in blocks the emulator allocated for them, which hold no
    //   image.
    // - The probes that publish early on purpose (SHARPEMU_METAL_V2_EARLY_LABEL_PROBE, SHARPEMU_FRAME_OVERLAP_PROBE) keep no
    //   order; reported.
    //
    // A managed write that still finds a writeback of its exact bytes in flight is an order failure: counted
    // (wb_fence_stores_under_total), and the first per host is an error line (WaitForFencedWritebacksUnder).
    private bool LandsAheadOfFences()
    {
        if (!_owner.IsCompletionThread)
        {
            return false;
        }

        Interlocked.Increment(ref _fenceCompletionWrites);
        return true;
    }

    // How a wait for a fenced writeback ended: with the writeback in guest memory, because the host stops, or at the
    // waiting thread's bound (GuestWriteWait), whose write is announced again before it lands.
    private enum FenceWaitEnd
    {
        Landed,
        HostStopping,
        CutShort,
    }

    /// <summary>
    /// Blocks until the submission carrying a fenced writeback has completed, so the CPU write
    /// that waits lands after the writeback rather than under it. Off the worker: asks for the
    /// commit and waits, past <see cref="WritebackFenceTimeoutMilliseconds"/> too (reported once
    /// as a stall). On the worker: commits and waits for the GPU. Ends first only when the host is
    /// stopping (warned as a write that did not wait) or at the thread's bound (GuestWriteWait).
    /// </summary>
    /// <remarks>
    /// What completes the serial is the worker's commit and then the GPU, which needs no CPU thread;
    /// a failed command buffer counts as completed. The commit is asked for through the relay
    /// (MetalRenderHost.RequestCommitThrough), which the worker takes between packets and while it waits
    /// for a compile. So a thread the worker waits for must never wait here: the worker itself commits
    /// instead, the completion thread does not wait (<see cref="LandsAheadOfFences"/>), and the GPU process's
    /// call threads, which a worker parked in a bracket needs to end it, wait under a bound. The caller holds
    /// neither the cache lock nor the fence gate. A stop ends every completion wait (CancelWaits, the worker's
    /// stop, the teardown deadline), which <see cref="IMetalImageCacheOwner.CompletionWaitsEnded"/> reports, as
    /// do shutdown and the cache's stop.
    /// </remarks>
    private FenceWaitEnd WaitForFencedSubmission(ulong serial, MetalWritebackCause cause, string writer, ulong address,
        ulong size, GuestWriteKind kind)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var onWorker = _owner.IsWorkerThread;
        var end = onWorker
            ? _owner.WaitForGpu() ? FenceWaitEnd.Landed : FenceWaitEnd.HostStopping
            : WaitOffWorkerUntilCompleted(serial, cause, writer, address, size, kind, started);
        var waited = System.Diagnostics.Stopwatch.GetTimestamp() - started;
        Interlocked.Add(ref _fenceWaitTicks, waited);
        Interlocked.Increment(ref _fenceWaits);
        if (end == FenceWaitEnd.HostStopping)
        {
            Interlocked.Increment(ref _fenceTimeouts);
            if (Interlocked.Increment(ref _fenceTimeoutReports) <= MaxFenceTimeoutReports)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] {writer} into a recorded writeback did not wait for it: " +
                    FenceWaitDetails(serial, cause, address, size, kind, waited) +
                    $" worker={onWorker} stopping=True. The writeback may land over it.");
            }
        }

        return end;
    }

    private FenceWaitEnd WaitOffWorkerUntilCompleted(ulong serial, MetalWritebackCause cause, string writer, ulong address, ulong size,
        GuestWriteKind kind, long started)
    {
        var reportMilliseconds = Math.Max(1, WritebackFenceTimeoutMilliseconds);
        var stalled = false;
        while (true)
        {
            var attempt = System.Diagnostics.Stopwatch.GetTimestamp();
            var waitMilliseconds = GuestWriteWait.Limit(reportMilliseconds);
            if (_owner.WaitForSubmissionOffWorker(serial, waitMilliseconds))
            {
                break;
            }

            if (_owner.CompletedSerial >= serial)
            {
                break;
            }

            if (FenceWaitMustEnd())
            {
                return FenceWaitEnd.HostStopping;
            }

            // Not when the thread's bound, rather than the report interval, ended the attempt.
            if (!stalled && waitMilliseconds == reportMilliseconds)
            {
                stalled = true;
                Interlocked.Increment(ref _fenceStalls);
                if (Interlocked.Increment(ref _fenceStallReports) <= MaxFenceTimeoutReports)
                {
                    Console.Error.WriteLine(
                        $"[METAL-V2][WARN] {writer} into a recorded writeback is still waiting for it: " +
                        FenceWaitDetails(serial, cause, address, size, kind, System.Diagnostics.Stopwatch.GetTimestamp() - started) +
                        ". The GPU is behind; the write lands once the writeback has.");
                }
            }

            if (GuestWriteWait.EndsNow())
            {
                NoteFenceStall(stalled, started);
                return FenceWaitEnd.CutShort;
            }

            // A wait that returned at once without the serial (an owner that cannot block) must not spin.
            if ((System.Diagnostics.Stopwatch.GetTimestamp() - attempt) * 1000 < System.Diagnostics.Stopwatch.Frequency)
            {
                Thread.Sleep(1);
            }
        }

        NoteFenceStall(stalled, started);
        return FenceWaitEnd.Landed;
    }

    private void NoteFenceStall(bool stalled, long started)
    {
        if (!stalled)
        {
            return;
        }

        var total = System.Diagnostics.Stopwatch.GetTimestamp() - started;
        long seen;
        while ((seen = Interlocked.Read(ref _fenceStallMaxTicks)) < total &&
            Interlocked.CompareExchange(ref _fenceStallMaxTicks, total, seen) != seen)
        {
        }
    }

    // The host is stopping: no completion is coming, or nobody is left to wait for it.
    private bool FenceWaitMustEnd() =>
        _watchingStopped || HostSessionControl.IsShutdownRequested || _owner.CompletionWaitsEnded || _owner.IsWorkerThread;

    private string FenceWaitDetails(ulong serial, MetalWritebackCause cause, ulong address, ulong size, GuestWriteKind kind,
        long waitedTicks) =>
        $"address=0x{address:X16} size=0x{size:X} kind={GuestWriteOrigin.Name(kind)} {GuestWriteOrigin.DescribeThread()} " +
        $"serial={serial} completed={_owner.CompletedSerial} cause={cause} " +
        $"waited_ms={waitedTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1} " +
        $"report_ms={WritebackFenceTimeoutMilliseconds}";

    // Shutdown: the page guard refuses to be freed with a watch outstanding.
    private void ReleaseAllFencedWritebacks()
    {
        lock (_fenceGate)
        {
            using var fenceHold = MeasureFenceHold();
            _fencedPages?.Clear();
            _fencedWritebacks.Clear();
            Volatile.Write(ref _fencedWritebackCount, 0);
            if (_fencePageCounts is { } counts) Array.Clear(counts);
        }
    }
}
