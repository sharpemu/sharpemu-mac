// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The device's allocation split by the classes that hold it (the PERF line's gpu_mem field).
/// Device is MTLDevice.currentAllocatedSize: every buffer, texture and heap of the process at
/// its full length, including the no-copy windows and views over guest memory, which is why a
/// title's backing shows up there before it draws anything. Windows includes the retired ones;
/// untracked is what no class names (driver-internal allocations, presenter and overlay
/// textures, fixed tables): a growth there is a class this field is missing.
/// </summary>
internal readonly record struct MetalGpuMemoryAccount(
    ulong Device,
    ulong WorkingSet,
    ulong Windows,
    ulong WindowsRetired,
    ulong Views,
    ulong ViewsRetired,
    ulong Images,
    ulong Staging,
    ulong StagedRanges,
    ulong Rings,
    ulong Meshlets,
    ulong SingleCopy)
{
    public ulong Counted => Windows + Views + ViewsRetired + Images + Staging + StagedRanges + Rings + Meshlets + SingleCopy;

    public long Untracked => (long)Device - (long)Counted;

    public override string ToString()
    {
        const ulong Mb = 1024 * 1024;
        return string.Create(CultureInfo.InvariantCulture,
            $"gpu_mem=[device_mb={Device / Mb} working_set_mb={WorkingSet / Mb} windows_mb={Windows / Mb} " +
            $"windows_retired_mb={WindowsRetired / Mb} views_mb={Views / Mb} views_retired_mb={ViewsRetired / Mb} " +
            $"images_mb={Images / Mb} staging_mb={Staging / Mb} staged_ranges_mb={StagedRanges / Mb} ring_mb={Rings / Mb} " +
            $"meshlet_mb={Meshlets / Mb} " +
            $"single_copy_mb={SingleCopy / Mb} counted_mb={Counted / Mb} untracked_mb={Untracked / (long)Mb}]");
    }
}

// Memory whose release waits for a submission to complete, bounded; and what the host does
// when a submission fails, out of memory above all.
//
// A window or guest view a re-cut replaced is kept until the submission that replaced it
// completes. While the GPU keeps up that is a frame or two. Once it falls behind - Astro Bot's
// GPU ran one to three seconds per command buffer after a first out-of-memory failure - every
// re-cut keeps another buffer of up to a GiB, the device's allocation passes the machine's
// memory, the GPU pages, and it falls further behind. Before opening a command buffer the
// worker now waits for the oldest submission holding them whenever they pass a budget, so the
// GPU's lag costs time instead of memory. SHARPEMU_METAL_V2_INFLIGHT_MB sets the budget in MiB
// (0 turns the bound off); by default it is an eighth of the device's recommended working set
// on unified memory and a quarter otherwise.
internal sealed partial class MetalRenderHost
{
    private const ulong MinimumDeferredBudgetBytes = 256UL * 1024 * 1024;
    private const int PollModeBoundWaitMilliseconds = 2000;

    private static readonly long DeferredBudgetSettingMb =
        long.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_INFLIGHT_MB"), NumberStyles.Integer,
            CultureInfo.InvariantCulture, out var megabytes) && megabytes >= 0
            ? megabytes
            : -1;

    private static readonly nint SelHasUnifiedMemory = MetalNative.Selector("hasUnifiedMemory");

    private ulong? _deferredBudgetBytes;
    private long _deferredBoundWaits;
    private long _deferredBoundWaitTicks;
    private long _deferredBoundPeakBytes;
    private long _outOfMemoryFailures;
    private long _outOfMemoryReleasedBytes;
    private int _submissionFailureReports;
    private readonly HashSet<long> _reportedFailureCodes = [];

    /// <summary>
    /// Test seam: called with each serial as its command buffer is committed; non-zero makes the
    /// host treat the buffer as one the GPU discarded: it is not committed and signals nothing,
    /// and its serial waits for its outcome as a committed one waits for its handler. The test
    /// stands in for the handler: it calls <see cref="MetalCompletionQueue.RecordFinished"/>
    /// for the serial, from any thread, when it chooses.
    /// </summary>
    internal Func<ulong, long>? SubmissionFailureInjection { get; set; }

    /// <summary>Test seam: runs on the worker after it took the recorded failures and before it settles the labels.</summary>
    internal Action? AfterFailuresTaken { get; set; }

    /// <summary>The budget for memory held by submissions not yet completed; zero when the bound is off.</summary>
    internal ulong DeferredMemoryBudgetBytes
    {
        get => _deferredBudgetBytes ??= ComputeDeferredBudget();
        set => _deferredBudgetBytes = value;
    }

    /// <summary>Times the worker waited for a submission to bring the held memory under the budget, since startup.</summary>
    internal long DeferredBoundWaits => Interlocked.Read(ref _deferredBoundWaits);

    /// <summary>Submissions that failed out of GPU memory, since startup.</summary>
    internal long OutOfMemoryFailures => Interlocked.Read(ref _outOfMemoryFailures);

    /// <summary>Device bytes the recovery after out-of-memory failures released, since startup.</summary>
    internal long OutOfMemoryReleasedBytes => Interlocked.Read(ref _outOfMemoryReleasedBytes);

    /// <summary>Label stores the host wrote because the submission carrying them failed, since startup.</summary>
    internal long ReplayedLabels => Interlocked.Read(ref _replayedLabels);

    private ulong ComputeDeferredBudget()
    {
        if (DeferredBudgetSettingMb >= 0)
        {
            return (ulong)DeferredBudgetSettingMb * 1024 * 1024;
        }

        var workingSet = _device == 0 ? 0UL : MetalV2Native.SendValue64(_device, SelRecommendedMaxWorkingSetSize);
        var unified = _device != 0 && MetalNative.SendBool(_device, SelHasUnifiedMemory);
        return Math.Max(MinimumDeferredBudgetBytes, workingSet / (unified ? 8UL : 4UL));
    }

    /// <summary>The device's allocation and the classes that hold it, now.</summary>
    internal MetalGpuMemoryAccount TakeGpuMemoryAccount()
    {
        var device = _device == 0 ? 0UL : MetalV2Native.SendValue64(_device, SelDeviceCurrentAllocatedSize);
        var workingSet = _device == 0 ? 0UL : MetalV2Native.SendValue64(_device, SelRecommendedMaxWorkingSetSize);
        var windows = _guestMemory.WindowCounts;
        var retiredWindows = _guestMemory.RetiredWindowCounts;
        var views = _guestMemory.GuestViewCounts;
        var retiredViews = _guestMemory.RetiredViewCounts;
        return new MetalGpuMemoryAccount(
            device,
            workingSet,
            windows.MappedBytes,
            retiredWindows.Bytes,
            views.Bytes,
            retiredViews.Bytes,
            _imageCache.TotalUsedMemory,
            StagingTiler?.Staging.TotalBytes ?? 0,
            _stagedRanges?.CacheBytes ?? 0,
            _guestMemory.RingBytes,
            _meshletCache?.HeldBytes ?? 0,
            _singleCopy?.RetilePoolBytes ?? 0);
    }

    // The PERF line's view: the account, then the bound and the failures in the window.
    private string DescribeGpuMemoryWindow()
    {
        var frequency = (double)System.Diagnostics.Stopwatch.Frequency;
        return string.Create(CultureInfo.InvariantCulture,
            $"{TakeGpuMemoryAccount()} inflight_bound=[budget_mb={DeferredMemoryBudgetBytes / (1024 * 1024)} " +
            $"waits={Interlocked.Exchange(ref _deferredBoundWaits, 0)} " +
            $"wait_ms={Interlocked.Exchange(ref _deferredBoundWaitTicks, 0) * 1000.0 / frequency:F1} " +
            $"peak_mb={Interlocked.Exchange(ref _deferredBoundPeakBytes, 0) / (1024 * 1024)}] " +
            $"oom_failures={Interlocked.Read(ref _outOfMemoryFailures)} " +
            $"oom_released_mb={Interlocked.Read(ref _outOfMemoryReleasedBytes) / (1024 * 1024)} " +
            $"failed_htile_slices={Interlocked.Read(ref _droppedHtileSlices)} " +
            $"label_replays=(written:{ReplayedLabels},refused:{Interlocked.Read(ref _refusedReplays)})");
    }

    /// <summary>Bytes held only until a committed submission completes: replaced windows and dropped views.</summary>
    internal (ulong Bytes, ulong OldestSerial) DeferredReleaseBytes
    {
        get
        {
            var windows = _guestMemory.RetiredWindowCounts;
            var views = _guestMemory.RetiredViewCounts;
            var oldest = windows.OldestSerial == 0 ? views.OldestSerial
                : views.OldestSerial == 0 ? windows.OldestSerial
                : Math.Min(windows.OldestSerial, views.OldestSerial);
            return (windows.Bytes + views.Bytes, oldest);
        }
    }

    // Called as a command buffer opens, after the guest memory released what has completed.
    private void BoundDeferredMemory()
    {
        var budget = DeferredMemoryBudgetBytes;
        if (budget == 0)
        {
            return;
        }

        // The running total, without the locks and walks of DeferredReleaseBytes: those are paid
        // only once the budget is passed.
        var total = _guestMemory.RetiredBytes;
        if ((long)total > Interlocked.Read(ref _deferredBoundPeakBytes))
        {
            Interlocked.Exchange(ref _deferredBoundPeakBytes, (long)total);
        }

        if (total <= budget)
        {
            return;
        }

        var (held, oldest) = DeferredReleaseBytes;

        // Only a committed submission can be waited for; the one just opened is not.
        while (held > budget && oldest != 0 && oldest <= _previousSerial)
        {
            if (Interlocked.Read(ref _deferredBoundWaits) == 0)
            {
                MetalV2Diagnostics.WarnOnce(
                    "inflight-bound",
                    $"Memory held for submissions the GPU has not finished passed its budget; the worker waits for the GPU " +
                    $"before recording more: held_mb={held / (1024 * 1024)} budget_mb={budget / (1024 * 1024)} " +
                    $"oldest={oldest} committed={_previousSerial} completed={CompletedSerial} {TakeGpuMemoryAccount()}. " +
                    "SHARPEMU_METAL_V2_INFLIGHT_MB sets the budget (0 turns the bound off).");
            }

            if (_completions.WaitsCancelled)
            {
                // The worker is stopping: a wait would return at once and release nothing.
                return;
            }

            if (!_completions.WantsCompletionHandler &&
                !_completions.WaitForSignalled(oldest, PollModeBoundWaitMilliseconds))
            {
                // Without the completion handler (SHARPEMU_METAL_V2_POLL_COMPLETIONS=1) nothing
                // resolves a failed submission's serial: if the oldest and everything after it
                // failed, a wait for it would never return. The bound gives up on this opening.
                MetalV2Diagnostics.WarnOnce(
                    "inflight-bound-poll",
                    $"The in-flight bound's wait timed out without the completion handler: oldest={oldest} " +
                    $"completed={CompletedSerial} held_mb={held / (1024 * 1024)}; recording goes on over the budget.");
                return;
            }

            var started = System.Diagnostics.Stopwatch.GetTimestamp();
            WaitForCommittedSerial(oldest, MetalWaitReason.Other);
            Interlocked.Add(ref _deferredBoundWaitTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
            Interlocked.Increment(ref _deferredBoundWaits);
            var (next, nextOldest) = DeferredReleaseBytes;
            if (_completions.WaitsCancelled || (nextOldest == oldest && next >= held))
            {
                // The wait returned without the GPU reaching it (the worker is stopping).
                return;
            }

            (held, oldest) = (next, nextOldest);
        }
    }

    // The failures the completion handler recorded, oldest first: counted, reported, their
    // labels written, and memory released after an out-of-memory one. Then the label stores of
    // every submission whose status is known are settled.
    private void ActOnSubmissionFailures(ulong completed)
    {
        while (_completions.TryTakeFailure(out var failure))
        {
            Interlocked.Increment(ref _failedSubmissions);
            if (failure.StoresLandedFirst != 0)
            {
                NoteFailedSubmissionStore(failure.Serial, 0, 0, failure.StoresLandedFirst);
            }

            NoteDroppedHtileGenerations(failure.Serial, failure.HtileSlicesDropped);

            ulong released = 0;
            if (failure.OutOfMemory)
            {
                Interlocked.Increment(ref _outOfMemoryFailures);
                released = ReleaseAfterOutOfMemory(completed);
                Interlocked.Add(ref _outOfMemoryReleasedBytes, (long)released);
            }

            var reports = ++_submissionFailureReports;
            if (_reportedFailureCodes.Add(failure.ErrorCode))
            {
                // Once per kind of failure, with what the device held: the next tester log names the class that grew.
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] A Metal submission failed; its serial counts as done and the labels it carried are " +
                    $"written by the host: serial={failure.Serial} completed={completed} {failure.Description} " +
                    $"released_mb={released / (1024 * 1024)} {TakeGpuMemoryAccount()} " +
                    $"inflight_budget_mb={DeferredMemoryBudgetBytes / (1024 * 1024)}. Later failures are counted on the PERF line.");
            }
            else if (reports <= 32)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] Another Metal submission failed: serial={failure.Serial} code={failure.ErrorCode} " +
                    $"released_mb={released / (1024 * 1024)}{(EncoderStatusEnabled ? $" {failure.Description}" : string.Empty)}.");
            }
        }

        AfterFailuresTaken?.Invoke();
        if (_completions.WantsCompletionHandler)
        {
            SettleLabelReplaysThrough(completed);
        }
    }

    // After a command buffer ran out of memory: what the GPU is done with goes now, rather than
    // at its trims. Returns the device bytes that went.
    private ulong ReleaseAfterOutOfMemory(ulong completed)
    {
        var before = _device == 0 ? 0UL : MetalV2Native.SendValue64(_device, SelDeviceCurrentAllocatedSize);
        // Replaced windows, dropped views and idle upload rings.
        _guestMemory.NoteCompleted(completed);
        StagingTiler?.Staging.ReleaseIdle(completed);
        // The image budget is re-read from the host now, so images past it are evicted at the
        // next use of the cache instead of at the next scheduled evaluation.
        _imageCache.ReevaluateBudgetNow();
        _queue.ReleaseUnused();
        _hoistQueue.ReleaseUnused();
        // With the encoder ring, the releases and the emptied residency sets that held what was released are records
        // behind work that has not been played: they are made now, not when the ring gets there.
        _encodeRing?.Settle();
        var after = _device == 0 ? 0UL : MetalV2Native.SendValue64(_device, SelDeviceCurrentAllocatedSize);
        return before > after ? before - after : 0;
    }
}
