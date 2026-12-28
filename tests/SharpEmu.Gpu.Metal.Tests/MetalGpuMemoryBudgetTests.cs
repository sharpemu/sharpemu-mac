// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// GPU memory under a GPU that falls behind or fails: memory held for unfinished submissions
/// stays under its budget (the worker waits instead), a submission that fails out of memory
/// still lands its labels and counts as done, and the PERF line's account names what the
/// device holds. Device work is behind the exclusive device gate.
/// </summary>
public sealed unsafe partial class MetalGpuMemoryBudgetTests(ITestOutputHelper output)
{
    private const ulong GuestBase = 0x2_0000_0000;
    private const ulong Granule = MetalGuestMemory.DefaultGranuleBytes;
    private const ulong BackingSize = 3 * Granule;
    private const ulong Label = GuestBase + 0x1000;
    private const ulong Mb = 1024 * 1024;

    private static readonly nint SelNewSharedEvent = MetalNative.Selector("newSharedEvent");
    private static readonly nint SelSetSignaledValue = MetalNative.Selector("setSignaledValue:");
    private static readonly nint SelRelease = MetalNative.Selector("release");

    // Each submission resolves a range across one granule edge, the other edge each time, so the
    // next one re-cuts the windows and retires what the last one used: 64-96 MiB a submission.
    // The GPU is held behind a gate, so none of it may be released until the gate opens.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MemoryHeldForUnfinishedSubmissionsStaysUnderTheBudget(bool bounded)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        // Under one re-cut's worth (64-96 MiB): the second re-cut already waits.
        const ulong budget = 32 * Mb;
        host.DeferredMemoryBudgetBytes = bounded ? budget : 0;
        var gate = rig.HoldQueue();
        var opened = Stopwatch.StartNew();
        using var release = new Timer(_ => MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1), null, 500, Timeout.Infinite);
        ulong heldPeak = 0;
        long firstBlockedMs = -1;
        for (var step = 0; step < 10; step++)
        {
            var before = opened.ElapsedMilliseconds;
            Assert.True(host.IsRecording);
            if (firstBlockedMs < 0 && opened.ElapsedMilliseconds - before > 200)
            {
                firstBlockedMs = opened.ElapsedMilliseconds;
            }

            heldPeak = Math.Max(heldPeak, host.DeferredReleaseBytes.Bytes);
            // The running total the bound reads without locks is the same sum the walk makes.
            Assert.Equal(host.DeferredReleaseBytes.Bytes, host.GuestMemory.RetiredBytes);
            var edge = GuestBase + ((ulong)(step % 2) + 1) * Granule;
            var memory = host.GuestMemory;
            Assert.True(memory.Resolve(edge - 0x8000, 0x8000).IsValid);
            Assert.True(memory.Resolve(edge, 0x8000).IsValid);
            Assert.True(memory.Resolve(edge - 0x8000, 0x10000).IsValid);
            host.FlushCommandBuffer();
        }

        output.WriteLine($"bounded={bounded} held_peak_mb={heldPeak / Mb} waits={host.DeferredBoundWaits} " +
            $"first_blocked_ms={firstBlockedMs} {host.TakeGpuMemoryAccount()}");
        host.FlushAndWaitForGpu();
        if (bounded)
        {
            // One submission's own re-cut can be over the budget: it waits for nobody.
            Assert.True(heldPeak <= budget + 3 * Granule, $"held {heldPeak / Mb} MiB against {budget / Mb} MiB");
            Assert.True(host.DeferredBoundWaits > 0);
            // The worker waited for the gated GPU rather than going on recording.
            Assert.True(firstBlockedMs >= 400, $"first blocked at {firstBlockedMs} ms");
        }
        else
        {
            Assert.True(heldPeak > budget, $"held {heldPeak / Mb} MiB");
            Assert.Equal(0L, host.DeferredBoundWaits);
            Assert.Equal(-1L, firstBlockedMs);
        }

        // Everything the GPU finished goes at the next submission.
        Assert.True(host.IsRecording);
        Assert.Equal(0UL, host.DeferredReleaseBytes.Bytes);
        Assert.Equal(0UL, host.GuestMemory.RetiredBytes);
    }

    // A command buffer the GPU discards (out of memory) never signals its serial and copies none
    // of its labels. It is the newest one here, so nothing signals past it either: the host's
    // wait for it used to never return, and its label never landed.
    [Fact]
    public void AnOutOfMemorySubmissionLandsItsLabelsAndTheHostKeepsGoing()
    {
        if (!RequireDevice()) return;
        var rig = new Rig(Device.Value);
        var host = rig.Host;
        ulong failed = 0;
        var inject = true;
        host.SubmissionFailureInjection = serial =>
        {
            if (!inject) return 0;
            inject = false;
            failed = serial;
            return MetalCompletionQueue.OutOfMemoryErrorCode;
        };

        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, 0x1234));
        var wait = Task.Run(host.FlushAndWaitForGpu);
        // Nothing signals the discarded buffer; its handler, which the test stands in for, says it failed.
        Assert.False(wait.Wait(100), "The wait returned before the failed submission's handler ran.");
        Assert.NotEqual(0UL, failed);
        host.Completions.RecordFinished(failed, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory");
        Assert.True(wait.Wait(5000), "The wait for a failed submission did not return.");
        WaitForCompletions(host);
        // The worker acts on the recorded failure at its next step.
        host.PollGpuCompletions();
        Assert.NotEqual(0UL, failed);
        Assert.True(host.CompletedSerial >= failed);
        Assert.Equal(1L, host.OutOfMemoryFailures);
        Assert.Equal(1L, host.Completions.FailedSubmissions);
        Assert.True(host.ReplayedLabels >= 1, "The failed submission's label was not written by the host.");
        Assert.Equal(0x1234UL, rig.Backing.Read64(Label));

        // Later submissions run on the GPU as before.
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, 0x5678));
        host.FlushAndWaitForGpu();
        WaitForCompletions(host);
        Assert.Equal(0x5678UL, rig.Backing.Read64(Label));
        Assert.Equal(1L, host.OutOfMemoryFailures);
        Assert.True(host.IsRecording);
        Assert.Equal(0UL, host.DeferredReleaseBytes.Bytes);

        var disposed = Stopwatch.StartNew();
        rig.Dispose();
        Assert.True(disposed.ElapsedMilliseconds < 2000, $"dispose took {disposed.ElapsedMilliseconds} ms");
    }

    // The handler for a failed submission can run while the worker settles labels: after it
    // took the recorded failures, before it read whether the serial still waits for its handler.
    // The serial then was neither waiting nor known to have failed, and its label was dropped as
    // if the GPU had written it. A later submission has signalled past it here, as in the tester's
    // log (serial=128990 completed=129053), so only the handler's outcome holds the label back.
    [Fact]
    public void AFailureRecordedWhileTheWorkerSettlesLabelsStillLandsItsLabel()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var failed = InjectOneFailure(host);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, 0x1234));
        host.FlushCommandBuffer();
        Assert.NotEqual(0UL, failed.Value);
        var recorded = false;
        host.AfterFailuresTaken = () =>
        {
            // The handler runs exactly between the two, once a later submission signalled past it.
            if (recorded || host.Completions.CompletedHint < failed.Value) return;
            recorded = true;
            host.Completions.RecordFinished(failed.Value, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory");
        };

        // A later submission with work of its own: an empty flush would wait for the failed one.
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label + 0x100, 0x5678));
        host.FlushAndWaitForGpu();
        for (var poll = 0; poll < 4 && !recorded; poll++) host.PollGpuCompletions();
        Assert.True(recorded, "The seam never ran with the failed serial passed.");
        for (var poll = 0; poll < 4; poll++) host.PollGpuCompletions();
        Assert.Equal(0x1234UL, rig.Backing.Read64(Label));
        Assert.Equal(1L, host.ReplayedLabels);
        Assert.Equal(0, host.Completions.TrackedCount);
    }

    // A failure whose handler runs after the worker went idle (the in-flight ring empty, every
    // committed serial notified): the idle worker used to return before looking at failures, so a
    // guest waiting on the failed submission's label, which then never submits again, hung.
    [Fact]
    public void AFailureArrivingWhileTheWorkerIsIdleIsActedOn()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var failed = InjectOneFailure(host);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, 0x1234));
        host.FlushCommandBuffer();
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label + 0x100, 0x5678));
        host.FlushAndWaitForGpu();
        for (var poll = 0; poll < 4; poll++) host.PollGpuCompletions();
        Assert.Equal(0UL, rig.Backing.Read64(Label));

        Task.Run(() => host.Completions.RecordFinished(failed.Value, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
        host.PollGpuCompletions();
        Assert.Equal(0x1234UL, rig.Backing.Read64(Label));
        Assert.Equal(1L, host.OutOfMemoryFailures);
    }

    // A failure in the middle of the in-flight ring, as in the tester's log: submissions before
    // it hold replaced windows, the ones after it run and signal past it, and its handler runs
    // only then. The host lands its label, keeps the later one the GPU wrote, and the recovery
    // releases what the finished submissions held: the retired windows go at the failure, not
    // at the next submission's trim.
    [Fact]
    public void AnOutOfMemoryFailureMidRingLandsItsLabelAndReleasesWhatTheGpuFinished()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.DeferredMemoryBudgetBytes = 0;
        var gate = rig.HoldQueue();
        Recut(host, 3);
        var memory = host.GuestMemory;
        var retiredBefore = memory.RetiredWindowCounts;
        Assert.True(retiredBefore.Count > 0);
        var failed = InjectOneFailure(host);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, 0x1234));
        host.FlushCommandBuffer();
        const ulong Later = Label + 0x100;
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Later, 0x5678));
        host.FlushCommandBuffer();
        var newest = host.SubmissionSerial - 1;
        Assert.True(newest > failed.Value && failed.Value > retiredBefore.OldestSerial);

        MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
        Assert.True(host.Completions.WaitForSignalled(newest, 5000), "The later submissions did not signal past the failed one.");
        // Nothing has released the finished submissions' windows yet: no host wait, no new submission.
        Assert.Equal(retiredBefore.Count, memory.RetiredWindowCounts.Count);
        Task.Run(() => host.Completions.RecordFinished(failed.Value, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
        host.PollGpuCompletions();
        output.WriteLine($"failed={failed.Value} newest={newest} retired_before={retiredBefore} " +
            $"retired_after={memory.RetiredWindowCounts} released_mb={host.OutOfMemoryReleasedBytes / (long)Mb}");
        Assert.Equal(1L, host.OutOfMemoryFailures);
        Assert.Equal(0, memory.RetiredWindowCounts.Count);
        Assert.Equal(0, memory.RetiredViewCounts.Count);
        Assert.True(host.OutOfMemoryReleasedBytes > 0, "The recovery released nothing.");
        Assert.Equal(0x1234UL, rig.Backing.Read64(Label));
        Assert.Equal(0x5678UL, rig.Backing.Read64(Later));
        Assert.Equal(1L, host.ReplayedLabels);
    }

    // The first commit from now on is discarded; the test records its outcome itself.
    // A failed submission S2 that owes no store carries a GPU-timed end-of-pipe label: a GPU copy the GPU discarded, so the
    // host replays its staged bytes. The earlier submission S1 is still running its completion work (held by the test).
    // The replay is written once, by S2's own label completion on the completion thread: after S1's work ends, not while
    // it runs (the worker's step after the failure, which takes it and runs the recovery, writes nothing then), and
    // before any later worker step.
    [Fact]
    public void AFailedSubmissionsReplayedLabelIsWrittenOnceByItsCompletionAfterTheEarlierSerialsWork()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var queue = host.Completions;
        const ulong Earlier = Label + 0x200;
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Earlier, 0x1111));
        host.FlushCommandBuffer();
        var earlier = host.SubmissionSerial - 1;
        using var earlierRunning = new ManualResetEventSlim();
        using var releaseEarlier = new ManualResetEventSlim();
        var labelAtEndOfEarlierWork = ulong.MaxValue;
        queue.Enqueue(earlier, () =>
        {
            earlierRunning.Set();
            releaseEarlier.Wait(10_000);
            labelAtEndOfEarlierWork = rig.Backing.Read64(Label);
        });
        ulong whileEarlierRuns, afterFailedWork;
        long replayedWhileEarlierRuns, replayedAfterFailedWork;
        StrongBox<ulong> failed;
        try
        {
            Assert.True(earlierRunning.Wait(5000), "S1's completion work did not start");
            failed = InjectOneFailure(host);
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, 0x1234));
            host.FlushCommandBuffer();
            host.SubmissionFailureInjection = null;
            Assert.True(failed.Value > earlier, $"failed={failed.Value} earlier={earlier}");
            Task.Run(() => queue.RecordFinished(failed.Value, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
            // The worker's step the failure wakes (FailureRecorded): it takes the failure and settles what it may.
            host.PollGpuCompletions();
            whileEarlierRuns = rig.Backing.Read64(Label);
            replayedWhileEarlierRuns = host.ReplayedLabels;
            releaseEarlier.Set();
            Assert.True(Task.Run(() => queue.WaitFor(failed.Value)).Wait(10_000), "the failed submission's completion work did not run");
            // No worker step between: only the completion thread can have written the replay.
            afterFailedWork = rig.Backing.Read64(Label);
            replayedAfterFailedWork = host.ReplayedLabels;
        }
        finally
        {
            releaseEarlier.Set();
            host.SubmissionFailureInjection = null;
        }

        host.FlushAndWaitForGpu();
        for (var poll = 0; poll < 3; poll++) host.PollGpuCompletions();
        output.WriteLine(
            $"earlier={earlier} failed={failed.Value} whileEarlierRuns=0x{whileEarlierRuns:X} atEndOfEarlierWork=0x{labelAtEndOfEarlierWork:X} " +
            $"afterFailedWork=0x{afterFailedWork:X} replayed: whileEarlierRuns={replayedWhileEarlierRuns} " +
            $"afterFailedWork={replayedAfterFailedWork} total={host.ReplayedLabels}");
        Assert.True(whileEarlierRuns == 0 && replayedWhileEarlierRuns == 0,
            $"the failed submission's label was written while S1's completion work still ran: 0x{whileEarlierRuns:X}");
        Assert.True(labelAtEndOfEarlierWork == 0, $"the label was written before S1's completion work ended: 0x{labelAtEndOfEarlierWork:X}");
        Assert.True(afterFailedWork == 0x1234, $"the failed submission's own completion work did not write its label: 0x{afterFailedWork:X}");
        Assert.Equal(1L, replayedAfterFailedWork);
        Assert.Equal(1L, host.ReplayedLabels);
        Assert.Equal(0x1234UL, rig.Backing.Read64(Label));
        Assert.Equal(0x1111UL, rig.Backing.Read64(Earlier));
        Assert.Equal(1L, host.OutOfMemoryFailures);
    }

    private static StrongBox<ulong> InjectOneFailure(MetalRenderHost host)
    {
        var failed = new StrongBox<ulong>();
        host.SubmissionFailureInjection = serial =>
        {
            if (failed.Value != 0) return 0;
            failed.Value = serial;
            return MetalCompletionQueue.OutOfMemoryErrorCode;
        };
        return failed;
    }

    // The presenter cancels the waits while it joins the worker: a worker inside a wait for a
    // serial nothing signals returns at once instead of outliving the join.
    [Fact]
    public void ACancelledWaitReturnsAtOnceAndWaitsBlockAgainAfterResume()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var completions = rig.Host.Completions;
        var target = completions.SignaledValue + 1000;
        var wait = Task.Run(() => completions.WaitFor(target));
        Assert.False(wait.Wait(100));
        completions.CancelWaits();
        Assert.True(wait.Wait(1000), "A cancelled wait did not return.");
        completions.ResumeWaits();
        Assert.False(completions.WaitForSignalled(target, 50));
    }

    // The stop is asked for from two threads: the window closing and the guest's last submit. The
    // one that found no worker left cancelled and resumed at once, and its resume made the
    // worker's waits block again under the other one's join. Each cancel now needs its own resume.
    [Fact]
    public void WaitsStayCancelledUntilEveryCancelHasResumed()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var completions = rig.Host.Completions;
        var target = completions.SignaledValue + 1000;
        completions.CancelWaits();
        completions.CancelWaits();
        completions.ResumeWaits();
        Assert.True(completions.WaitsCancelled);
        var wait = Task.Run(() => completions.WaitFor(target));
        Assert.True(wait.Wait(1000), "A wait blocked while one of two cancellations was still in force.");
        completions.ResumeWaits();
        Assert.False(completions.WaitsCancelled);
        Assert.False(completions.WaitForSignalled(target, 50));
        Assert.Throws<InvalidOperationException>(completions.ResumeWaits);
        Assert.False(completions.WaitsCancelled);
    }

    // The image cache's shutdown flushes write-backs that wait for the GPU inside the teardown's
    // deadline. When the deadline ran out in them the cache released its images all the same, and
    // the line saying nothing was freed came after. It asks the host first now.
    [Fact]
    public void TheImageCacheKeepsItsImagesWhenTheGpuDidNotFinishItsWriteBacks()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var cache = rig.Host.ImageCache;
        Assert.False(cache.Shutdown(static () => false));
        Assert.False(cache.IsDisposed);
        Assert.True(cache.Shutdown(static () => true));
        Assert.True(cache.IsDisposed);
    }

    // The presenter cancels the worker's waits while it joins it, and the worker's teardown runs
    // inside that join. The teardown used to find its wait cancelled too: it returned at once,
    // released every retired window, view and idle-looking ring up to the newest serial and shut
    // the image cache down while the GPU had finished nothing. It waits for the GPU for real now.
    [Fact]
    public void TheWorkersTeardownWaitsForTheGpuEvenWithItsWaitsCancelled()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.DeferredMemoryBudgetBytes = 0;
        var gate = rig.HoldQueue();
        Recut(host, 6);
        var memory = host.GuestMemory;
        var releasedBefore = memory.WindowCounts.Released;
        var heldBefore = host.DeferredReleaseBytes.Bytes;
        var ringsBefore = memory.RingBytes;
        Assert.True(heldBefore > 0);
        host.Completions.CancelWaits();
        try
        {
            var drain = Task.Run(() => host.DrainForShutdown(10_000));
            Assert.False(drain.Wait(400), "The teardown returned while the GPU was held behind the gate.");
            output.WriteLine($"held: completed={host.Completions.CompletedHint} released={memory.WindowCounts.Released} " +
                $"held_mb={host.DeferredReleaseBytes.Bytes / Mb} ring_mb={memory.RingBytes / Mb}");
            Assert.Equal(releasedBefore, memory.WindowCounts.Released);
            Assert.Equal(heldBefore, host.DeferredReleaseBytes.Bytes);
            Assert.Equal(ringsBefore, memory.RingBytes);

            MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
            Assert.True(drain.Wait(10_000), "The teardown did not return once the GPU finished.");
            Assert.True(drain.Result);
            Assert.Equal(0UL, host.DeferredReleaseBytes.Bytes);
            Assert.True(memory.WindowCounts.Released > releasedBefore);
        }
        finally
        {
            host.Completions.ResumeWaits();
        }
    }

    // The bound waits for the oldest submission holding memory. A cancelled wait returns before
    // the GPU got there; it used to mark the asked serial completed anyway, so every round of the
    // bound released the oldest submission's windows and the loop ran until it had released
    // everything it held, with the GPU having finished nothing.
    [Fact]
    public void ACancelledBoundWaitReleasesNothingTheGpuHasNotFinished()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.DeferredMemoryBudgetBytes = 32 * Mb;
        var gate = rig.HoldQueue();
        Assert.True(host.IsRecording);
        var memory = host.GuestMemory;
        var releasedBefore = memory.WindowCounts.Released;
        // The recording blocks in the bound at its second re-cut; the cancel lets it go.
        var recording = Task.Run(() => Recut(host, 6));
        Assert.False(recording.Wait(300), "The bound did not wait for the held GPU.");
        host.Completions.CancelWaits();
        try
        {
            Assert.True(recording.Wait(2000), "The recording did not leave the bound once its waits were cancelled.");
            output.WriteLine($"completed={host.Completions.CompletedHint} released={memory.WindowCounts.Released - releasedBefore} " +
                $"held_mb={host.DeferredReleaseBytes.Bytes / Mb} waits={host.DeferredBoundWaits}");
            Assert.Equal(releasedBefore, memory.WindowCounts.Released);
            Assert.True(host.DeferredReleaseBytes.Bytes > 32 * Mb);
        }
        finally
        {
            host.Completions.ResumeWaits();
            MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
        }

        host.FlushAndWaitForGpu();
        Assert.True(memory.WindowCounts.Released > releasedBefore);
    }

    // A GPU that never finishes: the teardown gives up after its bound, says so, and leaves what
    // the GPU may still use alive instead of freeing it under it.
    [Fact]
    public void ATeardownTheGpuNeverFinishesLeaksInsteadOfFreeing()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.DeferredMemoryBudgetBytes = 0;
        _ = rig.HoldQueue();
        Recut(host, 4);
        var memory = host.GuestMemory;
        var releasedBefore = memory.WindowCounts.Released;
        var heldBefore = host.DeferredReleaseBytes.Bytes;
        Assert.True(heldBefore > 0);
        host.Completions.CancelWaits();
        try
        {
            var timer = Stopwatch.StartNew();
            Assert.False(host.DrainForShutdown(300));
            Assert.True(timer.ElapsedMilliseconds is >= 250 and < 3000, $"teardown took {timer.ElapsedMilliseconds} ms");
            Assert.Equal(releasedBefore, memory.WindowCounts.Released);
            Assert.Equal(heldBefore, host.DeferredReleaseBytes.Bytes);
            Assert.False(host.ImageCache.IsDisposed);
        }
        finally
        {
            host.Completions.ResumeWaits();
        }
    }

    // The image cache's shutdown write-backs record into a fresh buffer, and a write-back's transfer
    // commits it once it is over the staging budget (CommitIfTransientOverBudget) without waiting
    // for it. The teardown then read the event at once, found it one serial short of that commit
    // and reported a GPU that "did not finish within 5000 ms" (no wait at all), leaking the cache:
    // Demon's Souls at its character creation, committed=66048 completed=66047 pending=0. The
    // teardown commits and waits for what the write-backs left now, so only a GPU that really
    // does not finish within the deadline is reported and leaks.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheTeardownWaitsForTheBufferTheShutdownWriteBacksCommitted(bool gpuFinishes)
    {
        if (!RequireDevice()) return;
        const ulong budget = Mb;
        using var rig = new MetalPassRig(Device.Value, Mb);
        var host = rig.Host;
        host.TransientCommitBytes = budget;
        var target = rig.MakeTarget(MetalPassRig.GuestBase, GpuFormat.R8G8B8A8Unorm, 64, 64);
        var image = host.ImageCache.GetImage(target.State.Image);
        Assert.NotEqual(0, image.Texture);
        host.FlushAndWaitForGpu();
        image.MarkGpuModified();
        _ = host.TakeTransientCommits();

        // The first write-back finds the buffer it records into waiting on a gate and already over
        // the staging budget, as a run of large write-backs leaves it: its transfer commits it.
        var gate = MetalNative.Send(Device.Value, SelNewSharedEvent);
        var owner = (IMetalImageCacheOwner)host;
        var armed = true;
        host.ImageCache.RefuseWritebackForTest = writtenBack =>
        {
            if (armed)
            {
                armed = false;
                host.CommandBuffer.WaitForEvent(gate, 1);
                var context = owner.BeginTransfer(MetalTransferCause.Upload);
                _ = host.StagingTiler!.Acquire(context, budget);
            }

            return false;
        };

        using var release = gpuFinishes
            ? new Timer(_ => MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1), null, 400, Timeout.Infinite)
            : null;
        host.Completions.CancelWaits();
        try
        {
            var timer = Stopwatch.StartNew();
            var finished = host.DrainForShutdown(gpuFinishes ? 10_000 : 300);
            var transientCommits = host.TakeTransientCommits();
            output.WriteLine($"finished={finished} ms={timer.ElapsedMilliseconds} committed={host.CommittedSerial} " +
                $"completed={host.CompletedSerial} transient_commits={transientCommits}");
            // The write-back ran, and its transfer committed the gated buffer over the budget.
            Assert.False(armed);
            Assert.Equal(1L, transientCommits);
            Assert.Equal(gpuFinishes, finished);
            Assert.Equal(gpuFinishes, host.ImageCache.IsDisposed);
            // It waited for the gated commit, finished or not, rather than answering at once.
            // And it gave up at the deadline when the GPU never got there.
            Assert.True(timer.ElapsedMilliseconds is >= 250 and < 5000, $"teardown took {timer.ElapsedMilliseconds} ms");
            if (gpuFinishes)
            {
                Assert.True(host.CompletedSerial >= host.CommittedSerial);
            }
            else
            {
                Assert.True(host.CompletedSerial < host.CommittedSerial);
            }
        }
        finally
        {
            // The gate is not released: the timer may still signal it.
            host.Completions.ResumeWaits();
            MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
        }
    }

    // Each submission resolves a range across one granule edge, the other edge each time, so the
    // next one re-cuts the windows and retires what the last one used.
    private static void Recut(MetalRenderHost host, int submissions)
    {
        var memory = host.GuestMemory;
        for (var step = 0; step < submissions; step++)
        {
            Assert.True(host.IsRecording);
            var edge = GuestBase + ((ulong)(step % 2) + 1) * Granule;
            Assert.True(memory.Resolve(edge - 0x8000, 0x8000).IsValid);
            Assert.True(memory.Resolve(edge, 0x8000).IsValid);
            Assert.True(memory.Resolve(edge - 0x8000, 0x10000).IsValid);
            host.FlushCommandBuffer();
        }

        Assert.True(host.IsRecording);
    }

    // The account names every class the host holds: what the device reports and what the
    // classes add up to differ only by the host's fixed tables and driver-internal objects.
    [Fact]
    public void TheAccountAddsUpToTheDevicesAllocation()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        // What earlier tests in this process left with the device, once their finalizers have had their turn: one that ran
        // during this test would be taken for the host's.
        GC.Collect();
        GC.WaitForPendingFinalizers();
        var baseline = SettledUntracked(host);
        Assert.True(host.IsRecording);
        var memory = host.GuestMemory;
        // Windows over every granule, a re-cut leaving retired ones, and ring staging.
        for (var granule = 0UL; granule < 3; granule++)
        {
            Assert.True(memory.Resolve(GuestBase + (granule * Granule) + 0x1000, 0x1000).IsValid);
        }

        var edge = GuestBase + Granule;
        Assert.True(memory.Resolve(edge - 0x8000, 0x10000).IsValid);
        host.FlushCommandBuffer();
        Assert.True(host.IsRecording);
        var account = host.TakeGpuMemoryAccount();
        output.WriteLine(account.ToString());
        output.WriteLine($"windows={memory.WindowCounts} retired={memory.RetiredWindowCounts} layout={memory.WindowLayoutCounts}");
        Assert.True(account.Windows >= 3 * Granule);
        Assert.True(account.WindowsRetired > 0);
        Assert.True(account.Rings > 0);
        // Measured alone: untracked_mb=0 (device 128 = windows 96 + ring 32).
        Assert.True(Math.Abs(account.Untracked - baseline) <= (long)(16 * Mb),
            $"untracked {account.Untracked / (long)Mb} MiB against {baseline / (long)Mb} MiB before");
        host.FlushAndWaitForGpu();
    }

    // The driver takes back what earlier tests released in its own time, a Metal 4 queue's buffers in particular.
    private static long SettledUntracked(MetalRenderHost host)
    {
        var untracked = host.TakeGpuMemoryAccount().Untracked;
        for (var same = 0; same < 10;)
        {
            Thread.Sleep(20);
            var now = host.TakeGpuMemoryAccount().Untracked;
            same = now == untracked ? same + 1 : 0;
            untracked = now;
        }

        return untracked;
    }

    private static void WaitForCompletions(MetalRenderHost host)
    {
        var deadline = Environment.TickCount64 + 10_000;
        while (host.Completions.PendingCount != 0)
        {
            Assert.True(Environment.TickCount64 < deadline, "The completions did not drain.");
            Thread.Sleep(1);
        }
    }

    private sealed class Rig : IDisposable
    {
        private readonly nint _device;
        private readonly MetalQueue _queue;
        private readonly AddressSpace _space = new();
        private readonly PageGuard _pages;
        private readonly List<nint> _gates = [];
        private bool _disposed;

        public Rig(nint device, int maxCommandBuffers = MetalCommandBufferSlots.QueueLimit, bool? metal4 = null)
        {
            _device = device;
            _queue = MetalQueue.Create(device, maxCommandBuffers, metal4);
            _pages = new PageGuard(_space);
            Host = new MetalRenderHost(device, _queue, Backing, Backing, _pages, new MetalGpuWorkerRelay(static () => { }));
        }

        public Backing Backing { get; } = new();

        public MetalRenderHost Host { get; }

        // A command buffer at the head of the host's queue that waits on an event: nothing the
        // host commits after it runs until the event is signalled to one.
        public nint HoldQueue()
        {
            var gate = MetalNative.Send(_device, SelNewSharedEvent);
            var buffer = _queue.NewCommandBuffer();
            buffer.WaitForEvent(gate, 1);
            buffer.Commit();
            _gates.Add(gate);
            return gate;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var gate in _gates)
            {
                MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
            }

            Host.ImageCache.StopWatching();
            Host.Dispose();
            _pages.Dispose();
            Backing.Dispose();
            foreach (var gate in _gates)
            {
                MetalNative.SendVoid(gate, SelRelease);
            }

            _queue.Release();
        }
    }

    private sealed class AddressSpace : IGuestAddressSpace
    {
        public ulong ProtectionPageSize => TrackerLayout.PageBytes;
        public bool TryProtect(ulong address, ulong size, GuestPageProtection protection) => true;
        public ulong AllocateAt(ulong desiredAddress, ulong size, bool executable = true, bool allowAlternative = true) => throw new NotSupportedException();
        public bool TryBackFixedRange(ulong address, ulong size, bool executable) => throw new NotSupportedException();
        public bool TryAllocateAtOrAbove(ulong desiredAddress, ulong size, bool executable, ulong alignment, out ulong actualAddress) => throw new NotSupportedException();
        public bool TryEnsureRangeCommitted(ulong address, ulong size) => throw new NotSupportedException();
        public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address) => throw new NotSupportedException();
        public bool TryFreeGuestMemory(ulong address) => throw new NotSupportedException();
    }

    private sealed class Backing : IGuestBackedSpace, ICpuMemory, IDisposable
    {
        private readonly void* _block = NativeMemory.AlignedAlloc((nuint)BackingSize, 16384);

        public Backing() => NativeMemory.Clear(_block, (nuint)BackingSize);

        public void Dispose() => NativeMemory.AlignedFree(_block);

        private static bool Contains(ulong address, ulong length) =>
            address >= GuestBase && address - GuestBase + length <= BackingSize;

        public ulong Read64(ulong address)
        {
            Span<byte> bytes = stackalloc byte[8];
            Assert.True(TryRead(address, bytes));
            return BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        }

        public bool TryHoldRange(ulong address, ulong size) => false;
        public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) { address = 0; return false; }
        public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) { failure = HostViewFailure.None; return false; }
        public bool TryUnmapBacked(ulong address, ulong size) => false;
        public bool TryClearBacking(ulong offset, ulong size) => false;
        public bool IsBackedView(ulong address) => Contains(address, 1);
        public bool IsBackedRange(ulong address, ulong size) => Contains(address, size);
        public (ulong Base, ulong Size) BackingAliasRange => ((ulong)_block, BackingSize);

        public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias)
        {
            alias = Contains(address, size) ? (ulong)_block + (address - GuestBase) : 0;
            return alias != 0;
        }

        public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => TryWrite(address, data);
        public bool TryReadBacking(ulong address, Span<byte> data) => TryRead(address, data);

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            if (!Contains(virtualAddress, (ulong)destination.Length)) return false;
            new ReadOnlySpan<byte>((byte*)_block + (virtualAddress - GuestBase), destination.Length).CopyTo(destination);
            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
        {
            if (!Contains(virtualAddress, (ulong)source.Length)) return false;
            source.CopyTo(new Span<byte>((byte*)_block + (virtualAddress - GuestBase), source.Length));
            return true;
        }

        public bool CanRead(ulong address, ulong size) => Contains(address, size);
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("GPU memory budgets run on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
