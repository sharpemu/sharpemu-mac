// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A recorded writeback runs when the GPU reaches it, and the guest may have reused the bytes
/// by then: Silent Hill rebuilt an object in a released render target's memory and the late
/// writeback turned its vtable into pixels. The range stays watched until the submission
/// carrying the writeback completes, and a guest store that faults there waits for it.
/// </summary>
public sealed partial class MetalImageBudgetTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UnrelatedStoresDoNotWaitBehindTheFenceMetadataGate(bool precise)
    {
        if (!RequireDevice() || Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_FENCE_PAGE_FILTER") == "0") return;
        using var rig = new Rig(Device.Value);
        ReleaseAGpuWrittenImage(rig);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        var gate = typeof(MetalImageCache).GetField("_fenceGate", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(rig.Cache)!;
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var holder = Task.Run(() =>
        {
            lock (gate)
            {
                entered.Set();
                Assert.True(release.Wait(TimeSpan.FromSeconds(10)));
            }
        });
        Assert.True(entered.Wait(TimeSpan.FromSeconds(10)));
        Task<bool>? store = null;
        try
        {
            store = Task.Run(() => precise
                ? ((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(GuestBase + 0x40000, 8)
                : ((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase + 0x40000, 8));
            Assert.True(store.Wait(TimeSpan.FromSeconds(2)));
            Assert.False(store.Result);
            Assert.Equal(1, rig.Cache.FencedWritebackCount);
        }
        finally
        {
            release.Set();
            Assert.True(holder.Wait(TimeSpan.FromSeconds(10)));
            if (store is not null) Assert.True(store.Wait(TimeSpan.FromSeconds(10)));
        }
    }

    [Fact]
    public void AReleasedImagesWritebackKeepsItsRangeWatchedUntilItsSubmissionCompletes()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var (identifier, _) = ReleaseAGpuWrittenImage(rig);

        Assert.False(rig.Cache.TryGetImage(identifier, out _));
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));
        Assert.False(rig.Pages.Allows(GuestBase + ImageSize - 1, FaultKind.Write));

        // Still recorded: collecting keeps the watch.
        rig.Cache.Collect();
        Assert.Equal(1, rig.Cache.FencedWritebackCount);

        rig.Harness.Submit();
        rig.Harness.Begin();
        rig.Cache.Collect();
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
        Assert.True(rig.Pages.Allows(GuestBase, FaultKind.Write));
    }

    [Fact]
    public void WithTheFenceOffAReleasedImageLeavesNoWatch()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.WritebackFenceEnabled = false;
        var (identifier, _) = ReleaseAGpuWrittenImage(rig);

        Assert.False(rig.Cache.TryGetImage(identifier, out _));
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
        Assert.True(rig.Pages.Allows(GuestBase, FaultKind.Write));
    }

    // The store faults while the writeback is recorded and not run, waits for exactly that
    // submission, and lands after the writeback instead of under it.
    [Fact]
    public void AGuestStoreIntoARecordedWritebackWaitsForItsSubmission()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var (_, written) = ReleaseAGpuWrittenImage(rig);
        var writebackSerial = rig.Harness.SubmissionSerial;

        using var waiting = new ManualResetEventSlim();
        using var completed = new ManualResetEventSlim();
        ulong waitedFor = 0;
        rig.CacheOwner.WaitOffWorker = (serial, timeout) =>
        {
            waitedFor = serial;
            waiting.Set();
            return completed.Wait(timeout) && rig.Harness.CompletedSerial >= serial;
        };
        rig.Cache.WritebackFenceTimeoutMilliseconds = 10_000;

        var store = Task.Run(() => ((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase + 0x40, 8));
        Assert.True(waiting.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(writebackSerial, waitedFor);
        Assert.False(store.Wait(TimeSpan.FromMilliseconds(100)));

        rig.Harness.Submit();
        rig.Harness.Begin();
        completed.Set();
        Assert.True(store.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(store.Result);
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
        Assert.True(rig.Pages.Allows(GuestBase, FaultKind.Write));
        Assert.Equal((1L, 0L), rig.Cache.FenceWaitCounts);

        // The writeback has landed; the store the guest retries now lands after it.
        Assert.Equal(written, rig.ReadGuest(GuestBase, ImageSize));
        var reused = MetalTileOracle.Pattern((int)ImageSize, 0x3C);
        rig.WriteGuest(GuestBase, reused);
        rig.Cache.Collect();
        Assert.Equal(reused, rig.ReadGuest(GuestBase, ImageSize));
    }

    // The fence watches whole pages, so a store beside the writeback's bytes faults on it as well and waits
    // like one into them. Host pages are 16 KiB in the arm64 process: a video decoder's own data shares one
    // with the planes the GPU writes, and a store answered as unrelated there gave the plane to guest memory
    // before the writeback had reached it.
    [Fact]
    public void AGuestStoreBesideARecordedWritebackInItsPageWaitsForItsSubmission()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const ulong address = GuestBase + 0x1000;
        var (_, written) = ReleaseAGpuWrittenImage(rig, address);
        var writebackSerial = rig.Harness.SubmissionSerial;
        using var waiting = new ManualResetEventSlim();
        using var completed = new ManualResetEventSlim();
        ulong waitedFor = 0;
        rig.CacheOwner.WaitOffWorker = (serial, timeout) =>
        {
            waitedFor = serial;
            waiting.Set();
            return completed.Wait(timeout) && rig.Harness.CompletedSerial >= serial;
        };
        rig.Cache.WritebackFenceTimeoutMilliseconds = 10_000;

        // The last bytes of the image's last page: past the image wherever a page is larger than 4 KiB.
        var beside = ((address + ImageSize - 1) | (TrackerLayout.PageBytes - 1)) - 7;
        Assert.False(rig.Pages.Allows(beside, FaultKind.Write));
        var store = Task.Run(() => ((IGuestImageStore)rig.Cache).MarkCpuWrite(beside, 8));
        Assert.True(waiting.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(writebackSerial, waitedFor);
        Assert.False(store.Wait(TimeSpan.FromMilliseconds(100)));

        rig.Harness.Submit();
        rig.Harness.Begin();
        completed.Set();
        Assert.True(store.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(store.Result);
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
        Assert.True(rig.Pages.Allows(beside, FaultKind.Write));
        Assert.Equal(written, rig.ReadGuest(address, ImageSize));
    }

    // A managed write never faults, so it waits before it lands: the writeback recorded
    // before it completes first, and the write lands over the GPU's bytes and stays there.
    [Fact]
    public void AManagedWriteIntoARecordedWritebackWaitsForItsSubmission()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var (_, written) = ReleaseAGpuWrittenImage(rig);
        var writebackSerial = rig.Harness.SubmissionSerial;
        ulong waitedFor = 0;
        rig.CacheOwner.WaitOffWorker = (serial, _) =>
        {
            waitedFor = waitedFor == 0 ? serial : waitedFor;
            rig.Harness.Submit();
            rig.Harness.Begin();
            return rig.Harness.CompletedSerial >= serial;
        };

        var expected = ManagedWriteOverAFencedWriteback(rig, written);
        Assert.Equal(writebackSerial, waitedFor);
        Assert.Equal((1L, 0L), rig.Cache.FenceWaitCounts);
        Assert.Equal(expected, rig.ReadGuest(GuestBase, ImageSize));
    }

    // Another store's publish had the worker recording the image's writeback - the cache lock
    // held, nothing fenced yet - when this managed write asked about fences; it reached the cache
    // behind it, where the image was no longer GPU-written. Demon's Souls read an animation file
    // into a reused 2048x2048 render target's memory that way: the read landed under the
    // target's writeback, and Havok loaded texels.
    [Fact]
    public void AManagedWriteThatReachesTheCacheBehindAWritebackBeingRecordedWaitsForIt()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = AGpuWrittenImageOverStaleMemory(rig, GuestBase, 0x5A, out _);
        IGuestImageStore store = rig.Cache;
        rig.CacheOwner.RunOnWorker = work =>
        {
            work();
            return true;
        };

        var first = Environment.CurrentManagedThreadId;
        Task<bool>? second = null;
        ulong writebackSerial = 0;
        ulong secondWaitedFor = 0;
        var fencedAtTransfer = -1;
        using var landed = new ManualResetEventSlim();
        rig.CacheOwner.OnBeginTransfer = () =>
        {
            if (second is not null)
            {
                return;
            }

            // The first store's writeback is about to be recorded, under the cache lock.
            fencedAtTransfer = rig.Cache.FencedWritebackCount;
            writebackSerial = rig.Harness.SubmissionSerial;
            _ = rig.Cache.TakeLockedCpuWrites();
            second = Task.Run(() => store.MarkPreciseCpuWrite(GuestBase + StoreOffset, 8));
            // Until the second write is past its question about fences and waits for that lock.
            long reached = 0;
            _ = SpinWait.SpinUntil(() => (reached += rig.Cache.TakeLockedCpuWrites().Owner) != 0, TimeSpan.FromSeconds(10));
        };
        rig.CacheOwner.WaitOffWorker = (serial, _) =>
        {
            if (Environment.CurrentManagedThreadId != first)
            {
                Volatile.Write(ref secondWaitedFor, serial);
                return landed.Wait(TimeSpan.FromSeconds(10));
            }

            // The GPU reaches the writeback only once the second write has waited for it, or
            // has gone ahead without.
            var other = second!;
            SpinWait.SpinUntil(() => other.IsCompleted || Volatile.Read(ref secondWaitedFor) != 0, TimeSpan.FromSeconds(10));
            rig.Harness.Submit();
            rig.Harness.Begin();
            landed.Set();
            return true;
        };

        Assert.True(store.MarkPreciseCpuWrite(GuestBase + 0x40, 8));
        Assert.NotNull(second);
        Assert.True(second.Wait(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, fencedAtTransfer);
        Assert.NotEqual(0UL, writebackSerial);
        Assert.Equal(writebackSerial, Volatile.Read(ref secondWaitedFor));
    }

    // The GPU worker making a managed write cannot wait for a submission it may still be
    // recording: it commits and waits for the GPU instead, and never deadlocks on itself.
    [Fact]
    public void AManagedWriteOnTheWorkerCommitsAndWaitsForTheWriteback()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var (_, written) = ReleaseAGpuWrittenImage(rig);
        var offWorker = 0;
        var gpuWaits = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) => { offWorker++; return false; };
        rig.CacheOwner.OnWaitForGpu = () =>
        {
            gpuWaits++;
            rig.Harness.Submit();
            rig.Harness.Begin();
        };
        rig.CacheOwner.OnWorker = true;

        var expected = ManagedWriteOverAFencedWriteback(rig, written);
        Assert.Equal((1, 0), (gpuWaits, offWorker));
        Assert.Equal((1L, 0L), rig.Cache.FenceWaitCounts);
        Assert.Equal(expected, rig.ReadGuest(GuestBase, ImageSize));
    }

    // The stop cuts the worker's commit-and-wait short (the presenter cancels the worker's waits): the writeback may still
    // land over the managed write. It used to be taken as landed, silently; it is a wait that gave up now, counted with the
    // fence's timeouts and warned ("The writeback may land over the write").
    [Fact]
    public void AManagedWriteOnTheWorkerWhoseWaitTheStopCutShortIsCountedNotTakenAsLanded()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        var offWorker = 0;
        var gpuWaits = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) => { offWorker++; return false; };
        rig.CacheOwner.OnWaitForGpu = () => gpuWaits++;
        rig.CacheOwner.WaitForGpuLands = false;
        rig.CacheOwner.OnWorker = true;

        _ = ((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(GuestBase + 0x40, 8);
        // The fence is asked before and after the cache is read; with the writeback still owed both ask, and both give up.
        Assert.Equal(0, offWorker);
        Assert.True(gpuWaits >= 1, $"the worker did not wait for the writeback: gpuWaits={gpuWaits}");
        Assert.Equal(((long)gpuWaits, (long)gpuWaits), rig.Cache.FenceWaitCounts);
        rig.Harness.Submit();
        rig.Harness.Begin();
    }

    // The completion thread never waits for a writeback: the worker that commits it may be waiting for this very landing.
    // So a write it makes over bytes a writeback in flight still stores into is lost, whatever the writeback holds, and
    // that is an order failure it counts and reports. The stores that thread lands do not get here
    // (AStoreOwedToACompletionLandsOverWhatWasRenderedBeforeIt).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACompletionThreadWriteUnderAWritebackDoesNotWaitAndIsReported(bool guestStorePath)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        var waits = 0;
        // Would never end: the writeback's submission is still open.
        rig.CacheOwner.WaitOffWorker = (_, _) => ++waits > 3 && (rig.CacheOwner.WaitsEnded = true);
        rig.CacheOwner.IsCompletionThread = true;

        IGuestImageStore store = rig.Cache;
        _ = guestStorePath ? store.MarkCpuWrite(GuestBase + 0x40, 8) : store.MarkPreciseCpuWrite(GuestBase + 0x40, 8);

        Assert.Equal(0, waits);
        Assert.Equal((0L, 0L), rig.Cache.FenceWaitCounts);
        Assert.True(rig.Cache.FenceCompletionWrites >= 1);
        // Asked before and after the cache is read; a fault names a page, not the bytes it stores.
        Assert.Equal(guestStorePath ? 0L : 2L, rig.Cache.FenceStoresUnderWritebacks);
        Assert.Equal(rig.Cache.FenceStoresUnderWritebacks, rig.CacheOwner.StoresUnderWritebacks.Count);
        // A guest store still waits for it.
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));
        // Past the writeback's bytes nothing is lost.
        if (!guestStorePath)
        {
            _ = store.MarkPreciseCpuWrite(GuestBase + ImageSize, 8);
            Assert.Equal(2L, rig.Cache.FenceStoresUnderWritebacks);
        }

        rig.CacheOwner.IsCompletionThread = false;
        rig.Harness.Submit();
        rig.Harness.Begin();
    }

    // A store a completion will land, told to the cache at its packet: what was rendered before it goes out ahead of it and
    // the image gives its bytes up, so the release after the store has landed records no writeback, and the store stays on
    // top of the older pixels. (The release used to write them back over it.)
    [Fact]
    public void AStoreOwedToACompletionLandsOverWhatWasRenderedBeforeIt()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Configure(retireFrames: 2, retireSeconds: 1);
        var rendered = MetalTileOracle.Pattern((int)ImageSize, 0x5A);
        rig.WriteGuest(GuestBase, rendered);
        var identifier = rig.Acquire(GuestBase, ImageRole.ColorTarget);
        rig.Harness.Submit();
        rig.Harness.Begin();
        rig.WriteGuest(GuestBase, MetalTileOracle.Pattern((int)ImageSize, 0xC3));

        rig.Cache.PublishUnderCompletionStore(GuestBase + 0x40, 8);
        Assert.False(rig.Cache.GetImage(identifier).IsGpuModified);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        rig.Harness.Submit();
        rig.Harness.Begin();

        byte[] stored = [1, 2, 3, 4, 5, 6, 7, 8];
        var asked = 0;
        rig.CacheOwner.RunOnWorker = _ => { asked++; return true; };
        rig.CacheOwner.IsCompletionThread = true;
        IGuestImageStore store = rig.Cache;
        using (MetalImageCache.LandToldStore())
        {
            _ = store.MarkPreciseCpuWrite(GuestBase + 0x40, 8);
            rig.WriteGuest(GuestBase + 0x40, stored);
            _ = store.MarkCpuWriteLanded(GuestBase + 0x40, 8);
        }

        rig.Cache.NoteCompletionLandedStore(GuestBase + 0x40, 8);
        rig.CacheOwner.IsCompletionThread = false;
        for (var frame = 0; frame < 4 && rig.Cache.TryGetImage(identifier, out _); frame++)
        {
            rig.Frame(seconds: 1, submit: false);
        }

        Assert.False(rig.Cache.TryGetImage(identifier, out _));
        rig.Harness.Submit();
        rig.Harness.Begin();
        stored.CopyTo(rendered, 0x40);
        Assert.Equal(rendered, rig.ReadGuest(GuestBase, ImageSize));
        Assert.Equal(0, asked);
        Assert.Equal(0L, rig.Cache.FenceStoresUnderWritebacks);
        Assert.Equal(0L, rig.Cache.StorePublishCounts.Fallbacks);
    }

    // An image that begins past such a store on the same page: the landing's announcement names a page, and used to
    // take the ownership of every image on it, dropping what the GPU rendered there since.
    [Fact]
    public void AStoreOwedToACompletionLeavesAnImageBesideItItsPixels()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const ulong word = GuestBase + 0x7F0;
        var identifier = rig.Acquire(GuestBase + 0x800, ImageRole.ColorTarget);
        Assert.True(rig.Cache.GetImage(identifier).IsGpuModified);

        rig.Cache.PublishUnderCompletionStore(word, 8);
        rig.CacheOwner.IsCompletionThread = true;
        IGuestImageStore store = rig.Cache;
        using (MetalImageCache.LandToldStore())
        {
            _ = store.MarkPreciseCpuWrite(word, 8);
            rig.WriteGuest(word, [1, 2, 3, 4, 5, 6, 7, 8]);
            _ = store.MarkCpuWriteLanded(word, 8);
        }

        rig.Cache.NoteCompletionLandedStore(word, 8);
        rig.CacheOwner.IsCompletionThread = false;
        Assert.True(rig.Cache.GetImage(identifier).IsGpuModified);
    }

    // A label makes the image under it stale over its bytes and nowhere else, so the image keeps its page watch: a guest
    // store into the rest of it before its next use still faults and is seen.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ALabelInsideAnImageKeepsItsPageWatch(bool gpuLabel)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var identifier = rig.Acquire(GuestBase, ImageRole.Texture);
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));
        if (gpuLabel)
        {
            rig.Cache.InvalidateImagesUnderGpuLabel(GuestBase + 0x40, 8);
        }
        else
        {
            rig.Cache.PublishUnderCompletionStore(GuestBase + 0x40, 8);
        }

        var image = rig.Cache.GetImage(identifier);
        Assert.True(image.IsCpuDirty);
        Assert.Equal((0x40UL, 0x48UL), (image.DirtyStart, image.DirtyEnd));
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));
    }

    // A write of the completion thread over an image the GPU still owns cannot ask the worker for the writeback: the worker
    // may be waiting for this thread, and would take the request only when the wait gave up ("Hung", ten seconds). It takes
    // the fallback at once, counted as a loss.
    [Fact]
    public void ACompletionThreadWriteDoesNotWaitForTheWorkerToPublishAnImage()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = rig.Acquire(GuestBase, ImageRole.ColorTarget);
        var asked = 0;
        rig.CacheOwner.RunOnWorker = _ => { asked++; return true; };
        rig.Cache.StorePublishTakeTimeoutMilliseconds = 5_000;
        rig.CacheOwner.IsCompletionThread = true;

        var started = Stopwatch.GetTimestamp();
        _ = ((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(GuestBase + 0x40, 8);
        var took = Stopwatch.GetElapsedTime(started);

        Assert.Equal(0, asked);
        Assert.True(took < TimeSpan.FromSeconds(2), $"the write waited {took.TotalMilliseconds:F0} ms");
        Assert.Equal(1L, rig.Cache.StorePublishCounts.Fallbacks);
        rig.CacheOwner.IsCompletionThread = false;
    }

    // A write reported after it landed cannot be put over the writeback by waiting, and the thread that reports it is the
    // one that reads the guest's records in the GPU process: it does not wait, and the fence stays for the next store.
    [Fact]
    public void AWriteThatHasLandedDoesNotWaitForAWriteback()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        var waits = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) => ++waits > 3 && (rig.CacheOwner.WaitsEnded = true);

        _ = ((IGuestImageStore)rig.Cache).MarkCpuWriteLanded(GuestBase + 0x40, 8);

        Assert.Equal(0, waits);
        Assert.Equal((0L, 0L), rig.Cache.FenceWaitCounts);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));
        rig.Harness.Submit();
        rig.Harness.Begin();
    }

    // The GPU process answers a guest's write on one of a few call threads, under a bound (GuestWriteWait): the wait ends
    // there with the writeback still owed, says so, and keeps the fence, so the write that is announced again (a retried
    // guest store faults again) waits for the same writeback. It is not a wait that gave up.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWaitAtItsThreadsBoundKeepsTheFenceAndIsAskedAgain(bool guestStore)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        rig.Cache.WritebackFenceTimeoutMilliseconds = 10_000;
        using var gpuDone = new ManualResetEventSlim();
        rig.CacheOwner.WaitOffWorker = (serial, timeout) => gpuDone.Wait(timeout) && rig.Harness.CompletedSerial >= serial;
        IGuestImageStore store = rig.Cache;
        bool Announce(int bound)
        {
            using (GuestWriteWait.Enter(bound))
            {
                _ = guestStore ? store.MarkCpuWrite(GuestBase + 0x40, 8) : store.MarkPreciseCpuWrite(GuestBase + 0x40, 8);
                return GuestWriteWait.CutShort;
            }
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        Assert.True(Announce(50));
        Assert.True(System.Diagnostics.Stopwatch.GetElapsedTime(started) < TimeSpan.FromSeconds(5));
        Assert.True(Announce(50));
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));
        Assert.Equal(0L, rig.Cache.FenceWaitCounts.Timeouts);

        rig.Harness.Submit();
        rig.Harness.Begin();
        gpuDone.Set();
        Assert.False(Announce(5000));
        Assert.Equal(0L, rig.Cache.FenceWaitCounts.Timeouts);
        Assert.False(GuestWriteWait.CutShort);
    }

    // A managed write past the fenced bytes does not wait.
    [Fact]
    public void AManagedWritePastAFencedWritebacksBytesDoesNotWait()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        var waits = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) => { waits++; return true; };

        _ = ((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(GuestBase + ImageSize, 8);
        Assert.Equal(0, waits);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
    }

    // A managed write of eight bytes into the released image, made the way the HLE makes it:
    // marked, written, marked landed. Returns what guest memory should hold once it has.
    private static byte[] ManagedWriteOverAFencedWriteback(Rig rig, byte[] written)
    {
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        IGuestImageStore store = rig.Cache;
        var bytes = new byte[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        _ = store.MarkPreciseCpuWrite(GuestBase + 0x40, (ulong)bytes.Length);
        rig.WriteGuest(GuestBase + 0x40, bytes);
        _ = store.MarkCpuWriteLanded(GuestBase + 0x40, (ulong)bytes.Length);
        rig.Harness.Submit();
        rig.Harness.Begin();
        var expected = (byte[])written.Clone();
        bytes.CopyTo(expected, 0x40);
        return expected;
    }

    // A fault outside every fenced page is none of the fence's business and costs no wait.
    [Fact]
    public void AStoreBesideAFencedWritebackDoesNotWait()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        var waits = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) => { waits++; return true; };

        Assert.False(((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase + 0x40000, 8));
        Assert.Equal(0, waits);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
    }

    // Only a stopping host ends a store's wait before the writeback completes: the store then drops
    // the fence and goes ahead, counted as a wait that gave up (and warned).
    [Fact]
    public void AStoreWhoseWaitTheStopEndsDropsTheFenceAndIsCounted()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        _ = ReleaseAGpuWrittenImage(rig);
        rig.Cache.WritebackFenceTimeoutMilliseconds = 1;
        var attempts = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) =>
        {
            // The GPU never gets there; the host starts stopping while the store waits.
            if (++attempts == 3)
            {
                rig.CacheOwner.WaitsEnded = true;
            }

            return false;
        };

        Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase, 8));
        Assert.Equal(3, attempts);
        Assert.Equal((1L, 1L), rig.Cache.FenceWaitCounts);
        Assert.Equal(1L, rig.Cache.FenceWaitStalls);
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
        Assert.True(rig.Pages.Allows(GuestBase, FaultKind.Write));
        rig.Harness.Submit();
        rig.Harness.Begin();
    }

    // Demon's Souls under load: the GPU reached a fenced writeback 244-327 ms after it was recorded,
    // later than the fence's old 250 ms timeout. The wait gave up, the write landed, and the late
    // writeback replaced the file data the game had just read with a render target's texels; the
    // load never finished. A write now waits for the writeback however late the GPU is (the timeout
    // only reports the stall), so the CPU's bytes are the ones left in guest memory. Without the
    // fix both of these fail: guest memory holds the writeback's bytes where the write was.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWriteIntoAWritebackTheGpuReachesAfterTheTimeoutStillLandsAfterIt(bool guestStore)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var (_, written) = ReleaseAGpuWrittenImage(rig);
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        rig.Cache.WritebackFenceTimeoutMilliseconds = 20;
        using var gpuDone = new ManualResetEventSlim();
        var waits = 0;
        rig.CacheOwner.WaitOffWorker = (serial, timeout) =>
        {
            Interlocked.Increment(ref waits);
            return gpuDone.Wait(timeout) && rig.Harness.CompletedSerial >= serial;
        };

        // The GPU reaches the writeback 15 timeouts later.
        var gpu = Task.Run(() =>
        {
            Thread.Sleep(300);
            rig.Harness.Submit();
            rig.Harness.Begin();
            gpuDone.Set();
        });

        IGuestImageStore store = rig.Cache;
        var bytes = new byte[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        if (guestStore)
        {
            // The store faulted on the fenced page; it is retried once this returns.
            Assert.True(store.MarkCpuWrite(GuestBase + 0x40, (ulong)bytes.Length));
            rig.WriteGuest(GuestBase + 0x40, bytes);
        }
        else
        {
            _ = store.MarkPreciseCpuWrite(GuestBase + 0x40, (ulong)bytes.Length);
            rig.WriteGuest(GuestBase + 0x40, bytes);
            _ = store.MarkCpuWriteLanded(GuestBase + 0x40, (ulong)bytes.Length);
        }

        var returnedAfter = System.Diagnostics.Stopwatch.GetElapsedTime(started);
        Assert.True(gpu.Wait(TimeSpan.FromSeconds(10)));
        rig.Cache.Collect();
        rig.Harness.Submit();
        rig.Harness.Begin();

        var expected = (byte[])written.Clone();
        bytes.CopyTo(expected, 0x40);
        Assert.Equal(expected, rig.ReadGuest(GuestBase, ImageSize));
        Assert.True(gpuDone.IsSet);
        Assert.True(returnedAfter >= TimeSpan.FromMilliseconds(250), $"the write returned after {returnedAfter.TotalMilliseconds:F0} ms");
        Assert.True(Volatile.Read(ref waits) >= 2, $"waits={waits}");
        Assert.Equal(0L, rig.Cache.FenceWaitCounts.Timeouts);
        Assert.Equal(1L, rig.Cache.FenceWaitStalls);
    }

    // A guest store on the GPU worker cannot wait for a submission off itself (that wait returns
    // at once there): it commits and waits for the GPU, as a managed write there does.
    [Fact]
    public void AGuestStoreOnTheWorkerCommitsAndWaitsForTheWriteback()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var (_, written) = ReleaseAGpuWrittenImage(rig);
        var offWorker = 0;
        var gpuWaits = 0;
        rig.CacheOwner.WaitOffWorker = (_, _) => { offWorker++; return false; };
        rig.CacheOwner.OnWaitForGpu = () =>
        {
            gpuWaits++;
            rig.Harness.Submit();
            rig.Harness.Begin();
        };
        rig.CacheOwner.OnWorker = true;

        Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase + 0x40, 8));
        Assert.Equal((1, 0), (gpuWaits, offWorker));
        Assert.Equal((1L, 0L), rig.Cache.FenceWaitCounts);
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
        Assert.Equal(written, rig.ReadGuest(GuestBase, ImageSize));
    }

    // Silent Hill flushed a target for a storage binding on draw after draw while the GPU ran
    // 400 ms behind, and every writeback took its own watch on the target's pages until the
    // 128th found the page guard's 7-bit count full. The repeats share one fence and one watch.
    [Fact]
    public void ATargetWrittenBackOnEveryDrawHoldsOneWatchPerPage()
    {
        if (!RequireDevice()) return;
        var fatals = RecordPageGuardFatals(out var previous);
        try
        {
            // Four watches a page instead of 127, so a few draws reach the limit.
            using var rig = new Rig(Device.Value, writeWatchLimit: 4);
            rig.WriteGuest(GuestBase, MetalTileOracle.Pattern((int)ImageSize, 0x5A));
            long? watches = null;
            for (var draw = 0; draw < 32; draw++)
            {
                var identifier = rig.Acquire(GuestBase, ImageRole.ColorTarget);
                Assert.True(rig.Cache.GetImage(identifier).IsGpuModified);
                rig.Cache.FlushGpuWrites(GuestBase, ImageSize, MetalWritebackCause.StorageDescriptor);
                watches ??= rig.Pages.LiveWriteWatches;
                Assert.Equal(watches, rig.Pages.LiveWriteWatches);
            }

            Assert.Empty(fatals);
            Assert.Equal(1, rig.Cache.FencedWritebackCount);
            Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));

            // A binding's writeback keeps its completed fence a while, for the next writeback of
            // the range to take back, and lets it go once that many submissions have passed.
            rig.Harness.Submit();
            rig.Harness.Begin();
            rig.Cache.Collect();
            Assert.Equal(1, rig.Cache.FencedWritebackCount);
            for (var submission = 0; submission < 64; submission++)
            {
                rig.Harness.Submit();
                rig.Harness.Begin();
            }

            rig.Cache.Collect();
            Assert.Equal(0, rig.Cache.FencedWritebackCount);
            Assert.Equal(watches - (long)(ImageSize / TrackerLayout.PageBytes), rig.Pages.LiveWriteWatches);
        }
        finally
        {
            RestorePageGuardFatals(previous);
        }
    }

    // A completed fence that stays for the next writeback of its range costs a guest store
    // into it one fault: the store lands without waiting and the watch is gone after it.
    [Fact]
    public void AGuestStoreIntoACompletedRetainedFenceLandsWithoutWaiting()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.WriteGuest(GuestBase, MetalTileOracle.Pattern((int)ImageSize, 0x5A));
        rig.Acquire(GuestBase, ImageRole.ColorTarget);
        rig.Cache.FlushGpuWrites(GuestBase, ImageSize, MetalWritebackCause.ImageOverlap);
        rig.Harness.Submit();
        rig.Harness.Begin();
        rig.Cache.Collect();
        Assert.Equal(1, rig.Cache.FencedWritebackCount);
        Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));

        Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase + 0x40, 8));
        Assert.Equal((0L, 0L), rig.Cache.FenceWaitCounts);
        Assert.Equal(0, rig.Cache.FencedWritebackCount);
    }

    // The same range written back in submission after submission the GPU has not reached is one
    // fence, and it holds until the latest of them: the store still lands after every one.
    [Fact]
    public void WritebacksAcrossLaggingSubmissionsShareAFenceThatWaitsForTheLatest()
    {
        if (!RequireDevice()) return;
        var fatals = RecordPageGuardFatals(out var previous);
        try
        {
            using var rig = new Rig(Device.Value, writeWatchLimit: 4);
            rig.WriteGuest(GuestBase, MetalTileOracle.Pattern((int)ImageSize, 0x5A));
            var serials = new List<ulong>();
            for (var submission = 0; submission < 8; submission++)
            {
                rig.Acquire(GuestBase, ImageRole.ColorTarget);
                rig.Cache.FlushGpuWrites(GuestBase, ImageSize, MetalWritebackCause.StorageDescriptor);
                serials.Add(rig.Harness.SubmissionSerial);
                rig.CacheOwner.CompletedOverride = serials[0] - 1;
                rig.Harness.Submit();
                rig.Harness.Begin();
            }

            Assert.Empty(fatals);
            Assert.Equal(1, rig.Cache.FencedWritebackCount);

            // The GPU reaches the middle writeback: the later ones still hold the pages.
            rig.CacheOwner.CompletedOverride = serials[3];
            rig.Cache.Collect();
            Assert.Equal(1, rig.Cache.FencedWritebackCount);
            Assert.False(rig.Pages.Allows(GuestBase, FaultKind.Write));

            ulong waitedFor = 0;
            rig.CacheOwner.WaitOffWorker = (serial, _) =>
            {
                waitedFor = serial;
                rig.CacheOwner.CompletedOverride = serial;
                return true;
            };
            Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(GuestBase + 0x40, 8));
            Assert.Equal(serials[^1], waitedFor);
            Assert.Equal(0, rig.Cache.FencedWritebackCount);
        }
        finally
        {
            RestorePageGuardFatals(previous);
        }
    }

    // Ranges that repeat, overlap and cross a block boundary: each page carries one watch while
    // any range covers it, so even a limit of one is never reached.
    [Fact]
    public void OverlappingFencedRangesHoldOneWatchPerPage()
    {
        const ulong Page = TrackerLayout.PageBytes;
        var fatals = RecordPageGuardFatals(out var previous);
        try
        {
            var pages = NewPageGuard(new AddressSpace(), writeWatchLimit: 1);
            var set = new MetalPageWatchSet(pages);
            for (var repeat = 0; repeat < 200; repeat++)
            {
                set.Add(GuestBase + Page, 2 * Page);
            }

            set.Add(GuestBase, 2 * Page);
            set.Add(GuestBase + 2 * Page, TrackerLayout.BlockBytes);
            var watched = 2 + TrackerLayout.BlockBytes / Page;
            Assert.Equal((long)watched, set.WatchedPages);
            Assert.Equal((long)watched, pages.LiveWriteWatches);
            Assert.Equal(1, pages.TakePeakPageWriteWatches());

            for (var repeat = 0; repeat < 200; repeat++)
            {
                set.Remove(GuestBase + Page, 2 * Page);
            }

            // Page 1 is still the second range's, page 2 the block-crossing one's.
            Assert.False(pages.Allows(GuestBase + Page, FaultKind.Write));
            Assert.False(pages.Allows(GuestBase + 2 * Page, FaultKind.Write));

            set.Remove(GuestBase, 2 * Page);
            Assert.True(pages.Allows(GuestBase, FaultKind.Write));
            Assert.True(pages.Allows(GuestBase + Page, FaultKind.Write));
            Assert.False(pages.Allows(GuestBase + TrackerLayout.BlockBytes + Page, FaultKind.Write));

            set.Clear();
            Assert.Equal(0, set.WatchedPages);
            Assert.Equal(0, pages.LiveWriteWatches);
            Assert.True(pages.Allows(GuestBase + TrackerLayout.BlockBytes + Page, FaultKind.Write));
            pages.Dispose();
            Assert.Empty(fatals);
        }
        finally
        {
            RestorePageGuardFatals(previous);
        }
    }

    // The page guard's limit and fatal hook are internal to SharpEmu.HLE, which grants this suite
    // no friendship.
    private static readonly FieldInfo PageGuardFatal =
        typeof(PageGuard).GetField("OnFatal", BindingFlags.NonPublic | BindingFlags.Static)!;

    private static PageGuard NewPageGuard(IGuestAddressSpace space, int writeWatchLimit)
    {
        var pages = new PageGuard(space);
        typeof(PageGuard).GetProperty("WriteWatchLimit", BindingFlags.NonPublic | BindingFlags.Instance)!
            .SetValue(pages, writeWatchLimit);
        return pages;
    }

    // Records what would have failed the process, so a test can assert none happened.
    private static List<string> RecordPageGuardFatals(out Action<string> previous)
    {
        var fatals = new List<string>();
        previous = (Action<string>)PageGuardFatal.GetValue(null)!;
        PageGuardFatal.SetValue(null, (Action<string>)(message =>
        {
            lock (fatals) fatals.Add(message);
        }));
        return fatals;
    }

    private static void RestorePageGuardFatals(Action<string> previous) => PageGuardFatal.SetValue(null, previous);

    // A GPU-written image retired with its writeback recorded into the open submission.
    private static (ResourceSlotIdentifier Identifier, byte[] Written) ReleaseAGpuWrittenImage(
        Rig rig, ulong address = GuestBase)
    {
        rig.Configure(retireFrames: 2, retireSeconds: 1);
        var written = MetalTileOracle.Pattern((int)ImageSize, 0x5A);
        rig.WriteGuest(address, written);
        var identifier = rig.Acquire(address, ImageRole.ColorTarget);
        Assert.True(rig.Cache.GetImage(identifier).IsGpuModified);
        rig.Harness.Submit();
        rig.Harness.Begin();
        rig.WriteGuest(address, MetalTileOracle.Pattern((int)ImageSize, 0xC3));
        for (var frame = 0; frame < 4 && rig.Cache.TryGetImage(identifier, out _); frame++)
        {
            rig.Frame(seconds: 1, submit: false);
        }

        Assert.False(rig.Cache.TryGetImage(identifier, out _));
        return (identifier, written);
    }
}
