// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// The host compile stall across the split's shared block: the GPU process's stall publishes its waits into one mapping
/// of the region, and the guest process's stall, over another mapping of the same region, holds a long sleep for them.
/// </summary>
public sealed class SplitCompileStallTests
{
    private static readonly TimeSpan LongSleep = TimeSpan.FromMilliseconds(100);
    private static readonly TimeSpan Grace = TimeSpan.FromMilliseconds(200);
    private static readonly TimeSpan MinimumWait = TimeSpan.FromMilliseconds(50);

    [MacOSFact]
    public void AWaitInTheGpuProcessHoldsALongSleepInTheGuestProcess()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("stall"), SplitSharedState.Layout);
        using var peer = GpuRemoteChannel.Attach(host.Name);
        var gpuSide = new SplitSharedState(peer);
        var guestSide = new SplitSharedState(host);
        var gpuStall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait) { Publisher = gpuSide };
        var guestStall = new HostCompileStall(LongSleep, Grace, enabled: true, minimumWait: MinimumWait) { Remote = guestSide };

        Assert.Equal(default, guestSide.Read());
        long returned = 0;
        Thread sleeper;
        long ended;
        using (gpuStall.Begin())
        {
            Assert.Equal(1, guestSide.Read().Active);

            // A wait counts once it lasted the minimum (a pipeline loaded from the cache holds nothing).
            Thread.Sleep(MinimumWait + TimeSpan.FromMilliseconds(30));

            // A short sleep is left alone even now. Held, it would block this thread, the one that ends the wait, until
            // the stall's five-second cap; the bound is far from both so a loaded machine's late wake-up does not fail it.
            var shortSleep = Stopwatch.StartNew();
            guestStall.HoldLongSleep(TimeSpan.FromMilliseconds(10));
            Assert.True(shortSleep.Elapsed < TimeSpan.FromMilliseconds(300), $"the short sleep took {shortSleep.Elapsed.TotalMilliseconds} ms");

            sleeper = new Thread(() =>
            {
                guestStall.HoldLongSleep(TimeSpan.FromSeconds(10));
                Volatile.Write(ref returned, Stopwatch.GetTimestamp());
            }) { IsBackground = true };
            sleeper.Start();
            // The sleeper thread may start late on a loaded machine: the 250 ms count from when it is held.
            Assert.True(SpinWait.SpinUntil(() => guestStall.IsHolding, TimeSpan.FromSeconds(5)), "the long sleep was never held");
            Thread.Sleep(TimeSpan.FromMilliseconds(250));
            Assert.Equal(0, Volatile.Read(ref returned));
            Assert.True(guestStall.IsHolding, "the long sleep is not held 250 ms into the wait");
            ended = Stopwatch.GetTimestamp();
        }

        var state = guestSide.Read();
        Assert.Equal(0, state.Active);
        Assert.True(state.LastEnd >= ended, "the published end is before the wait ended");
        Assert.True(sleeper.Join(TimeSpan.FromSeconds(5)), "the held sleep did not return");
        var held = Stopwatch.GetElapsedTime(ended, Volatile.Read(ref returned));
        // The sleep is 10 s and the stall caps at 5 s, so a release that ignored the grace lands seconds from the upper bound,
        // which leaves a sleeper thread that wakes late on a busy runner well inside it.
        Assert.InRange(held, Grace - TimeSpan.FromMilliseconds(20), Grace + TimeSpan.FromMilliseconds(1500));
        Assert.False(guestStall.IsHolding);
    }

    // What the guest process's stall watchdog reads of the GPU process, over two mappings of the region as the two
    // processes have them.
    [MacOSFact]
    public void TheGpuProcessesProgressIsReadInTheGuestProcess()
    {
        using var host = GpuRemoteChannel.Create(SharedMemoryRegion.CreateUniqueName("progress"), SplitSharedState.Layout);
        using var peer = GpuRemoteChannel.Attach(host.Name);
        var gpuSide = new SplitSharedState(peer);
        var guestSide = new SplitSharedState(host);
        var gpu = new GuestGpuProgress();
        var guest = new GuestGpuProgress { Remote = guestSide.ReadGpuProgress };
        Assert.Equal(default, guestSide.ReadGpuProgress());
        Assert.Equal(0, guest.Sample().LastProgress);

        void Publish()
        {
            var state = gpu.SampleLocal();
            gpuSide.PublishGpuProgress(state);
            Assert.Equal(state, guestSide.ReadGpuProgress());
        }

        gpu.Advance();
        Publish();
        Assert.Equal(gpu.SampleLocal().LastWork, guest.Sample().LastProgress);
        Assert.NotEqual(0, guest.Sample().LastProgress);

        using (gpu.BeginCompile())
        {
            Publish();
            Assert.Equal(1, guest.Sample().Compiles);
            // A GPU process that stops here compiles no further in the guest process's eyes.
            var published = guestSide.ReadGpuProgress().SampledAt;
            Thread.Sleep(5);
            Assert.Equal(published, guest.Sample().LastProgress);
            Publish();
            Assert.True(guest.Sample().LastProgress > published);
        }

        Publish();
        Assert.Equal(0, guest.Sample().Compiles);
        Assert.Equal(gpu.SampleLocal().LastWork, guest.Sample().LastProgress);
        // The neighbours in the block are left alone.
        Assert.Equal(default, guestSide.Read());
    }

    // The guest process publishes the GPU process's refresh-rate notice where the video-out exports read it.
    [Fact]
    public void TheRefreshRateNoticeIsPublishedInTheGuestProcess()
    {
        var previous = SharpEmu.Libs.VideoOut.HostVideoHost.DisplayRefreshRate;
        try
        {
            new GuestProcessSide().Notice(GpuSplitNotice.DisplayRefreshRate, "120");
            Assert.Equal(120, SharpEmu.Libs.VideoOut.HostVideoHost.DisplayRefreshRate);
            new GuestProcessSide().Notice(GpuSplitNotice.DisplayRefreshRate, "not a rate");
            Assert.Equal(120, SharpEmu.Libs.VideoOut.HostVideoHost.DisplayRefreshRate);
        }
        finally
        {
            SharpEmu.Libs.VideoOut.HostVideoHost.PublishDisplayRefreshRate(previous);
        }
    }
}
