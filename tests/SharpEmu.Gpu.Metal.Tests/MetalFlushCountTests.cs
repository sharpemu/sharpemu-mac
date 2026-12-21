// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The Stream flush rule: a guest submission counts once toward the coalescing limit however many slices flush it; the
/// age limit waits while the GPU has a buffer queued behind the one it runs. And the ordering items: a repeat with
/// nothing posted between is left out only when it does no more than the one before, which is shown to change nothing.
/// Device work is behind the exclusive device gate.
/// </summary>
public sealed class MetalFlushCountTests(ITestOutputHelper output)
{
    [Theory]
    // Off, or under two buffers in flight, or past the cap: commit.
    [InlineData(false, 2UL, 0L, 100L, false)]
    [InlineData(true, 0UL, 0L, 100L, false)]
    [InlineData(true, 1UL, 0L, 100L, false)]
    [InlineData(true, 2UL, 100L, 100L, false)]
    // A buffer queued behind the running one, within the cap: wait.
    [InlineData(true, 2UL, 99L, 100L, true)]
    [InlineData(true, 5UL, 0L, 100L, true)]
    public void AnAgeCommitWaitsOnlyWhileTheGpuHasABufferQueued(bool hold, ulong inFlight, long wanted, long max, bool expected) =>
        Assert.Equal(expected, MetalRenderHost.HoldsAgeCommitForQueuedGpu(hold, inFlight, wanted, max));

    [Theory]
    // Nothing posted since a barrier+release: a barrier, a release or both again are left out.
    [InlineData(true, 10L, 10L, 1, 3, false, true)]
    [InlineData(true, 10L, 10L, 2, 3, false, true)]
    [InlineData(true, 10L, 10L, 3, 3, false, true)]
    // A release after a barrier alone does more: posted.
    [InlineData(true, 10L, 10L, 2, 1, false, false)]
    [InlineData(true, 10L, 10L, 3, 1, false, false)]
    // Anything posted between, a prologue owed, no item yet, or the switch off: posted.
    [InlineData(true, 11L, 10L, 1, 3, false, false)]
    [InlineData(true, 10L, 10L, 1, 3, true, false)]
    [InlineData(true, 0L, -1L, 1, 3, false, false)]
    [InlineData(false, 10L, 10L, 1, 3, false, false)]
    public void ARepeatOrderingItemIsLeftOutOnlyWhenNothingCameBetweenAndItDoesNoMore(
        bool elide, long sequence, long postedAt, int kind, int postedKind, bool prologueOwed, bool expected) =>
        Assert.Equal(expected, MetalRenderHost.ElidesRepeatOrdering(elide, sequence, postedAt, kind, postedKind, prologueOwed));

    // Twenty slice flushes of one guest submission count once: no commit. Counting every flush (the switch off) commits
    // at the limit, as before. Then eight distinct submissions, one of them resumed after another queue's, commit at
    // the eighth.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ASubmissionCountsOnceTowardTheLimitHoweverManySlicesFlushIt(bool countSubmissions)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        host.AssumeStreamBusy = true;
        host.HoldFlushForPass = false;
        host.CountsGuestSubmissions = countSubmissions;
        host.CoalesceMaxTicks = long.MaxValue / 4;
        _ = host.TakeStreamCommitReasons();
        var limit = MetalV2Diagnostics.CoalesceMaxSubmissions;

        host.NoteStreamSubmission(1, 5);
        var commitsAt = new List<int>();
        for (var flush = 1; flush <= 20; flush++)
        {
            _ = host.EnsureComputeEncoder();
            ((ICommandStreamHost)host).Flush();
            if (host.TakeStreamCommitReasons() is { Length: > 0 } reasons)
            {
                Assert.Equal("stream-submissions:1", reasons);
                commitsAt.Add(flush);
            }
        }

        output.WriteLine($"count_submissions={countSubmissions} commits_at=[{string.Join(",", commitsAt)}] uncounted={host.TakeSliceFlushesNotCounted()}");
        Assert.Equal(countSubmissions ? [] : [limit, 2 * limit], commitsAt);

        if (!countSubmissions)
        {
            return;
        }

        // The open buffer holds submission 5 of queue 1. Queue 2 runs, then queue 1's submission 5 resumes: not counted
        // again. Then distinct submissions until the limit.
        _ = host.EnsureComputeEncoder();
        host.NoteStreamSubmission(2, 40);
        ((ICommandStreamHost)host).Flush();
        host.NoteStreamSubmission(1, 5);
        ((ICommandStreamHost)host).Flush();
        Assert.Equal(string.Empty, host.TakeStreamCommitReasons());
        var counted = 2;
        var submission = 100UL;
        while (counted < limit - 1)
        {
            host.NoteStreamSubmission(1, submission++);
            ((ICommandStreamHost)host).Flush();
            counted++;
            Assert.Equal(string.Empty, host.TakeStreamCommitReasons());
        }

        host.NoteStreamSubmission(1, submission);
        ((ICommandStreamHost)host).Flush();
        Assert.Equal("stream-submissions:1", host.TakeStreamCommitReasons());
        host.FlushCommandBuffer();
    }

    // The age limit reached with two buffers in flight holds the commit; with one, it commits ("stream-age").
    [Theory]
    [InlineData(2UL, true, "")]
    [InlineData(1UL, true, "stream-age:1")]
    [InlineData(2UL, false, "stream-age:1")]
    public void AnAgeCommitWithABufferQueuedOnTheGpuWaits(ulong inFlight, bool hold, string expected)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        host.AssumeStreamBusy = true;
        host.HoldFlushForPass = false;
        host.HoldAgeWhileGpuQueued = hold;
        host.AssumeBuffersInFlight = inFlight;
        host.CoalesceMaxTicks = 0;
        _ = host.TakeStreamCommitReasons();
        _ = host.TakeQueuedGpuHeldCommits();

        _ = host.EnsureComputeEncoder();
        host.NoteStreamSubmission(1, 1);
        ((ICommandStreamHost)host).Flush();

        Assert.Equal(expected, host.TakeStreamCommitReasons());
        Assert.Equal(expected.Length == 0 ? 1L : 0L, host.TakeQueuedGpuHeldCommits());
        host.FlushCommandBuffer();
    }

    // What a left-out repeat would have done: a barrier and release right after a barrier and release, with nothing
    // between, ends no pass, opens or closes no encoder, and changes no pixel of a draw before and after it.
    [Fact]
    public void ARepeatedBarrierAndReleaseChangesNothing()
    {
        if (!RequireDevice()) return;
        var once = Draws(repeats: 1);
        var thrice = Draws(repeats: 3);
        output.WriteLine($"once: passes={once.Passes} encoder_after={once.EncoderOpen}; thrice: passes={thrice.Passes} encoder_after={thrice.EncoderOpen}");
        Assert.Equal(once.Passes, thrice.Passes);
        Assert.Equal(once.EncoderOpen, thrice.EncoderOpen);
        Assert.Equal(once.Pixels, thrice.Pixels);

        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        var encoder = host.EnsureComputeEncoder();
        ((ICommandStreamHost)host).OrderShaderWrites(barrier: true, release: true);
        var afterFirst = (host.ComputeEncoderOpen, host.RenderPassSerial);
        ((ICommandStreamHost)host).OrderShaderWrites(barrier: true, release: true);
        ((ICommandStreamHost)host).OrderShaderWrites(barrier: false, release: true);
        Assert.Equal(afterFirst, (host.ComputeEncoderOpen, host.RenderPassSerial));
        Assert.Equal(encoder, host.EnsureComputeEncoder());
        host.FlushCommandBuffer();
    }

    private const uint Width = 64;
    private const uint Height = 8;
    private const ulong Address = MetalPassRig.GuestBase + 0x10000;

    private (byte[] Pixels, long Passes, bool EncoderOpen) Draws(int repeats)
    {
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        var formats = new[] { GpuFormat.R8G8B8A8Unorm };
        var red = rig.Pipeline(formats, ["1.0f, 0.0f, 0.0f, 1.0f"], -1f, 0f);
        var green = rig.Pipeline(formats, ["0.0f, 1.0f, 0.0f, 1.0f"], 0f, 1f);
        var target = rig.MakeTarget(Address, GpuFormat.R8G8B8A8Unorm, Width, Height);
        var first = host.RenderPassSerial;
        using (host.BeginPreparation())
        {
            rig.Draw(red, [target]);
        }

        for (var repeat = 0; repeat < repeats; repeat++)
        {
            ((ICommandStreamHost)host).OrderShaderWrites(barrier: true, release: true);
        }

        var encoderOpen = host.RenderEncoderOpen;
        using (host.BeginPreparation())
        {
            rig.Draw(green, [target]);
            host.EndRendering();
        }

        var passes = host.RenderPassSerial - first;
        host.FlushCommandBuffer();
        return (rig.Read(Address, Width * Height * 4), passes, encoderOpen);
    }

    // A deferred flush owes a commit, then the command thread stays busy with slices that post nothing: the worker's
    // passes run no item. The park is bounded by what is left of the age limit, the first pass after the limit commits
    // ("stream-overdue"), and a commit held for a buffer queued on the GPU parks 1 ms at a time and commits on the first
    // pass after the GPU is down to one buffer. Before, the overdue check ran only after a pass that ran an item.
    [Fact]
    public void AnOwedCommitIsMadeByAPassThatRanNoItem()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        host.AssumeStreamBusy = true;
        host.HoldFlushForPass = false;
        host.HoldAgeWhileGpuQueued = true;
        host.AssumeBuffersInFlight = 1;
        host.CoalesceMaxTicks = long.MaxValue / 4;
        _ = host.TakeStreamCommitReasons();
        _ = host.TakeQueuedGpuHeldCommits();

        // Nothing owed: the park is what the worker asked for.
        Assert.Equal(100, host.CommandThreadParkMilliseconds(100));

        _ = host.EnsureComputeEncoder();
        host.NoteStreamSubmission(1, 1);
        ((ICommandStreamHost)host).Flush();
        Assert.Equal(string.Empty, host.TakeStreamCommitReasons());

        // Owed, far from the limit: the full park. Then a limit 5 ms away: at most 5 ms.
        Assert.Equal(100, host.CommandThreadParkMilliseconds(100));
        host.CoalesceMaxTicks = System.Diagnostics.Stopwatch.Frequency / 200;
        Assert.InRange(host.CommandThreadParkMilliseconds(100), 1, 5);
        host.FinishCommandThreadBatch(ran: 0);
        Assert.Equal(string.Empty, host.TakeStreamCommitReasons());

        // Past the limit with a buffer queued behind the running one: held, the park is 1 ms.
        host.CoalesceMaxTicks = 0;
        host.AssumeBuffersInFlight = 2;
        Assert.Equal(1, host.CommandThreadParkMilliseconds(100));
        host.FinishCommandThreadBatch(ran: 0);
        Assert.Equal(string.Empty, host.TakeStreamCommitReasons());
        Assert.Equal(1L, host.TakeQueuedGpuHeldCommits());

        // The GPU is down to one buffer: the next pass that ran nothing commits.
        host.AssumeBuffersInFlight = 1;
        host.FinishCommandThreadBatch(ran: 0);
        Assert.Equal("stream-overdue:1", host.TakeStreamCommitReasons());
        Assert.Equal(100, host.CommandThreadParkMilliseconds(100));
        host.FlushCommandBuffer();
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("The flush rule is checked on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
