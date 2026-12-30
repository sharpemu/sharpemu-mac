// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A guest submission's own command buffer behind a present (MetalRenderHost.AfterPresent.cs): its labels land with it
/// and not with the submissions gathered after it. Device work is behind the exclusive device gate.
/// </summary>
public sealed class MetalAfterPresentTests(ITestOutputHelper output)
{
    private const ulong Label = MetalPassRig.GuestBase + 0x8000;
    private const ulong LaterLabel = MetalPassRig.GuestBase + 0x9000;
    private const ulong Value = 0x1234_5678_9ABC_DEF0;

    [Theory]
    // A flushed buffer with labels, another submission beginning, no pass open, the present still queued: its own buffer.
    [InlineData(true, true, false, false, 1UL, true, 0, true)]
    [InlineData(true, true, false, false, 1UL, true, MetalRenderHost.MaxSubmissionBuffersAfterPresent - 1, true)]
    // Off, not flushed, the same submission resumed, a pass open, no labels, the present done, the bound reached: gathered.
    [InlineData(false, true, false, false, 1UL, true, 0, false)]
    [InlineData(true, false, false, false, 1UL, true, 0, false)]
    [InlineData(true, true, true, false, 1UL, true, 0, false)]
    [InlineData(true, true, false, true, 1UL, true, 0, false)]
    [InlineData(true, true, false, false, 0UL, true, 0, false)]
    [InlineData(true, true, false, false, 1UL, false, 0, false)]
    [InlineData(true, true, false, false, 1UL, true, MetalRenderHost.MaxSubmissionBuffersAfterPresent, false)]
    public void ASubmissionHasItsOwnBufferOnlyWhileAPresentIsQueued(
        bool enabled, bool flushed, bool same, bool passOpen, ulong labels, bool presentQueued, int made, bool expected) =>
        Assert.Equal(expected, MetalRenderHost.SubmissionBeginsItsOwnBuffer(enabled, flushed, same, passOpen, labels, presentQueued, made));

    // Submission 1 writes a label and flushes; submission 2 begins and writes another, and its buffer stays open. With the
    // rule the first label is in guest memory once the GPU is done with what was committed; without it nothing was.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALabelLandsWithItsOwnSubmissionBehindAPresent(bool enabled)
    {
        if (!RequireDevice()) return;
        using var rig = Rig(enabled, presentQueued: true);
        var host = rig.Host;
        var before = ReadLabel(rig, Label);
        var committed = host.LastWorkSerial;

        Submission(host, 1, Label);
        host.BeginSliceOnWorker(0, 2);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, LaterLabel, Value));

        Assert.Equal(enabled ? "stream-after-present:1" : string.Empty, host.TakeStreamCommitReasons());
        if (enabled)
        {
            WaitFor(host, committed + 1);
            Assert.Equal(Value, ReadLabel(rig, Label));
        }
        else
        {
            Assert.Equal(before, ReadLabel(rig, Label));
        }

        Assert.NotEqual(Value, ReadLabel(rig, LaterLabel));
        host.FlushAndWaitForGpu();
        Assert.Equal(Value, ReadLabel(rig, Label));
        Assert.Equal(Value, ReadLabel(rig, LaterLabel));
    }

    // A submission that waited on a label and goes on is not cut in two.
    [Fact]
    public void AResumedSubmissionStaysInItsBuffer()
    {
        if (!RequireDevice()) return;
        using var rig = Rig(enabled: true, presentQueued: true);
        Submission(rig.Host, 1, Label);
        rig.Host.BeginSliceOnWorker(0, 1);
        Assert.Equal(string.Empty, rig.Host.TakeStreamCommitReasons());

        // The same number on another queue is another submission.
        ((ICommandStreamHost)rig.Host).Flush();
        rig.Host.BeginSliceOnWorker(7, 1);
        Assert.Equal("stream-after-present:1", rig.Host.TakeStreamCommitReasons());
        rig.Host.FlushAndWaitForGpu();
    }

    // Read from the serials: before any present, and once the present has completed, submissions are gathered. The bound
    // holds for one present and starts again with the next.
    [Fact]
    public void TheRuleEndsWithThePresentAndItsBoundIsPerPresent()
    {
        if (!RequireDevice()) return;
        using var rig = Rig(enabled: true, presentQueued: null);
        var host = rig.Host;
        Submission(host, 1, Label);
        host.BeginSliceOnWorker(0, 2);
        Assert.Equal(string.Empty, host.TakeStreamCommitReasons());

        host.FlushCommandBuffer(MetalRenderHost.MetalFlushCause.Present);
        host.FlushAndWaitForGpu();
        Submission(host, 3, Label);
        host.BeginSliceOnWorker(0, 4);
        Assert.Equal(string.Empty, host.TakeStreamCommitReasons());

        host.AssumePresentQueued = true;
        const int bound = MetalRenderHost.MaxSubmissionBuffersAfterPresent;
        Assert.Equal(bound, CommitsOf(host, 100, bound + 5));
        Submission(host, 200, Label);
        host.FlushCommandBuffer(MetalRenderHost.MetalFlushCause.Present);
        Assert.Equal(3, CommitsOf(host, 300, 4));
        host.FlushAndWaitForGpu();
    }

    [Fact]
    public void TheRuleFollowsItsLiveSwitch()
    {
        if (!RequireDevice()) return;
        var live = LiveSwitches.SubmissionBuffersAfterPresent;
        var previous = live.Value;
        try
        {
            using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
            foreach (var mode in new[] { 0, 1 })
            {
                live.SetNow(mode);
                Assert.Equal(mode != 0, rig.Host.SubmissionBuffersAfterPresent);
            }
        }
        finally
        {
            live.SetNow(previous);
        }
    }

    // This many submissions with a label each, and how many buffers the rule committed between them.
    private static int CommitsOf(MetalRenderHost host, ulong first, int submissions)
    {
        for (var index = 0; index < submissions; index++)
        {
            Submission(host, first + (ulong)index, Label);
        }

        var reasons = host.TakeStreamCommitReasons();
        const string name = "stream-after-present:";
        return reasons.StartsWith(name, StringComparison.Ordinal) ? int.Parse(reasons.AsSpan(name.Length)) : 0;
    }

    private static void Submission(MetalRenderHost host, ulong submission, ulong label)
    {
        host.BeginSliceOnWorker(0, submission);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, label, Value));
        ((ICommandStreamHost)host).Flush();
    }

    private static MetalPassRig Rig(bool enabled, bool? presentQueued)
    {
        var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        // No other limit commits: the stream always has more, and neither age, count nor a dry GPU ends the buffer.
        host.AssumeStreamBusy = true;
        host.CoalesceMaxTicks = long.MaxValue / 4;
        host.CommitWantedWhenGpuDry = 0;
        host.CountsGuestSubmissions = true;
        host.SubmissionBuffersAfterPresent = enabled;
        host.AssumePresentQueued = presentQueued;
        _ = host.TakeStreamCommitReasons();
        return rig;
    }

    private static ulong ReadLabel(MetalPassRig rig, ulong address) => BitConverter.ToUInt64(rig.ReadRaw(address, sizeof(ulong)));

    private static void WaitFor(MetalRenderHost host, ulong serial)
    {
        Assert.True(SpinWait.SpinUntil(() => host.CompletedSerial >= serial, TimeSpan.FromSeconds(10)), $"serial {serial} never completed");
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("The buffers behind a present are checked on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
