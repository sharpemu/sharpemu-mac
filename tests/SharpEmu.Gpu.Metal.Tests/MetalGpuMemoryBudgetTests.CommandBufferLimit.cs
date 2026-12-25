// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The worker at the main queue's command buffer limit while the GPU stands still. The GPU is held by a buffer that waits
// for an event of the test; a timer signals it whatever the test does, well before macOS would end the wait as a GPU
// timeout (about 5 s), and the rig signals it again when it is disposed.
public sealed unsafe partial class MetalGpuMemoryBudgetTests
{
    private const int QueueBuffers = 8;
    private const int HostLimit = QueueBuffers - MetalCommandBufferSlots.Reserve;
    private const int GateSafetyMs = 3000;

    // Left to Metal (limit 0, as before the host had its own limit) the worker sits in -commandBuffer, which a stop
    // cannot end: that row holds the old behaviour, and is what the first one did until the worker waited itself.
    [Theory]
    [InlineData(HostLimit, false)]
    [InlineData(HostLimit, true)]
    [InlineData(0, false)]
    public void AStopReachesAWorkerThatWaitsForACommandBuffer(int limit, bool metal4)
    {
        if (!RequireDevice() || SkipWithoutMetal4(metal4)) return;
        using var rig = new Rig(Device.Value, QueueBuffers, metal4);
        var host = rig.Host;
        host.CommandBufferLimit = limit;
        var gate = rig.HoldQueue();
        using var safety = SignalAfter(gate, GateSafetyMs);
        // The holding buffer takes one of Metal's; the host does not know of it.
        var room = limit == 0 ? QueueBuffers - 1 : limit;
        for (var submission = 0; submission < room; submission++)
        {
            Assert.True(host.IsRecording);
            host.FlushCommandBuffer();
        }

        var worker = Task.Run(() => host.IsRecording);
        Assert.False(worker.Wait(200), "The worker opened a command buffer past the limit.");
        var report = string.Join('\n', host.DescribeStall());
        output.WriteLine(report);
        Assert.Contains($"in_flight: unfinished={room} limit={limit} ", report);
        Assert.Contains("worker=[waiting for a command buffer for ", report);

        host.Completions.CancelWaits();
        var stopped = worker.Wait(1000);
        host.Completions.ResumeWaits();
        Assert.Equal(limit != 0, stopped);
        Assert.Equal(limit != 0 ? 1L : 0L, host.CommandBufferWaits.Cut);

        MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
        Assert.True(worker.Wait(5000), "The worker did not go on once the GPU did.");
        host.FlushAndWaitForGpu();
        Assert.Equal(0L, host.Completions.FailedSubmissions);
        AssertNothingInFlight(host);

        // The next buffer lets go of the finished ones, with a limit or without.
        Assert.True(host.IsRecording);
        Assert.Equal(0, host.TrackedCommandBuffers);
    }

    // A Metal 4 queue has no limit of its own: without the host's the worker goes on past any.
    [Fact]
    public void AMetal4QueueLeavesTheLimitToTheHost()
    {
        if (!RequireDevice() || SkipWithoutMetal4(metal4: true)) return;
        using var rig = new Rig(Device.Value, QueueBuffers, metal4: true);
        var host = rig.Host;
        host.CommandBufferLimit = 0;
        var gate = rig.HoldQueue();
        using var safety = SignalAfter(gate, GateSafetyMs);
        const int Submissions = 3 * QueueBuffers;
        var worker = Task.Run(() =>
        {
            for (var submission = 0; submission < Submissions; submission++)
            {
                Assert.True(host.IsRecording);
                host.FlushCommandBuffer();
            }
        });
        Assert.True(worker.Wait(GateSafetyMs / 2), "The worker waited for a command buffer.");
        Assert.StartsWith($"in_flight: unfinished={Submissions} limit=0 ", host.DescribeInFlight().First());

        MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
        host.FlushAndWaitForGpu();
        AssertNothingInFlight(host);
        Assert.Equal(0L, host.Completions.FailedSubmissions);
        Assert.Equal(0L, host.CommandBufferWaits.Waits);
    }

    // Many times the limit, with the GPU held at first: the wait is reported while it lasts, ends with the GPU's
    // progress, and every submission's label lands.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SubmissionsPastTheLimitWaitForTheGpuAndGoOnWithIt(bool metal4)
    {
        if (!RequireDevice() || SkipWithoutMetal4(metal4)) return;
        using var rig = new Rig(Device.Value, QueueBuffers, metal4);
        var host = rig.Host;
        host.CommandBufferLimit = HostLimit;
        host.CommandBufferStallReportMilliseconds = 100;
        var gate = rig.HoldQueue();
        using var release = SignalAfter(gate, 500);
        const int Submissions = 6 * QueueBuffers;
        for (var submission = 1; submission <= Submissions; submission++)
        {
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, Label, (ulong)submission));
            host.FlushCommandBuffer();
        }

        host.FlushAndWaitForGpu();
        WaitForCompletions(host);
        var (waits, cut, stalls) = host.CommandBufferWaits;
        output.WriteLine($"waits={waits} cut={cut} stalls={stalls}");
        Assert.True(waits > 0, "The worker never reached the limit.");
        Assert.Equal(0L, cut);
        Assert.Equal(1L, stalls);
        Assert.Equal((ulong)Submissions, rig.Backing.Read64(Label));
        Assert.Equal(0L, host.Completions.FailedSubmissions);
    }

    // What the stall report says of the oldest buffer: how far Metal got with it, and how many of its barriers the GPU has
    // passed. The report is read by another thread than the worker, which may be stuck.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheStallReportSaysWhatTheOldestCommandBuffersAreAt(bool metal4)
    {
        if (!RequireDevice() || SkipWithoutMetal4(metal4)) return;
        using var rig = new Rig(Device.Value, QueueBuffers, metal4);
        var host = rig.Host;
        var gate = rig.HoldQueue();
        using var safety = SignalAfter(gate, GateSafetyMs);
        var serials = new ulong[2];
        for (var submission = 0; submission < serials.Length; submission++)
        {
            _ = host.EnsureComputeEncoder();
            serials[submission] = host.SubmissionSerial;
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.WriteBack64, 1, Label, 7));
            host.FlushCommandBuffer();
        }

        var held = string.Join('\n', host.DescribeStall());
        output.WriteLine(held);
        Assert.Contains($"in_flight: unfinished=2 limit={MetalRenderHost.DefaultCommandBufferLimit} queue_limit=64 " +
            "worker=[not waiting for a command buffer]", held);
        var oldest = held.Split('\n').Single(line => line.StartsWith("in_flight[0]: ", StringComparison.Ordinal));
        Assert.Contains($"serial={serials[0]} kind=submission status=[", oldest);
        Assert.Contains(metal4 ? "gpu_started=unknown" : "gpu_started=no", oldest);
        Assert.Contains("cpu_barriers=[passed=0 of=1 ", oldest);
        Assert.Contains($"in_flight[1]: serial={serials[1]} ", held);
        Assert.Contains("memory: device_mb=", held);

        MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1);
        host.FlushAndWaitForGpu();
        AssertNothingInFlight(host);
        Assert.Equal(0L, host.Completions.FailedSubmissions);
    }

    // The handler records a failure at once; the worker's own count follows when it runs, which a stuck one does not.
    [Fact]
    public void TheStallReportCountsAFailureTheWorkerHasNotSeen()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        ulong failed = 0;
        host.SubmissionFailureInjection = serial => (failed = serial) == serial ? MetalCompletionQueue.OutOfMemoryErrorCode : 0;
        Assert.True(host.IsRecording);
        host.FlushCommandBuffer();
        host.SubmissionFailureInjection = null;
        Assert.Contains(" failed=0", host.DescribeStall().First());
        host.Completions.RecordFinished(failed, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory");
        Assert.Contains(" failed=1", host.DescribeStall().First());
    }

    [Theory]
    [InlineData(null, MetalRenderHost.DefaultCommandBufferLimit)]
    [InlineData("", MetalRenderHost.DefaultCommandBufferLimit)]
    [InlineData("many", MetalRenderHost.DefaultCommandBufferLimit)]
    [InlineData("-1", MetalRenderHost.DefaultCommandBufferLimit)]
    [InlineData("0", 0)]
    [InlineData("1", 2)]
    [InlineData("16", 16)]
    [InlineData("64", MetalRenderHost.DefaultCommandBufferLimit)]
    public void TheCommandBufferLimitStaysBelowMetals(string? configured, int expected) =>
        Assert.Equal(expected, MetalRenderHost.ParseCommandBufferLimit(configured));

    // Metal marks a buffer completed a moment after the event signal at its end, which is what the host waits for.
    private static void AssertNothingInFlight(MetalRenderHost host)
    {
        _ = SpinWait.SpinUntil(() => Report().StartsWith("in_flight: unfinished=0 ", StringComparison.Ordinal), 5000);
        Assert.StartsWith("in_flight: unfinished=0 ", Report());

        string Report() => host.DescribeInFlight().First();
    }

    private bool SkipWithoutMetal4(bool metal4)
    {
        if (!metal4 || Metal4Native.IsSupportedBy(Device.Value)) return false;
        output.WriteLine("This device or macOS has no Metal 4; skipped.");
        return true;
    }

    private static Timer SignalAfter(nint gate, int milliseconds) =>
        new(_ => MetalV2Native.SendVoidValue64(gate, SelSetSignaledValue, 1), null, milliseconds, Timeout.Infinite);
}
