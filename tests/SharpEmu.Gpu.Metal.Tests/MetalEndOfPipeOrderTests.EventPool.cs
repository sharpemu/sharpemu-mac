// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed unsafe partial class MetalEndOfPipeOrderTests
{
    // Each round is a command buffer whose CPU-visible label lands behind a shared-event barrier (and its device-event
    // wait). With the pool, the buffers after the first reuse the events a completed buffer used, their values going on
    // from the last one signalled: the labels land with the values written, in every round, and the GPU never waits for
    // a value nobody signals (the waits would hang the buffer). Without it, every buffer makes new events.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LabelBarrierEventsAreReusedOnlyAfterTheirBufferCompletedAndLabelsStillLand(bool pool)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.LabelEventPool = pool;
        // With the device-event wait a buffer takes both kinds of event.
        host.CpuBarrierWaitsOnDevice = true;
        const int Rounds = 6;
        _ = host.TakeLabelEventCounts();
        for (var round = 1; round <= Rounds; round++)
        {
            _ = host.EnsureComputeEncoder();
            // Two landings per buffer: the event's value moves within a buffer as well.
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.WriteBack64, 1, WindowedLabel, (ulong)round));
            host.OrderAfterDeferredCopies(WindowedLabel, 8);
            _ = host.EnsureComputeEncoder();
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.WriteBack64, 1, LaterLabel, (ulong)round * 10));
            host.FlushCommandBuffer();
            WaitForGpu(host, host.LastWorkSerial);
            WaitForCompletions(host);
            Assert.Equal((ulong)round, rig.Backing.Read64(WindowedLabel));
            Assert.Equal((ulong)round * 10, rig.Backing.Read64(LaterLabel));
        }

        var (made, reused) = host.TakeLabelEventCounts();
        output.WriteLine($"pool={pool} made={made} reused={reused}");
        // One shared and one device event a buffer.
        Assert.Equal(2L * Rounds, made + reused);
        Assert.Equal(pool ? 2L : 2L * Rounds, made);
    }

    // Metal can allocate a new command buffer at the address of one that completed. The barrier events must still be
    // taken anew for it (and retired with its own serial): kept, they would be retired later with the completed
    // buffer's serial, go back to the pool at once and be handed to the next buffer while this one still runs on them.
    [Fact]
    public void ABufferAtACompletedBuffersAddressTakesItsOwnBarrierEvents()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.LabelEventPool = true;
        host.CpuBarrierWaitsOnDevice = true;

        _ = host.EnsureComputeEncoder();
        var first = host.SubmissionSerial;
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.WriteBack64, 1, WindowedLabel, 1));
        host.FlushCommandBuffer();
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        Assert.Equal(first, host.LabelBarrierSerials.Label);
        Assert.Equal(first, host.LabelBarrierSerials.Device);

        _ = host.EnsureComputeEncoder();
        var second = host.SubmissionSerial;
        Assert.NotEqual(first, second);
        host.AliasLabelBarrierBuffersForTest();
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.WriteBack64, 1, WindowedLabel, 2));
        host.FlushCommandBuffer();
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        Assert.Equal(2UL, rig.Backing.Read64(WindowedLabel));
        Assert.Equal(second, host.LabelBarrierSerials.Label);
        Assert.Equal(second, host.LabelBarrierSerials.Device);
    }
}
