// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A label the CPU polls says the command processor's stores before it have landed: a guest that zeroes a slot, submits
// WRITE_DATA into it and an end-of-pipe label after it, and reads the slot once the label is in must read what the GPU
// wrote. Copies of one blit encoder, and copies behind a device-only event, reach memory the CPU reads in no fixed order:
// the gpuflip synthetic guest saw its label while all four WRITE_DATA words still held its own zeros, and the words
// 2 ms later. So a label recorded after a store whose bytes no CPU-visible barrier has published yet lands behind one.
public sealed unsafe partial class MetalEndOfPipeOrderTests
{
    private const ulong Slot = GuestBase + 0x3000;

    private static byte[] SlotWords(uint frame) =>
        MemoryMarshal.AsBytes<uint>([0xC0DE0000u | frame, frame, ~frame, 0x600DF00Du ^ frame]).ToArray();

    private static void AssertSlot(Rig rig, uint frame)
    {
        var words = MemoryMarshal.Cast<byte, uint>(SlotWords(frame));
        for (var index = 0; index < words.Length; index++)
        {
            Assert.Equal(words[index], rig.Backing.Read32(Slot + (ulong)index * sizeof(uint)));
        }
    }

    // gpuflip's frame: a plain WRITE_DATA, then a label with no cache action, held to the commit together. The write
    // lands behind the device-only event as before; the label lands after it, behind the event the CPU observes.
    [Fact]
    public void ALabelAfterAPlainCommandProcessorWriteLandsBehindABarrierTheCpuObserves()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        Assert.True(host.LabelsAtCommit);
        Assert.True(host.CpWritesDeviceOrdered);
        _ = host.TakeLabelBarriers();
        _ = host.TakeLabelBarrierKinds();

        host.RecordCommandProcessorWrite(Slot, SlotWords(7), "WRITE_DATA", causal: false);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 0xEE11000000000008UL));
        Assert.Equal(2, host.DeferredLabelCopyCount);

        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 1, 1, 0, 0 }, host.TakeLabelBarrierKinds());
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        AssertSlot(rig, 7);
        Assert.Equal(0xEE11000000000008UL, rig.Backing.Read64(WindowedLabel));
    }

    // Labels with no store before them keep the device-only event: the CPU-visible one is paid only where a store is owed.
    [Fact]
    public void LabelsWithNoStoreBeforeThemKeepTheDeviceOnlyBarrier()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeLabelBarrierKinds();

        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 1));
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, LaterLabel, 2));

        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 0, 1, 0, 0 }, host.TakeLabelBarrierKinds());
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        Assert.Equal(1UL, rig.Backing.Read64(WindowedLabel));
        Assert.Equal(2UL, rig.Backing.Read64(LaterLabel));
    }

    // A plain write recorded while a compute encoder is open lands there at once, as a dispatch. A label recorded after it
    // is not folded into that encoder (a dispatch's stores are not published for the CPU there either): it lands behind
    // the CPU-visible event.
    [Fact]
    public void ALabelAfterAWriteLandedInTheComputeEncoderIsNotFoldedAndTakesTheCpuBarrier()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        Assert.True(host.CpWritesInEncoder);
        _ = host.TakeLabelBarrierKinds();

        _ = host.EnsureComputeEncoder();
        var inEncoder = host.CpWritesEncodedInEncoder;
        host.RecordCommandProcessorWrite(Slot, SlotWords(3), "WRITE_DATA", causal: false);
        Assert.Equal(inEncoder + 1, host.CpWritesEncodedInEncoder);
        Assert.Equal(0, host.DeferredLabelCopyCount);
        var folded = host.LabelsFolded;
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 4));
        host.OrderAfterDeferredCopies(WindowedLabel, 8, MetalRenderHost.LabelLandCause.BindRead);
        Assert.Equal(folded, host.LabelsFolded);

        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 1, 0, 0, 0 }, host.TakeLabelBarrierKinds());
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        AssertSlot(rig, 3);
        Assert.Equal(4UL, rig.Backing.Read64(WindowedLabel));
    }

    // A label a later copy of the same batch writes over cannot move behind the batch (the later copy must win), so the
    // batch is cut in stream order instead: the store, then the barrier, then the label and the copy over it.
    [Fact]
    public void ALabelALaterCopyWritesOverIsCutInStreamOrderNotMoved()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeLabelBarrierKinds();

        host.RecordCommandProcessorWrite(Slot, SlotWords(9), "WRITE_DATA", causal: false);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 1));
        host.RecordCommandProcessorWrite(WindowedLabel, BitConverter.GetBytes(0xC0DEUL), "WRITE_DATA", causal: false);
        Assert.Equal(3, host.DeferredLabelCopyCount);

        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 1, 1, 0, 0 }, host.TakeLabelBarrierKinds());
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        AssertSlot(rig, 9);
        Assert.Equal(0xC0DEUL, rig.Backing.Read64(WindowedLabel));
    }

    // COPY_DATA / DMA_DATA between guest ranges and DMA fills land as transfers outside the held list (a blit, or a dispatch
    // in the open compute encoder); a label after one is not folded and lands behind the CPU-visible event too.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void ALabelAfterAGuestCopyOrFillTakesTheCpuBarrier(bool fill, bool inEncoder)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.CopiesShareCompute = inEncoder;
        host.FillsShareCompute = inEncoder;
        const ulong source = GuestBase + 0x4000;
        Assert.True(rig.Backing.TryWrite(source, SlotWords(5)));
        Assert.True(rig.Backing.TryWrite(Slot, new byte[16]));
        _ = host.TakeLabelBarrierKinds();
        if (inEncoder)
        {
            _ = host.EnsureComputeEncoder();
        }

        if (fill)
        {
            host.FillBufferInOrder(Slot, 16, 0x5A5A5A5A);
        }
        else
        {
            host.CopyBufferInOrder(Slot, source, 16);
        }

        var folded = host.LabelsFolded;
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 6));
        host.FlushCommandBuffer();
        Assert.Equal(folded, host.LabelsFolded);
        // A 16-byte fill is a held copy the CPU sees behind a shared event of its own; the label then takes another.
        Assert.Equal(fill ? 2L : 1L, host.TakeLabelBarrierKinds()[0]);
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        if (fill)
        {
            Assert.Equal(0x5A5A5A5Au, rig.Backing.Read32(Slot + 12));
        }
        else
        {
            AssertSlot(rig, 5);
        }

        Assert.Equal(6UL, rig.Backing.Read64(WindowedLabel));
    }

    // A CPU-visible barrier publishes what came before it: the next label with no store between keeps the device event.
    [Fact]
    public void AfterTheCpuBarrierTheNextLabelKeepsTheDeviceOnlyEvent()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeLabelBarrierKinds();

        host.RecordCommandProcessorWrite(Slot, SlotWords(2), "WRITE_DATA", causal: false);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 1));
        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 1, 1, 0, 0 }, host.TakeLabelBarrierKinds());

        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, LaterLabel, 2));
        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 0, 1, 0, 0 }, host.TakeLabelBarrierKinds());
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        AssertSlot(rig, 2);
        Assert.Equal(2UL, rig.Backing.Read64(LaterLabel));
    }

    // Unset, the device-only wait is used only where the CPU still sees every earlier store ahead of the label: before 27.3.
    [Theory]
    [InlineData(null, false, true)]
    [InlineData(null, true, false)]
    [InlineData("", true, false)]
    [InlineData("1", true, true)]
    [InlineData("0", false, false)]
    public void TheDeviceWaitIsTheDefaultOnlyWhereItKeepsTheOrder(string? value, bool losesOrder, bool expected) =>
        Assert.Equal(expected, MetalRenderHost.CpuBarrierWaitsOnDeviceBy(value, losesOrder));

    // A CPU-visible label barrier signals its shared event and waits on it, or (SHARPEMU_METAL_V2_LABEL_BARRIER_DEVICE_WAIT)
    // on a device-only event signalled after it instead, which macOS 27.3 no longer orders for the CPU
    // (TheCpuVisibleBarrierKeepsEveryEarlierStoreAheadOfTheLabel). Both land the same bytes and count the same label_barrier
    // kinds; label_barrier_wait says which wait each one took.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACpuVisibleBarrierWaitsOnTheEventItsSwitchNames(bool waitOnDevice)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.CpuBarrierWaitsOnDevice = waitOnDevice;
        _ = host.TakeLabelBarrierKinds();
        _ = host.TakeCpuBarrierWaits();

        host.RecordCommandProcessorWrite(Slot, SlotWords(11), "WRITE_DATA", causal: true);
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, WindowedLabel, 0xAB));
        host.FlushCommandBuffer();
        Assert.Equal(new long[] { 2, 0, 0, 0 }, host.TakeLabelBarrierKinds());
        Assert.Equal(waitOnDevice ? new long[] { 0, 2 } : new long[] { 2, 0 }, host.TakeCpuBarrierWaits());
        WaitForGpu(host, host.LastWorkSerial);
        WaitForCompletions(host);
        AssertSlot(rig, 11);
        Assert.Equal(0xABUL, rig.Backing.Read64(WindowedLabel));
    }
}
