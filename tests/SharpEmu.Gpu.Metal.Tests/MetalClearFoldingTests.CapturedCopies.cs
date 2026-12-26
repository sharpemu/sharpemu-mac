// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A command-processor copy (DMA_DATA) whose source nothing on the GPU still writes: a read of its destination takes the
/// bytes it will write, as they were when the copy was recorded, without waiting for the submission. The copy itself runs on
/// the GPU as before, and any later write over the bytes makes the read wait again.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private const ulong UploadRing = GuestBase + 0x30000;
    private const ulong ConstantTable = GuestBase + 0x31000;
    private const ulong ConstantTableBytes = 0x118;

    private static uint UploadWord(ulong offset) => 0xA000u + (uint)(offset / sizeof(uint));

    // Different bytes in the ring and the table, then the copy, recorded and not committed.
    private static ulong RecordTableCopy(Rig rig, ulong bytes = ConstantTableBytes)
    {
        for (var offset = 0UL; offset < bytes; offset += sizeof(uint))
        {
            rig.WriteBacking32(UploadRing + offset, UploadWord(offset));
            rig.WriteBacking32(ConstantTable + offset, 0x0BAD0BADu);
        }

        rig.Host.CopyBufferInOrder(ConstantTable, UploadRing, bytes);
        return rig.Host.SubmissionSerial;
    }

    private static void AssertNothingWaited(MetalRenderHost host, ulong serial)
    {
        Assert.Equal(serial, host.SubmissionSerial);
        Assert.True(host.CompletedSerial < serial, "a read waited for the copy");
        Assert.Equal(0L, host.HostGpuWaits);
    }

    [Fact]
    public void AReadOfACommandProcessorCopysDestinationTakesTheCopiedBytesWithoutWaiting()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var serial = RecordTableCopy(rig);
        Assert.Equal(1, host.PendingCopyCount);

        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        Assert.Equal(UploadWord(0x40), word);
        Assert.True(host.TryReadCleanGuestWord(ConstantTable + 0xE4, out var clean));
        Assert.Equal(UploadWord(0xE4), clean);
        // A whole run of the table, as a level of descriptor words is read.
        var table = new byte[ConstantTableBytes];
        foreach (var cleanRun in new[] { false, true })
        {
            Array.Clear(table);
            Assert.True(host.TryReadResidentGuestBytes(ConstantTable, table, cleanRun));
            for (var offset = 0; offset < table.Length; offset += sizeof(uint))
            {
                Assert.Equal(UploadWord((ulong)offset), BitConverter.ToUInt32(table, offset));
            }
        }

        // The device keeps none of its words: the CPU knows them (DeviceDataLoads).
        Assert.False(host.DataWritePending!(ConstantTable + 0x40));
        AssertNothingWaited(host, serial);
        Assert.Equal(0x0BAD0BADu, rig.ReadBacking32(ConstantTable + 0x40));

        // The copy still lands, and memory answers from then on, whatever the guest writes there.
        host.FlushAndWaitForGpu();
        Assert.Equal(0, host.PendingCopyCount);
        for (var offset = 0UL; offset < ConstantTableBytes; offset += sizeof(uint))
        {
            Assert.Equal(UploadWord(offset), rig.ReadBacking32(ConstantTable + offset));
        }

        rig.WriteBacking32(ConstantTable + 0x40, 0x5EC0DD00);
        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out word));
        Assert.Equal(0x5EC0DD00u, word);
    }

    // The ring is written for the next frame as soon as the title sees a label, which can be before the copy's whole
    // submission has completed: the read still answers with what the copy wrote.
    [Fact]
    public void ASourceReusedAfterTheCopyDoesNotChangeWhatAReadOfItsDestinationReturns()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var serial = RecordTableCopy(rig);
        rig.WriteBacking32(UploadRing + 0x40, 0xFEEDFACE);

        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        Assert.Equal(UploadWord(0x40), word);
        AssertNothingWaited(host, serial);
    }

    // Writes that touch are one record, with the newest one's place in the order: a store into the buffer right after the
    // table (or right before it) must not pass for a store into the table.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStoreIntoTheBufferNextToTheTableLeavesTheReadAnswered(bool storeFirst)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        void StoreAround()
        {
            host.NoteGuestMemoryWrite(ConstantTable - 0x100, 0x100, MetalGpuWriteOrigin.StorageBuffer);
            host.NoteGuestMemoryWrite(ConstantTable + ConstantTableBytes, 0x1000, MetalGpuWriteOrigin.StorageBuffer);
        }

        if (storeFirst)
        {
            StoreAround();
        }

        var serial = RecordTableCopy(rig);
        if (!storeFirst)
        {
            StoreAround();
        }

        Assert.True(host.TryReadGuestWord(ConstantTable, out var first));
        Assert.Equal(UploadWord(0), first);
        Assert.True(host.TryReadGuestWord(ConstantTable + ConstantTableBytes - sizeof(uint), out var last));
        Assert.Equal(UploadWord(ConstantTableBytes - sizeof(uint)), last);
        AssertNothingWaited(host, serial);

        // The neighbours are still owed.
        Assert.False(host.TryReadGuestIfLanded(ConstantTable - 4, new byte[4]));
        Assert.False(host.TryReadGuestIfLanded(ConstantTable + ConstantTableBytes, new byte[4]));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStoreRecordedAfterTheCopyMakesTheReadWaitForIt(bool unbounded)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var serial = RecordTableCopy(rig);
        if (unbounded)
        {
            host.NoteUnboundedGuestMemoryWrite();
        }
        else
        {
            host.NoteGuestMemoryWrite(ConstantTable + 0x40, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        }

        Assert.False(host.TryReadResidentGuestBytes(ConstantTable, new byte[ConstantTableBytes], clean: false));
        Assert.True(host.DataWritePending!(ConstantTable + 0x40) || unbounded);
        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        // Only the copy ran on the GPU, so that is what the wait finds.
        Assert.Equal(UploadWord(0x40), word);
        Assert.True(host.CompletedSerial >= serial);
        Assert.Equal(1L, host.HostGpuWaits);
    }

    // The bytes a dispatch still has to write are not known: the copy of them is recorded without, and its reader waits.
    [Fact]
    public void ACopyOfBytesTheGpuStillWritesIsWaitedForAsBefore()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.NoteGuestMemoryWrite(UploadRing + 0x80, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        var serial = RecordTableCopy(rig);
        Assert.Equal(0, host.PendingCopyCount);

        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        Assert.Equal(UploadWord(0x40), word);
        Assert.True(host.CompletedSerial >= serial);
    }

    // A copy of what an earlier copy or an immediate write still has to land is known too.
    [Fact]
    public void ACopyOfAPendingCopyAndOfAPendingWriteIsAnswered()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        const ulong second = ConstantTable + 0x1000;
        _ = RecordTableCopy(rig);
        host.CopyBufferInOrder(second, ConstantTable + 0x20, 0x40);
        host.RecordCommandProcessorWrite(UploadRing, BitConverter.GetBytes(0xC0FFEE22_C0FFEE11UL), "WRITE_DATA");
        host.CopyBufferInOrder(second + 0x100, UploadRing, 8);
        var serial = host.SubmissionSerial;

        Assert.True(host.TryReadGuestWord(second + 0x10, out var chained));
        Assert.Equal(UploadWord(0x30), chained);
        Assert.True(host.TryReadGuestWord(second + 0x104, out var written));
        Assert.Equal(0xC0FFEE22u, written);
        Assert.True(host.CompletedSerial < serial, "a read waited for the GPU");

        host.FlushAndWaitForGpu();
        Assert.Equal(UploadWord(0x30), rig.ReadBacking32(second + 0x10));
        Assert.Equal(0xC0FFEE22u, rig.ReadBacking32(second + 0x104));
    }

    // A later copy over the same table answers for it, and one over a part of it for that part's readers only by waiting.
    [Fact]
    public void TheNewestCopyOverTheTableAnswers()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var serial = RecordTableCopy(rig);
        rig.WriteBacking32(UploadRing + 0x800 + 0x40, 0xB0B0B0B0);
        host.CopyBufferInOrder(ConstantTable, UploadRing + 0x800, ConstantTableBytes);

        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        Assert.Equal(0xB0B0B0B0u, word);
        AssertNothingWaited(host, serial);

        host.FlushAndWaitForGpu();
        Assert.Equal(0xB0B0B0B0u, rig.ReadBacking32(ConstantTable + 0x40));
    }

    [Fact]
    public void SwitchedOffOrTooLargeTheCopyIsWaitedForAsBefore()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.CapturesCopies = false;
        var serial = RecordTableCopy(rig);
        Assert.Equal(0, host.PendingCopyCount);
        Assert.False(host.TryReadResidentGuestBytes(ConstantTable, new byte[ConstantTableBytes], clean: false));
        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        Assert.Equal(UploadWord(0x40), word);
        Assert.True(host.CompletedSerial >= serial);

        host.CapturesCopies = true;
        host.CopyBufferInOrder(GuestBase + 0x40000, UploadRing, MetalRenderHost.MaxCapturedCopyBytes + sizeof(uint));
        Assert.Equal(0, host.PendingCopyCount);
        host.CopyBufferInOrder(ConstantTable, UploadRing, 0x20);
        Assert.Equal(1, host.PendingCopyCount);
        host.FlushAndWaitForGpu();
    }

    // The CPU writes a table directly once it knows the GPU is past the copy, which it can before the copy's submission has
    // completed: those bytes are newer, so the read goes to memory after a wait instead of answering with the copy's.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATableTheCpuWroteSinceIsNotAnsweredFromTheCopy(bool ahead)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.ConcurrentCopyReads = true;
        var serial = RecordTableCopy(rig);
        rig.WriteBacking32(ConstantTable + 0x40, 0x12345678);
        // Words that landed and words that did not are both the copy's.
        rig.WriteBacking32(ConstantTable + 0x80, UploadWord(0x80));

        if (ahead)
        {
            var concurrent = (IConcurrentResolveHost)host;
            concurrent.BeginConcurrentResolve();
            try
            {
                Assert.Throws<GpuFatal.AbandonedWorkException>(() => host.TryReadGuestWord(ConstantTable + 0x40, out _));
            }
            finally
            {
                concurrent.ReleaseAssumptions(concurrent.EndConcurrentResolve());
            }

            return;
        }

        Assert.True(host.TryReadGuestWord(ConstantTable + 0x80, out var landed));
        Assert.Equal(UploadWord(0x80), landed);
        Assert.True(host.TryReadGuestWord(ConstantTable + 0x84, out var pending));
        Assert.Equal(UploadWord(0x84), pending);
        AssertNothingWaited(host, serial);
        Assert.False(host.TryReadResidentGuestBytes(ConstantTable, new byte[ConstantTableBytes], clean: false));
        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out _));
        Assert.True(host.CompletedSerial >= serial, "the read of a word the CPU wrote did not wait for memory");
    }

    // A table copied every frame while the last frame's copy has not landed: memory passes through that copy's bytes, which
    // are not the CPU's.
    [Fact]
    public void ATableCopiedAgainBeforeItsLastCopyLandedIsAnsweredWhileThatOneLands()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = RecordTableCopy(rig);
        rig.WriteBacking32(UploadRing + 0x840, 0xB0B0B0B0);
        host.CopyBufferInOrder(ConstantTable, UploadRing + 0x800, ConstantTableBytes);
        rig.WriteBacking32(ConstantTable + 0x40, UploadWord(0x40));

        Assert.True(host.TryReadGuestWord(ConstantTable + 0x40, out var word));
        Assert.Equal(0xB0B0B0B0u, word);
        Assert.Equal(0L, host.HostGpuWaits);
    }

    // Ahead of the worker the same bytes, in place of an abandoned resolution, from the word itself and from its line; the
    // take stands until something is written over the table.
    [Fact]
    public void AResolutionAheadOfTheWorkerReadsTheCopiedBytes()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.ConcurrentCopyReads = true;
        var serial = RecordTableCopy(rig);
        rig.WriteBacking32(UploadRing + 0x40, 0xFEEDFACE);

        var concurrent = (IConcurrentResolveHost)host;
        concurrent.BeginConcurrentResolve();
        object assumptions;
        try
        {
            for (var offset = 0UL; offset < ConstantTableBytes; offset += sizeof(uint))
            {
                Assert.True(host.TryReadGuestWord(ConstantTable + offset, out var word));
                Assert.Equal(UploadWord(offset), word);
            }

            Assert.True(host.TryReadCleanGuestWord(ConstantTable + 0xE4, out var clean));
            Assert.Equal(UploadWord(0xE4), clean);
            Assert.False(host.DataWritePending!(ConstantTable + 0x40));
        }
        finally
        {
            assumptions = concurrent.EndConcurrentResolve();
        }

        try
        {
            Assert.DoesNotContain(((MetalRenderHost.ConcurrentAssumptions)assumptions).Answers, answer => answer.Owned);
            Assert.True(concurrent.IsStillCurrent(assumptions));
            AssertNothingWaited(host, serial);
            host.NoteGuestMemoryWrite(ConstantTable + 0x40, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
            Assert.False(concurrent.IsStillCurrent(assumptions));
        }
        finally
        {
            concurrent.ReleaseAssumptions(assumptions);
        }

        // Then the store owns the word, and a resolution leaves it to the worker as before.
        concurrent.BeginConcurrentResolve();
        try
        {
            Assert.Throws<GpuFatal.AbandonedWorkException>(() => host.TryReadGuestWord(ConstantTable + 0x40, out _));
        }
        finally
        {
            concurrent.ReleaseAssumptions(concurrent.EndConcurrentResolve());
        }
    }
}
