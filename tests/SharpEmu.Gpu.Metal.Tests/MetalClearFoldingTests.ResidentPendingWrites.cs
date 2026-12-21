// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Bytes a recorded GPU write may still change are refused to the resident read and compare,
/// as the pipeline host contract asks: the materializer then reads them through the word
/// read, which waits for the write. Once the write completes they read resident again.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private const ulong ResidentPending = GuestBase + 0x68000;

    [Fact]
    public void BytesAPendingGpuWriteCoversAreRefusedToResidentReadsUntilTheWriteCompletes()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        rig.WriteBacking32(ResidentPending, 0x11111111);
        rig.WriteBacking32(ResidentPending + 4, 0x22222222);
        rig.WriteBacking32(ResidentPending + 0x100, 0x33333333);
        rig.WriteBacking32(ResidentPending + 0x104, 0x44444444);
        rig.AliasAccess = true;
        var recorded = new byte[8];
        Assert.True(host.TryReadResidentGuestBytes(ResidentPending, recorded, clean: false));

        ulong serial;
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
            host.BeginRendering(Rig.PassOver(attachment.View));
            serial = host.SubmissionSerial;
            host.NoteGuestMemoryWrite(ResidentPending + 4, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);

            // A run overlapping the pending word is refused, read or compared.
            var bytes = new byte[8];
            Assert.False(host.TryReadResidentGuestBytes(ResidentPending, bytes, clean: false));
            Assert.False(host.TryCompareResidentGuestBytes(
                [ResidentPending], [recorded.Length], [0], recorded));

            // A run elsewhere reads resident.
            Assert.True(host.TryReadResidentGuestBytes(ResidentPending + 0x100, bytes, clean: false));
            Assert.Equal(0x33333333u, BitConverter.ToUInt32(bytes, 0));
            Assert.Equal(0x44444444u, BitConverter.ToUInt32(bytes, 4));
            host.EndRendering();
        }

        // The word read waits for the write; afterwards the run reads resident again.
        host.BeginGuestWordReads();
        Assert.True(host.TryReadGuestWord(ResidentPending + 4, out _));
        host.EndGuestWordReads();
        Assert.True(host.CompletedSerial >= serial);
        var reread = new byte[8];
        Assert.True(host.TryReadResidentGuestBytes(ResidentPending, reread, clean: false));
        Assert.True(host.TryCompareResidentGuestBytes([ResidentPending], [reread.Length], [0], reread));
    }

    // A command-processor write is itself a pending GPU write until it lands, and its overlay holds its bytes: a
    // resident read answers them as written. Only that: a pending neighbour the overlay does not hold, or a GPU store
    // recorded over the written bytes after the write (which forgets them in the overlay), still refuses, and so does
    // every pending write with SHARPEMU_METAL_V2_RESIDENT_OVERLAY_READS=0.
    [Fact]
    public void AResidentReadTakesPendingCommandProcessorBytesOnlyWhereTheOverlayIsTheLastWriter()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var address = ResidentPending + 0x200;
        rig.WriteBacking32(address, 0x0BAD0BAD);
        rig.WriteBacking32(address + 4, 0x22222222);
        rig.WriteBacking32(address + 8, 0x33333333);
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
            host.BeginRendering(Rig.PassOver(attachment.View));
            host.RecordCommandProcessorWrite(address, BitConverter.GetBytes(0xC0FFEE11u), "WRITE_DATA");
            Assert.Equal(1, host.DeferredLabelCopyCount);

            var bytes = new byte[8];
            Assert.True(host.TryReadResidentGuestBytes(address, bytes, clean: false));
            Assert.Equal(0x22222222_C0FFEE11UL, BitConverter.ToUInt64(bytes));

            host.ResidentOverlayReads = false;
            Assert.False(host.TryReadResidentGuestBytes(address, bytes, clean: false));
            host.ResidentOverlayReads = true;

            // A shader store pending over the next word, which no overlay holds: the run over both is refused, the
            // written word alone still answers.
            host.NoteGuestMemoryWrite(address + 4, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
            Assert.False(host.TryReadResidentGuestBytes(address, bytes, clean: false));
            var word = new byte[4];
            Assert.True(host.TryReadResidentGuestBytes(address, word, clean: false));
            Assert.Equal(0xC0FFEE11u, BitConverter.ToUInt32(word));

            // A shader store over the written word after the write is the last writer: refused.
            host.NoteGuestMemoryWrite(address + 2, 1, MetalGpuWriteOrigin.StorageBuffer);
            Assert.False(host.TryReadResidentGuestBytes(address, word, clean: false));

            // Bytes no pending write covers read from memory as before.
            Assert.True(host.TryReadResidentGuestBytes(address + 8, word, clean: false));
            Assert.Equal(0x33333333u, BitConverter.ToUInt32(word));
            host.EndRendering();
        }

        host.FlushAndWaitForGpu();
        var landed = new byte[4];
        Assert.True(host.TryReadResidentGuestBytes(address, landed, clean: false));
        Assert.Equal(0xC0FFEE11u, BitConverter.ToUInt32(landed));

        // A pending label's bytes answer a plain resident read; a clean one is refused, as a clean word read of them
        // would be under a branch write guard.
        host.LabelOverlayEnabled = true;
        host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write32, 1, address + 0x40, 0x1234));
        Assert.Equal(1, host.PendingLabelOverlayEntries);
        Assert.False(host.TryReadResidentGuestBytes(address + 0x40, landed, clean: true));
        Assert.True(host.TryReadResidentGuestBytes(address + 0x40, landed, clean: false));
        Assert.Equal(0x1234u, BitConverter.ToUInt32(landed));
    }
}
