// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Copies and fills the command processor makes of ranges the backing holds in pieces (MetalRenderHost.CopyPieces.cs).
/// </summary>
public sealed unsafe partial class MetalGuestViewTests
{
    // A copy between ranges the backing holds in pieces: the GPU makes it, in stream order. The source is bytes the GPU
    // was only just told to write, so a copy the CPU made would wait for them or take the ones from before. Both encoders
    // copies go through, and each side scattered or in one piece; the ends lie inside a page, elsewhere on either side.
    [Theory]
    [InlineData(true, true, true)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    [InlineData(true, false, false)]
    [InlineData(false, true, true)]
    [InlineData(false, false, true)]
    public void ACopyOfScatteredMemoryRunsOnTheGpuBehindTheWriteOfItsSource(bool scatteredSource, bool scatteredDestination, bool sharedEncoder)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        // Pages 100 to 107 and 200 to 207 lie in one run of the backing each.
        for (var page = 0; page < 8; page++)
        {
            backing.Remap(100 + page, (BackingBytes / 2) + ((ulong)page * piece));
            backing.Remap(200 + page, (BackingBytes / 4) + ((ulong)page * piece));
        }

        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.CopiesShareCompute = sharedEncoder;
        var size = (4 * piece) + 12;
        var source = backing.Base + ((scatteredSource ? 10UL : 100UL) * piece) + (piece / 2);
        var destination = backing.Base + ((scatteredDestination ? 40UL : 200UL) * piece) + (piece / 4) + 4;

        // The GPU writes a page of the source's middle, from a page that is neither.
        var writer = backing.Base + (70 * piece);
        var written = (scatteredSource ? 11UL : 101UL) * piece;
        var expected = new byte[size];
        Assert.True(backing.TryRead(source, expected));
        Assert.True(backing.TryRead(writer, expected.AsSpan((int)(backing.Base + written - source), (int)piece)));
        // Around the destination, where nothing may be written.
        var before = new byte[4 * piece + piece];
        var around = destination - 256;
        Assert.True(backing.TryRead(around, before));
        var waits = host.HostGpuWaits;
        var serial = host.SubmissionSerial;
        host.CopyGuestMemory(backing.Base + written, writer, piece, allowHost: false);
        var shared = host.CopiesInEncoder;

        host.CopyGuestMemory(destination, source, size, allowHost: false);

        Assert.Equal(sharedEncoder ? 1 : 0, host.CopiesInEncoder - shared);
        Assert.Equal(waits, host.HostGpuWaits);
        Assert.Equal(serial, host.SubmissionSerial);
        Assert.Equal(scatteredSource || scatteredDestination ? 1 : 0, host.ScatteredTransfers.Copies);
        host.FlushAndWaitForGpu();
        var after = new byte[before.Length];
        Assert.True(backing.TryRead(around, after));
        expected.CopyTo(before.AsSpan(256));
        AssertEqualBytes(before, after);
    }

    // Overlapping ranges a copy takes several runs for are left to the CPU, whose bytes land in order.
    [Fact]
    public void AnOverlappingCopyOfScatteredMemoryMovesItsBytes()
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x2468ACE1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        var source = backing.Base + (10 * piece) + 4096;
        var expected = new byte[3 * piece];
        Assert.True(backing.TryRead(source, expected));

        host.CopyGuestMemory(source - 4096, source, 3 * piece, allowHost: false);

        host.FlushAndWaitForGpu();
        var bytes = new byte[expected.Length];
        Assert.True(backing.TryRead(source - 4096, bytes));
        AssertEqualBytes(expected, bytes);
        Assert.Equal(0, host.ScatteredTransfers.Copies);
    }

    // A fill of a range the backing holds in pieces lands over the copy recorded before it, not under it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFillOfScatteredMemoryLandsBehindTheWorkBeforeIt(bool sharedEncoder)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x13579BDFu);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.FillsShareCompute = sharedEncoder;
        var address = backing.Base + (20 * piece) + (piece / 2);
        const ulong size = 3 * piece;
        const uint value = 0x11223344;
        var before = new byte[size + 512];
        Assert.True(backing.TryRead(address - 256, before));
        var waits = host.HostGpuWaits;
        host.CopyGuestMemory(backing.Base + (21 * piece), backing.Base + (70 * piece), piece, allowHost: false);

        var shared = host.FillsInEncoder;
        host.FillGuestMemory(address, size, value, allowHost: false);

        Assert.Equal(sharedEncoder ? 1 : 0, host.FillsInEncoder - shared);
        Assert.Equal(waits, host.HostGpuWaits);
        Assert.Equal(1, host.ScatteredTransfers.Fills);
        host.FlushAndWaitForGpu();
        MemoryMarshal.Cast<byte, uint>(before.AsSpan(256, (int)size)).Fill(value);
        var after = new byte[before.Length];
        Assert.True(backing.TryRead(address - 256, after));
        AssertEqualBytes(before, after);
    }

    // To everything that tracks GPU stores, a fill recorded in pieces is one store of the whole range. The keys of a
    // colour target filled with a clear code are the clear of that target; taken for a store of its own, the second
    // piece replaced the first one's record of it, and the target kept its old picture.
    [Fact]
    public void AFillOfScatteredDccKeysStaysTheClearOfItsTarget()
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        const uint width = 64;
        const uint height = 64;
        const ulong keyBytes = 0x2000;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x3C6EF35Fu);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        var keys = backing.Base + (30 * piece) - (keyBytes / 2);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(backing.Base + (50 * piece), width * height * 4);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(width, height, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = width;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = width * height * 4, Pitch = width, Height = height };
        description.Metadata.Kind = MetadataKind.Dcc;
        description.Metadata.Range = new GuestSpan(keys, keyBytes);
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = GpuImageUsage.ColorAttachmentBit,
        };
        var request = new ImageRequest(description, view, ImageRole.ColorTarget);
        using (host.BeginPreparation())
        {
            _ = host.ImageCache.FindImage(ref request);
        }

        // Keys the GPU has just been told to write are not filled by the CPU.
        host.CopyGuestMemory(keys, backing.Base + (70 * piece), keyBytes, allowHost: false);

        Assert.True(host.TryFillDccMetadata(keys, keyBytes, 0));

        Assert.Equal(1, host.ScatteredTransfers.Fills);
        Assert.Equal((byte)0, host.ImageCache.RecordedDccFillForTest(keys, keyBytes));
        // A store that is not the fill's own still ends it.
        host.CopyGuestMemory(keys, backing.Base + (70 * piece), 64, allowHost: false);
        Assert.Null(host.ImageCache.RecordedDccFillForTest(keys, keyBytes));
    }

    // Beginning the transfer commits a recording past its staging budget, and a commit moves windows and hands staged
    // bytes back: the runs encoded are those of the submission they are encoded into.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATransferThatCommitsTheRecordingBeforeItResolvesItsRunsAgain(bool copy)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x41C64E6Du);
        // The copy's source has a page the runs stage.
        backing.Unback(11);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.CopiesShareCompute = false;
        host.FillsShareCompute = false;
        var source = backing.Base + (10 * piece);
        var destination = backing.Base + (40 * piece) + 4;
        var expected = new byte[3 * piece];
        Assert.True(backing.TryRead(source, expected));
        var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.Upload);
        _ = host.StagingTiler!.Acquire(context, piece);
        var serial = host.SubmissionSerial;
        host.TransientCommitBytes = piece;

        if (copy)
        {
            host.CopyGuestMemory(destination, source, 3 * piece, allowHost: false);
        }
        else
        {
            host.FillGuestMemory(destination, 3 * piece, 0x55667788, allowHost: false);
            MemoryMarshal.Cast<byte, uint>(expected.AsSpan()).Fill(0x55667788);
        }

        Assert.Equal(serial + 1, host.SubmissionSerial);
        Assert.Equal(serial + 1, host.PiecesSerial);
        host.FlushAndWaitForGpu();
        var bytes = new byte[expected.Length];
        Assert.True(backing.TryRead(destination, bytes));
        AssertEqualBytes(expected, bytes);
    }

    // Pages outside the backing in the middle of a range: a copy stages them, a fill leaves them to the CPU.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARunNoWindowHoldsIsCopiedAndFilledWithTheRest(bool sharedEncoder)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x6C078965u);
        backing.Unback(11);
        backing.Unback(12);
        backing.Unback(61);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.CopiesShareCompute = sharedEncoder;
        host.FillsShareCompute = sharedEncoder;
        const ulong size = (4 * piece) + 20;
        var source = backing.Base + (10 * piece) + 2048;
        var destination = backing.Base + (40 * piece) + 1024;
        var copied = new byte[size];
        Assert.True(backing.TryRead(source, copied));
        var filled = backing.Base + (60 * piece) + 512;
        var around = new byte[(3 * piece) + 1024];
        Assert.True(backing.TryRead(filled - 512, around));

        host.CopyGuestMemory(destination, source, size, allowHost: false);
        host.FillGuestMemory(filled, 3 * piece, 0x01020304, allowHost: false);

        Assert.Equal((1L, 1L), host.ScatteredTransfers);
        host.FlushAndWaitForGpu();
        var bytes = new byte[size];
        Assert.True(backing.TryRead(destination, bytes));
        AssertEqualBytes(copied, bytes);
        MemoryMarshal.Cast<byte, uint>(around.AsSpan(512, (int)(3 * piece))).Fill(0x01020304);
        var after = new byte[around.Length];
        Assert.True(backing.TryRead(filled - 512, after));
        AssertEqualBytes(around, after);
    }

    // A range that is one run of the backing, over the edge of windows this command buffer already uses, which cannot
    // move: it takes the runs those windows hold.
    [Fact]
    public void ACopyOverTheEdgeOfWindowsInUseTakesARunInEach()
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        for (var page = 0; page < 8; page++)
        {
            backing.Remap(100 + page, (64 * Mib) + ((ulong)(page - 4) * piece));
        }

        backing.FillAliasPattern(0x9908B0DFu);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        var run = backing.Base + (100 * piece);
        var expected = new byte[4 * piece];
        Assert.True(backing.TryRead(run + (2 * piece), expected));
        // One window for each end.
        host.CopyGuestMemory(backing.Base + (70 * piece), run, 256, allowHost: false);
        host.CopyGuestMemory(backing.Base + (71 * piece), run + (7 * piece), 256, allowHost: false);
        var waits = host.HostGpuWaits;
        var serial = host.SubmissionSerial;

        host.CopyGuestMemory(backing.Base + (40 * piece), run + (2 * piece), 4 * piece, allowHost: false);

        Assert.Equal(waits, host.HostGpuWaits);
        Assert.Equal(serial, host.SubmissionSerial);
        host.FlushAndWaitForGpu();
        var bytes = new byte[expected.Length];
        Assert.True(backing.TryRead(backing.Base + (40 * piece), bytes));
        AssertEqualBytes(expected, bytes);
    }
}
