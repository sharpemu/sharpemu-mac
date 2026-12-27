// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A sampled binding with DCC metadata may be memoised by a caller that scans the metadata before each use, as a lookup does
// (MetalImageCache.ScanMemoisedDcc).
public sealed unsafe partial class MetalDccMaterializationTests
{
    private readonly record struct Memoised(ResourceSlotIdentifier Image, ImageRequest Request, MetalImageCache.TextureMemoStamp? Stamp);

    private static Memoised Memoise(Rig rig, bool scansDcc, GuestSpan? metadata = null)
    {
        var request = rig.Request(ImageRole.Texture);
        if (metadata is { } range) request.Description.Metadata.Range = range;
        // A lookup that makes the image moves the page versions its stamp would stand on: the first one gets none.
        var first = request;
        rig.Cache.FindImage(ref first);
        var pages = rig.Cache.RequestPageVersions(in request);
        var image = rig.Cache.FindImage(ref request);
        rig.Cache.AcquireTextureViewForMemo(image, request, pages, out _, out var stamp, scansDcc);
        return new Memoised(image, request, stamp);
    }

    private static bool Scan(Rig rig, in Memoised kept) => rig.Cache.ScanMemoisedDcc(kept.Image, kept.Request, kept.Stamp!.Value);

    [Fact]
    public void MemoisedDcc_SeesAClearWrittenIntoItsMetadata()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var kept = Memoise(rig, scansDcc: true);
        Assert.NotNull(kept.Stamp);
        Assert.True(Scan(rig, kept));
        Assert.True(rig.Cache.TextureStampMayHold(kept.Stamp.Value));
        Assert.Equal(0, rig.Owner.Clears);

        // Through the backing, which reaches no hook: only the scan can tell.
        rig.FillMetadata(0x00);
        Assert.True(rig.Cache.TextureStampMayHold(kept.Stamp.Value));
        Assert.True(Scan(rig, kept));
        Assert.Equal(1, rig.Owner.Clears);

        // The clear is applied once, as by lookups.
        kept = Memoise(rig, scansDcc: true);
        Assert.NotNull(kept.Stamp);
        Assert.True(Scan(rig, kept));
        Assert.True(Scan(rig, kept));
        Assert.True(rig.Cache.TextureStampMayHold(kept.Stamp.Value));
        Assert.Equal(1, rig.Owner.Clears);
    }

    [Fact]
    public void MemoisedDcc_AppliesAClearTheGpuWasStillWritingOnceItLanded()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var kept = Memoise(rig, scansDcc: true);
        rig.FillMetadata(0x00);
        rig.Owner.Pending = true;
        Scan(rig, kept);
        Assert.Equal(0, rig.Owner.Clears);

        rig.Owner.Pending = false;
        if (!Scan(rig, kept)) Memoise(rig, scansDcc: true);
        Assert.Equal(1, rig.Owner.Clears);
    }

    // The same bytes named with other metadata: the image follows the last request, and the stamps of the one before end.
    [Fact]
    public void MemoisedDcc_EndsWhenTheImageGetsOtherMetadata()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var kept = Memoise(rig, scansDcc: true);
        rig.Backing.TryWriteBacking(MetadataAddress + SliceSize, Enumerable.Repeat((byte)0x55, (int)SliceSize).ToArray());
        Memoise(rig, scansDcc: true, new GuestSpan(MetadataAddress + SliceSize, SliceSize));
        Assert.False(Scan(rig, kept));
        Assert.False(rig.Cache.TextureStampMayHold(kept.Stamp!.Value));
    }

    // Metadata of unknown size is read by the acquire itself, and a caller that does not scan gets no stamp at all.
    [Theory]
    [InlineData(false, SliceSize)]
    [InlineData(true, 0ul)]
    public void MemoisedDcc_GetsNoStampWhereNobodyWouldScan(bool scansDcc, ulong metadataSize)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        Assert.Null(Memoise(rig, scansDcc, new GuestSpan(MetadataAddress, metadataSize)).Stamp);
        Assert.Equal(MetalImageCache.MemoRefusal.DccRequest, rig.Cache.LastStampRefusal);
    }
}
