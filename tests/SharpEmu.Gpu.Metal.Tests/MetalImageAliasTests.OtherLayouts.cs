// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A texture over memory another image draws into with another layout (MetalImageCache.OtherLayouts.cs): Ghost of Yotei's
// upscaler samples R16F over R8 targets of the same extent.
public sealed unsafe partial class MetalImageAliasTests
{
    private const uint HeapSide = 256;

    private static ImageRequest HeapRequest(bool half, GuestTileMode tile, ImageRole role, ulong offset = 0, uint height = HeapSide)
    {
        var (format, guest, bytes) = half
            ? (GpuFormat.R16Sfloat, GuestPixelFormat.Bits16Float, 2u)
            : (GpuFormat.R8Unorm, GuestPixelFormat.Bits8UNorm, 1u);
        var request = Rig.Request(ImageAddress + TiledOffset + offset, HeapSide, height, role);
        var description = request.Description;
        var pitch = TileGeometry.TexturePitch(guest, HeapSide, tile);
        var size = tile == GuestTileMode.Linear
            ? (ulong)pitch * height * bytes
            : TileGeometry.TextureTotalSize(guest, HeapSide, height, 1, 1, tile, volume: false).Size;
        description.Data = new GuestSpan(description.Data.Address, size);
        description.PixelFormat = format;
        description.GuestFormat = guest;
        description.BytesPerBlock = bytes;
        description.TileMode = tile;
        description.Pitch = pitch;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = pitch, Height = height };
        return new ImageRequest(description, request.View with { Format = format }, role);
    }

    private static MetalCachedImage Use(Rig rig, ImageRequest request)
    {
        var image = rig.Cache.GetImage(rig.Acquire(request));
        NextSubmission(rig);
        return image;
    }

    // The texture holds what an upload of these guest bytes would put into it.
    private static void AssertHoldsGuestBytes(Rig rig, MetalCachedImage image)
    {
        var description = image.Description;
        var guest = rig.ReadGuest(description.Data.Address, description.Data.Size);
        Assert.Equal(ExpectedLevels(rig, in description, guest), ReadLevels(rig, in description, image.Texture));
    }

    [Theory]
    [InlineData(true, GuestTileMode.Standard64KB, true)]
    [InlineData(true, GuestTileMode.Standard64KB, false)]
    [InlineData(false, GuestTileMode.Standard64KB, true)]
    [InlineData(true, GuestTileMode.Linear, true)]
    public void ATextureReadsWhatAnotherFormatDrawsIntoItsMemoryEachFrame(bool halfReads, GuestTileMode tile, bool heldBefore)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.WriteGuest(ImageAddress + TiledOffset, MetalTileOracle.Pattern(0x40000, 0x11));
        var texture = HeapRequest(halfReads, tile, ImageRole.Texture);
        var target = HeapRequest(!halfReads, tile, ImageRole.ColorTarget);
        if (heldBefore)
        {
            Use(rig, texture);
        }

        var drawn = Use(rig, target);
        for (var frame = 0; frame < 3; frame++)
        {
            Fill(rig, drawn, (byte)(0x31 + (frame * 0x20)));
            Assert.Same(drawn, Use(rig, target));
            var uploads = rig.Cache.Counters.Uploads;

            // Bound as the render host binds: a later bind takes the memo until the target is drawn again.
            var request = texture;
            var pages = rig.Cache.RequestPageVersions(in request);
            var identifier = rig.Cache.FindImage(ref request);
            rig.Cache.AcquireTextureViewForMemo(identifier, request, pages, out _, out var stamp);
            NextSubmission(rig);
            var read = rig.Cache.GetImage(identifier);

            Assert.NotSame(drawn, read);
            Assert.Equal(1, rig.Cache.Counters.Uploads - uploads);
            // The bind that makes the image has no memo.
            Assert.Equal(heldBefore || frame > 0, stamp is not null);
            Assert.True(stamp is null || rig.Cache.TryReacquireTextureView(identifier, request, stamp.Value));
            Assert.Equal(1, rig.Cache.Counters.Uploads - uploads);

            // What the two share of what was drawn is in guest memory now, and the texture holds that.
            AssertHoldsGuestBytes(rig, read);
            Use(rig, target);
            Assert.False(stamp is { } memo && rig.Cache.TextureStampMayHold(memo));
            FlushAndRead(rig, TiledOffset, target.Description.Data.Size);
            AssertHoldsGuestBytes(rig, drawn);
            AssertHoldsGuestBytes(rig, read);
        }
    }

    // What such a read costs: a target drawn since the last one is written back and the texture reloaded, once however many
    // draws read it, and a target left alone costs neither, frame after frame, without the bind memo too.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATextureOverAnotherFormatIsReloadedOncePerDrawIntoIt(bool redrawn)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.WriteGuest(ImageAddress + TiledOffset, MetalTileOracle.Pattern(0x40000, 0x11));
        var texture = HeapRequest(true, GuestTileMode.Standard64KB, ImageRole.Texture);
        var target = HeapRequest(false, GuestTileMode.Standard64KB, ImageRole.ColorTarget);
        Use(rig, texture);
        Fill(rig, Use(rig, target), 0x31);
        Use(rig, texture);

        for (var frame = 0; frame < 4; frame++)
        {
            var before = rig.Cache.Counters;
            if (redrawn)
            {
                Fill(rig, Use(rig, target), (byte)(0x41 + frame));
            }

            for (var draw = 0; draw < 3; draw++)
            {
                Use(rig, texture);
            }

            var after = rig.Cache.Counters;
            var expected = redrawn ? 1 : 0;
            Assert.Equal((expected, expected), (after.Writebacks - before.Writebacks, after.Uploads - before.Uploads));
        }
    }

    // Once one image over its start is taken, so is every other drawn over the rest of it.
    [Fact]
    public void ATextureReadsEveryImageDrawnOverItsMemory()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.WriteGuest(ImageAddress + TiledOffset, MetalTileOracle.Pattern(0x40000, 0x11));
        const GuestTileMode Tile = GuestTileMode.Standard64KB;
        var texture = HeapRequest(true, Tile, ImageRole.Texture);
        Assert.Equal(0x20000UL, texture.Description.Data.Size);
        Use(rig, texture);
        // One 64 KiB tile each.
        var first = Use(rig, HeapRequest(false, Tile, ImageRole.ColorTarget));
        var second = Use(rig, HeapRequest(false, Tile, ImageRole.ColorTarget, offset: 0x10000));
        Fill(rig, first, 0x31);
        Fill(rig, second, 0x52);

        var read = Use(rig, texture);

        AssertHoldsGuestBytes(rig, first);
        AssertHoldsGuestBytes(rig, second);
        AssertHoldsGuestBytes(rig, read);
        // The older guest bytes are gone from both halves.
        var old = MetalTileOracle.Pattern(0x40000, 0x11);
        var guest = rig.ReadGuest(ImageAddress + TiledOffset, 0x20000);
        Assert.NotEqual(old[..0x10000], guest[..0x10000]);
        Assert.NotEqual(old[0x10000..0x20000], guest[0x10000..]);
    }

    // What the skip is for stays skipped: a depth texture over a colour target, a texture that was a target itself and gave
    // its texels up, and one that starts somewhere else.
    [Theory]
    [InlineData("depth")]
    [InlineData("was-target")]
    [InlineData("other-start")]
    public void AReadTheConsoleGetsNoiseFromKeepsItsTexels(string reader)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        const GuestTileMode Tile = GuestTileMode.Standard64KB;
        rig.WriteGuest(ImageAddress, MetalTileOracle.Pattern(0x80000, 0x11));
        MetalCachedImage held;
        ImageRequest texture;
        MetalCachedImage drawn;
        if (reader == "depth")
        {
            texture = Depth32Request(ImageRole.DepthTarget);
            texture = new ImageRequest(texture.Description, texture.View with { Usage = GpuImageUsage.SampledBit }, ImageRole.Texture);
            held = Use(rig, texture);
            drawn = Use(rig, Rig.Request(ImageAddress, LargeSide, ImageRole.ColorTarget));
        }
        else
        {
            // The former target lies under the drawn one with all of its bytes, so it owns none of them any more.
            var target = reader == "was-target";
            held = Use(rig, HeapRequest(!target, Tile, target ? ImageRole.ColorTarget : ImageRole.Texture));
            texture = HeapRequest(!target, Tile, ImageRole.Texture);
            drawn = Use(rig, HeapRequest(target, Tile, ImageRole.ColorTarget, offset: target ? 0 : 0x10000UL));
            Assert.False(held.IsGpuModified);
        }

        Assert.True(drawn.IsGpuModified);
        _ = rig.Cache.AliasCounters;
        var writebacks = rig.Cache.Counters.Writebacks;

        Assert.Same(held, Use(rig, texture));

        Assert.True(rig.Cache.AliasCounters.ReadsSkipped > 0);
        Assert.Equal(writebacks, rig.Cache.Counters.Writebacks);
    }
}
