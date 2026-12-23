// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Two sizes of one surface at one address, as dynamic resolution alternates between them
// (MetalImageCache.ResizeSiblings.cs).
public sealed unsafe partial class MetalImageAliasTests
{
    // Tiled: one 64 KiB tile of 128x128 texels, and two rows of two; neither uses the last rows of its tiles.
    private static Surface Lower(bool tiled) => tiled ? new(TiledOffset, 128, 128, true, Unused: 28) : new(TiledOffset, 64, 90);
    private static Surface Higher(bool tiled) => tiled ? new(TiledOffset, 256, 256, true, Unused: 40) : new(TiledOffset, 128, 120);

    // The texels of an RGBA8 image, row by row, read from the texture itself.
    private static uint[,] Texels(Rig rig, MetalCachedImage image)
    {
        var (width, height) = (image.Shape.Width, image.Shape.Height);
        var buffer = rig.Harness.Buffer((ulong)width * height * 4);
        var blit = MetalNative.Send(rig.Harness.CommandBuffer, MetalNative.Selector("blitCommandEncoder"));
        MetalNative.SendCopyTextureToBuffer(
            blit, MetalNative.Selector("copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"),
            image.Texture, 0, 0, default, new MtlSize { Width = width, Height = height, Depth = 1 }, buffer, 0, width * 4, width * height * 4);
        MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
        rig.Harness.Submit();
        rig.Harness.Begin();
        var bytes = rig.Harness.Read(buffer, 0, (ulong)width * height * 4);
        var texels = new uint[height, width];
        Buffer.BlockCopy(bytes, 0, texels, 0, bytes.Length);
        return texels;
    }

    // Every texel of the image: the source's inside the rectangle the two share, its own from before outside.
    private static void AssertTookRectangle(uint[,] image, uint[,] source, uint[,] before)
    {
        for (var y = 0; y < image.GetLength(0); y++)
        {
            for (var x = 0; x < image.GetLength(1); x++)
            {
                var expected = y < source.GetLength(0) && x < source.GetLength(1) ? source[y, x] : before[y, x];
                if (image[y, x] != expected)
                {
                    Assert.Fail($"texel {x},{y} is {image[y, x]:X8}, expected {expected:X8}");
                }
            }
        }
    }

    // What an image of the surface holds when it is loaded from guest memory as it is now, by a cache that knows no other.
    private static uint[,] LoadedFromGuest(Rig rig, Surface surface)
    {
        var description = surface.Request(ImageRole.Texture).Description;
        var image = new MetalCachedImage(in description, rig.Harness.Transfer.ShapeFor(in description),
            rig.Harness.Texture(rig.Harness.Transfer.ShapeFor(in description)));
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(rig.Harness, in description, SubresourceRange.First,
            new MetalGuestRange(rig.Harness.Buffer(rig.ReadGuest(description.Data.Address, description.Data.Size)), 0, description.Data.Size, 0),
            default, image.Texture, 0, description.Data.Size));
        return Texels(rig, image);
    }

    // The other size read for the first time: the drawn texels in the shared rectangle, what guest memory holds elsewhere.
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void AnotherSizeOfADrawnSurfaceIsReadWithTheRectangleTheyShare(bool grows, bool tiled)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (drawnSurface, readSurface) = grows ? (Lower(tiled), Higher(tiled)) : (Higher(tiled), Lower(tiled));
        var (drawn, _, _) = GpuWritten(rig, drawnSurface, 0x3D);
        // The rest of the larger size's bytes, and the drawn size's older ones.
        var guest = MetalTileOracle.Pattern((int)Higher(tiled).Size, 0xA7);
        rig.WriteGuest(ImageAddress + TiledOffset, guest);
        var writebacks = rig.Cache.Counters.Writebacks;

        var read = Sample(rig, readSurface);

        Assert.NotSame(drawn, read);
        AssertTookRectangle(Texels(rig, read), Texels(rig, drawn), LoadedFromGuest(rig, readSurface));
        // The size the GPU wrote keeps its bytes, and guest memory gets those and nothing of the copy.
        Assert.True(drawn.IsGpuModified);
        Assert.False(read.IsGpuModified);
        Assert.Equal(writebacks, rig.Cache.Counters.Writebacks);
        Assert.Equal(guest, rig.ReadGuest(ImageAddress + TiledOffset, (ulong)guest.Length));
        FlushAndRead(rig, drawnSurface.Offset, drawnSurface.Size);
        Assert.Equal(Texels(rig, drawn), LoadedFromGuest(rig, drawnSurface));
    }

    // Read every frame: a copy for each time the other size was drawn, none for a bind between.
    [Fact]
    public void ASizeAlreadyHeldTakesTheRectangleOncePerDraw()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var before = MetalTileOracle.Pattern((int)Higher(true).Size, 0x11);
        rig.WriteGuest(ImageAddress + TiledOffset, before);
        var read = Sample(rig, Higher(true));
        var own = Texels(rig, read);
        var drawn = Draw(rig, Lower(true));
        for (var frame = 1; frame <= 3; frame++)
        {
            Assert.Same(read, Sample(rig, Higher(true)));
            Assert.Equal(frame, rig.Cache.ResizedSiblingCopies);
            Assert.Same(read, Sample(rig, Higher(true)));
            Assert.Equal(frame, rig.Cache.ResizedSiblingCopies);
            AssertTookRectangle(Texels(rig, read), Texels(rig, drawn), own);
            Fill(rig, drawn, (byte)(0x20 * frame));
            Assert.Same(drawn, Draw(rig, Lower(true)));
        }
    }

    // Puts other texels into a drawn image, as its draw does.
    private static void Fill(Rig rig, MetalCachedImage image, byte seed)
    {
        ref readonly var description = ref image.Description;
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(rig.Harness, in description, SubresourceRange.First,
            new MetalGuestRange(rig.Harness.Buffer(MetalTileOracle.Pattern((int)description.Data.Size, seed)), 0, description.Data.Size, 0),
            default, image.Texture, 0, description.Data.Size));
    }

    // The switch itself: a new target of the other size starts with the rectangle, and the first size, sampled after it was
    // drawn, takes it back and keeps its own texels past it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ANewTargetOfAnotherSizeStartsWithTheRectangle(bool grows)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (firstSurface, secondSurface) = grows ? (Lower(true), Higher(true)) : (Higher(true), Lower(true));
        var (first, _, _) = GpuWritten(rig, firstSurface, 0x3D);
        var firstTexels = Texels(rig, first);
        rig.WriteGuest(ImageAddress + TiledOffset, MetalTileOracle.Pattern((int)Higher(true).Size, 0xA7));
        var guest = LoadedFromGuest(rig, secondSurface);

        var second = Draw(rig, secondSurface);

        AssertTookRectangle(Texels(rig, second), firstTexels, guest);
        Assert.True(second.IsGpuModified);
        Fill(rig, second, 0x66);
        Assert.Same(second, Draw(rig, secondSurface));
        Assert.Equal(1, rig.Cache.ResizedSiblingCopies);

        Assert.Same(first, Sample(rig, firstSurface));
        AssertTookRectangle(Texels(rig, first), Texels(rig, second), firstTexels);
        Assert.Equal(2, rig.Cache.ResizedSiblingCopies);

        // A held target drawn again keeps its own texels: only a new one takes the rectangle.
        Assert.Same(first, Draw(rig, firstSurface));
        Assert.Equal(2, rig.Cache.ResizedSiblingCopies);
    }

    // Guest memory was written after the GPU drew the other size, all of it or its first row of tiles: a texture there reads
    // guest memory, and no older texels go over those bytes.
    [Theory]
    [InlineData(4)]
    [InlineData(2)]
    public void GuestBytesNewerThanTheOtherSizeAreRead(int tiles)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.Cache.AliasRunSetsEnabled = true;
        var (drawn, _, _) = GpuWritten(rig, Higher(true), 0x3D);
        rig.WriteGuest(ImageAddress + TiledOffset, MetalTileOracle.Pattern((int)Higher(true).Size, 0xA7));
        rig.Cache.InvalidateMemoryFromGpu(ImageAddress + TiledOffset, (ulong)tiles * 0x10000);
        Assert.True(drawn.IsCpuDirty);
        // Three tiles, one above the other.
        var narrow = new Surface(TiledOffset, 128, 384, Tiled: true);

        var read = Sample(rig, narrow);

        Assert.Equal(0, rig.Cache.ResizedSiblingCopies);
        Assert.Equal(LoadedFromGuest(rig, narrow), Texels(rig, read));
    }

    // Two heights of one width lie row on row, so the texture gets every shared byte from memory and not a rectangle alone.
    [Fact]
    public void AnotherHeightOfTheSameRowsGoesThroughGuestMemory()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (drawn, _, _) = GpuWritten(rig, new Surface(TiledOffset, 256, 256, Tiled: true), 0x3D);

        var read = Sample(rig, new Surface(TiledOffset, 256, 128, Tiled: true));

        Assert.Equal(0, rig.Cache.ResizedSiblingCopies);
        AssertTookRectangle(Texels(rig, read), Texels(rig, drawn), Texels(rig, read));
    }

    // A clear is the same bytes through any layout, so another size reads all of it, not a rectangle.
    [Fact]
    public void AClearOfTheOtherSizeIsReadWhole()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        DrawCleared(rig, Higher(true));

        var read = Sample(rig, Lower(true));

        Assert.Equal(0, rig.Cache.ResizedSiblingCopies);
        Assert.All(Texels(rig, read).Cast<uint>(), texel => Assert.Equal(0u, texel));
    }

    // The drawn size ends at tile 4; the larger one has six tiles. A GPU store, or the guest where the larger size is watched,
    // writes the last two. Tile 4 lies in the rectangle the two share: written after the draw its bytes are newer than the
    // drawn texels and stay, on every read until the next draw; written before it, or beside the image, they are not.
    [Theory]
    [InlineData("gpu", false)]
    [InlineData("gpu", true)]
    [InlineData("cpu", true)]
    [InlineData("before", false)]
    [InlineData("beside", false)]
    public void GuestBytesPastTheDrawnSizeAreNotReplacedByItsOlderTexels(string store, bool held)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.Cache.AliasRunSetsEnabled = true;
        const ulong past = ImageAddress + TiledOffset + 0x40000;
        var drawnSurface = new Surface(TiledOffset, 256, 256, Tiled: true);
        var wide = new Surface(TiledOffset, 384, 256, Tiled: true);
        Assert.Equal(0x60000ul, wide.Size);
        rig.WriteGuest(ImageAddress + TiledOffset, MetalTileOracle.Pattern((int)wide.Size, 0x11));
        if (held) Sample(rig, wide);
        if (store == "before") rig.Cache.InvalidateMemoryFromGpu(past, 0x20000);
        var (drawn, _, _) = GpuWritten(rig, drawnSurface, 0x3D);
        rig.WriteGuest(past, MetalTileOracle.Pattern(0x20000, 0xA7));
        if (store == "gpu") rig.Cache.InvalidateMemoryFromGpu(past, 0x20000);
        if (store == "cpu") Assert.True(((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(past, 8));
        if (store == "beside") rig.Cache.InvalidateMemoryFromGpu(past + 0x20000, 0x1000);
        Assert.True(drawn is { IsGpuModified: true, IsCpuDirty: false });

        var newer = store is "gpu" or "cpu";
        var guest = LoadedFromGuest(rig, wide);
        var drawnTexels = Texels(rig, drawn);
        for (var turn = 0; turn < 2; turn++)
        {
            var read = Texels(rig, Sample(rig, wide));
            for (var y = 128; y < 256; y++)
            {
                for (var x = 128; x < 384; x++)
                {
                    var expected = !newer && x < 256 ? drawnTexels[y, x] : guest[y, x];
                    Assert.True(read[y, x] == expected, $"turn {turn}, texel {x},{y}: {read[y, x]:X8} instead of {expected:X8}");
                }
            }
        }

        Assert.Equal(newer ? 0 : 1, rig.Cache.ResizedSiblingCopies);
        Draw(rig, drawnSurface);
        Sample(rig, wide);
        Assert.Equal(newer ? 1 : 2, rig.Cache.ResizedSiblingCopies);
    }
}
