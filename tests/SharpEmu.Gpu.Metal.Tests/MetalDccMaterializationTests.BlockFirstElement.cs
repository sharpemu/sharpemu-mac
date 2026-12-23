// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// DCC key 0x10 (MetalImageCache.BlockFirstElement.cs): a layer whose keys all hold it reads as the first element of each
// 256-byte block of its own memory.
public sealed unsafe partial class MetalDccMaterializationTests
{
    // A 256x256 RGBA8 target of three layers, four 64 KiB tiles each: no byte of it is padding.
    private const uint BlockSide = 256;
    private const uint BlockLayers = 3;
    private const ulong BlockLayerSize = BlockSide * BlockSide * 4;
    private const ulong BlockImageSize = BlockLayerSize * BlockLayers;
    private const ulong BlockImageAddress = GuestBase + 0x100000;

    private static ImageRequest BlockRequest(
        Rig rig, ImageRole role, bool dcc = true, uint firstLayer = 0, uint layers = BlockLayers, GpuFormat format = GpuFormat.R8G8B8A8Unorm)
    {
        var request = rig.Request(role);
        var description = request.Description;
        description.Data = new GuestSpan(BlockImageAddress + (firstLayer * BlockLayerSize), layers * BlockLayerSize);
        description.PixelFormat = format;
        description.GuestFormat = format == GpuFormat.R32Uint ? GuestPixelFormat.Bits32UInt : GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(BlockSide, BlockSide, 1);
        description.Resources = new SubresourceCount(1, layers);
        description.TileMode = GuestTileMode.RenderTarget;
        description.Pitch = BlockSide;
        description.MipLayout[0] = new MipLevelLayout
        {
            Offset = 0, Size = layers * BlockLayerSize, Pitch = BlockSide, Height = BlockSide,
        };
        description.Metadata.Range = new GuestSpan(MetadataAddress, SliceSize * layers);
        if (!dcc)
        {
            description.Metadata = default;
        }

        var view = request.View with
        {
            Format = format,
            Type = layers == 1 ? GpuImageViewType.Type2D : GpuImageViewType.Type2DArray,
            LayerCount = layers,
        };
        return new ImageRequest(description, view, role);
    }

    private static void FillKeys(Rig rig, params byte[] codes)
    {
        for (var layer = 0; layer < codes.Length; layer++)
        {
            Assert.True(rig.Backing.TryWriteBacking(
                MetadataAddress + (SliceSize * (ulong)layer), Enumerable.Repeat(codes[layer], (int)SliceSize).ToArray()));
        }

        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize * (ulong)codes.Length);
    }

    private static MetalCachedImage Bind(Rig rig, ImageRequest request)
    {
        var identifier = rig.Cache.FindImage(ref request);
        if (request.Role == ImageRole.ColorTarget)
        {
            rig.Cache.AcquireColorTargetView(identifier, in request);
        }
        else
        {
            rig.Cache.AcquireTextureView(identifier, in request);
        }

        NextBuffer(rig);
        return rig.Cache.GetImage(identifier);
    }

    // What the image's texture holds, laid out as its guest bytes.
    private static byte[] ReadTexels(Rig rig, MetalCachedImage image)
    {
        var size = image.Description.Data.Size;
        var buffer = rig.Harness.Buffer(size);
        Assert.True(rig.Harness.Transfer.EncodeTextureToGuest(
            rig.Harness, image.Description, new SubresourceRange(0, 1, 0, image.Description.Resources.Layers), image.Texture,
            new MetalGuestRange(buffer, 0, size, 0), default, 0, size));
        NextBuffer(rig);
        return rig.Harness.Read(buffer, 0, size);
    }

    private static void StoreTexels(Rig rig, MetalCachedImage image, byte[] bytes)
    {
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
            rig.Harness, image.Description, new SubresourceRange(0, 1, 0, image.Description.Resources.Layers),
            new MetalGuestRange(rig.Harness.Buffer(bytes), 0, (ulong)bytes.Length, 0), default, image.Texture, 0,
            (ulong)bytes.Length));
        NextBuffer(rig);
    }

    private static byte[] BlockBytes(uint seed, uint layers = BlockLayers) =>
        MetalTileOracle.Pattern((int)(layers * BlockLayerSize), seed);

    // The bytes with these layers read as the first elements of their blocks.
    private static byte[] Expanded(byte[] bytes, params uint[] layers)
    {
        var expected = (byte[])bytes.Clone();
        foreach (var layer in layers)
        {
            var start = (int)(layer * BlockLayerSize);
            MetalImageTransferTests.FirstElements(bytes.AsSpan(start, (int)BlockLayerSize), 4).CopyTo(expected, start);
        }

        return expected;
    }

    [Theory]
    [InlineData(ImageRole.ColorTarget)]
    [InlineData(ImageRole.Texture)]
    public void AFirstElementKeyFillsItsLayerFromMemoryOnceForEachFillOfTheKeys(ImageRole role)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var guest = BlockBytes(11);
        rig.Backing.TryWriteBacking(BlockImageAddress, guest);
        FillKeys(rig, 0x55, 0x10, 0x55);

        var image = Bind(rig, BlockRequest(rig, role));
        var expected = Expanded(guest, 1);
        Assert.Equal(1, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(expected, ReadTexels(rig, image));
        Assert.True(image.IsGpuModified);
        Assert.False(image.IsCpuDirty);

        // The keys are claimed: what is drawn over the layer afterwards stays.
        var drawn = BlockBytes(12);
        StoreTexels(rig, image, drawn);
        Assert.Same(image, Bind(rig, BlockRequest(rig, role)));
        Assert.Equal(0, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(drawn, ReadTexels(rig, image));

        // New first elements and new keys: again, over what was drawn.
        guest = BlockBytes(13);
        rig.Backing.TryWriteBacking(BlockImageAddress, guest);
        rig.Cache.InvalidateMemoryFromGpu(BlockImageAddress, BlockImageSize);
        FillKeys(rig, 0x10, 0x55, 0x10);
        Assert.Same(image, Bind(rig, BlockRequest(rig, role)));
        Assert.Equal(2, rig.Cache.TakeDccBlockExpansions());
        expected = Expanded(guest, 0, 2);
        Assert.Equal(expected, ReadTexels(rig, image));

        // The image owns them, so memory takes them when it is read.
        rig.Cache.FlushGpuWrites(BlockImageAddress, BlockImageSize, MetalWritebackCause.HostRead);
        NextBuffer(rig);
        var stored = new byte[BlockImageSize];
        Assert.True(rig.Backing.TryReadBacking(BlockImageAddress, stored));
        Assert.Equal(expected, stored);
        Assert.Equal(0, rig.Owner.Clears);
        Assert.Equal(0, rig.Owner.Fills);
    }

    // The elements are the newest ones stored there, whichever image stored them.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFirstElementKeyReadsWhatTheGpuDrewOverTheLayer(bool throughAnother)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Backing.TryWriteBacking(BlockImageAddress, BlockBytes(21));
        FillKeys(rig, 0x55, 0x55, 0x55);
        var image = Bind(rig, BlockRequest(rig, ImageRole.ColorTarget));
        var drawn = BlockBytes(22);
        StoreTexels(rig, image, drawn);
        if (throughAnother)
        {
            // An integer target over the last two layers.
            var request = BlockRequest(rig, ImageRole.ColorTarget, dcc: false, firstLayer: 1, layers: 2, format: GpuFormat.R32Uint);
            var other = Bind(rig, request);
            Assert.NotSame(image, other);
            var newer = BlockBytes(23, layers: 2);
            StoreTexels(rig, other, newer);
            newer.CopyTo(drawn, (int)BlockLayerSize);
        }

        FillKeys(rig, 0x55, 0x55, 0x10);
        Assert.Same(image, Bind(rig, BlockRequest(rig, ImageRole.ColorTarget)));

        Assert.Equal(1, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(Expanded(drawn, 2), ReadTexels(rig, image));
    }

    // Slices next to each other join when they hold one kind of key.
    [Fact]
    public void AFirstElementKeyDoesNotJoinAColourKey()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var guest = BlockBytes(31);
        rig.Backing.TryWriteBacking(BlockImageAddress, guest);
        FillKeys(rig, 0x00, 0x10, 0x10);

        var image = Bind(rig, BlockRequest(rig, ImageRole.ColorTarget));

        // The suite's host records a clear without making it, so the first layer keeps its guest bytes.
        Assert.Equal(new SubresourceRange(0, 1, 0, 1), Assert.Single(rig.Owner.ClearRanges));
        Assert.Equal(2, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(1, rig.Cache.TakeDccSlicesCoalesced());
        Assert.Equal(Expanded(guest, 1, 2), ReadTexels(rig, image));
    }

    // A fill of the keys recorded just before the target binds is applied there, while its bytes are in flight, and not
    // after the draws.
    [Fact]
    public void AFirstElementFillStillInFlightIsAppliedBeforeTheDraw()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var guest = BlockBytes(41, layers: 1);
        rig.Backing.TryWriteBacking(BlockImageAddress, guest);
        FillKeys(rig, 0x55);
        var request = BlockRequest(rig, ImageRole.ColorTarget, layers: 1);
        Bind(rig, request);

        Assert.False(rig.Cache.TryAbsorbDccFill(MetadataAddress, SliceSize, 0x10101010));
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);
        rig.Owner.Pending = true;
        var image = Bind(rig, request);
        Assert.Equal(1, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(Expanded(guest, 0), ReadTexels(rig, image));

        var drawn = BlockBytes(42, layers: 1);
        StoreTexels(rig, image, drawn);
        rig.Owner.Pending = false;
        FillKeysWithoutTellingTheCache(rig, 0x10);
        Assert.Same(image, Bind(rig, request));
        Assert.Equal(0, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(0, rig.Cache.TakeDccClearsDropped());
        Assert.Equal(drawn, ReadTexels(rig, image));
    }

    private static void FillKeysWithoutTellingTheCache(Rig rig, byte code) => rig.FillMetadata(code);

    // A slice with one other key is no uniform clear, and a linear surface has no blocks: keys and texels stay.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFirstElementKeyThatProvesNothingLeavesTheImage(bool linear)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = linear ? rig.Request(ImageRole.ColorTarget) : BlockRequest(rig, ImageRole.ColorTarget, layers: 1);
        var guest = MetalTileOracle.Pattern((int)request.Description.Data.Size, 51);
        rig.Backing.TryWriteBacking(request.Description.Data.Address, guest);
        FillKeys(rig, 0x10);
        if (!linear)
        {
            rig.Backing.TryWriteBacking(MetadataAddress + SliceSize - 1, [0xFF]);
        }

        var keys = rig.ReadMetadata();
        for (var lookup = 0; lookup < 2; lookup++)
        {
            var image = rig.Cache.GetImage(rig.Cache.FindImage(ref request));
            Assert.False(image.IsGpuModified);
            Assert.True(image.IsCpuDirty);
        }

        Assert.Equal(0, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(0, rig.Owner.Clears);
        Assert.Equal(keys, rig.ReadMetadata());
    }

    // The host fills the keys, or a GPU fill of them is still in flight at a first lookup; the GPU then stores the first
    // elements through a view without DCC, and the surface is bound with its keys. It reads as the first elements,
    // whichever of the two came first.
    [Theory]
    [InlineData("gpu-fill")]
    [InlineData("host-fill")]
    [InlineData("deferred")]
    public void FirstElementsStoredAfterTheKeysAreExpanded(string fill)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Backing.TryWriteBacking(BlockImageAddress, BlockBytes(61, layers: 1));
        FillKeys(rig, 0x55);
        var image = Bind(rig, BlockRequest(rig, ImageRole.ColorTarget, layers: 1));

        rig.FillMetadata(0x10);
        if (fill == "host-fill")
        {
            rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0x10101010);
        }
        else
        {
            rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);
        }

        if (fill == "deferred")
        {
            rig.Owner.Pending = true;
            Bind(rig, BlockRequest(rig, ImageRole.Texture, layers: 1));
            rig.Owner.Pending = false;
        }

        Assert.Same(image, Bind(rig, BlockRequest(rig, ImageRole.ColorTarget, dcc: false, layers: 1)));
        var stored = BlockBytes(62, layers: 1);
        StoreTexels(rig, image, stored);

        Assert.Same(image, Bind(rig, BlockRequest(rig, ImageRole.Texture, layers: 1)));

        Assert.Equal((1L, 0L, 0L),
            (rig.Cache.TakeDccBlockExpansions(), rig.Cache.TakeDccLateClearsSkipped(), rig.Cache.TakeDccClearsDropped()));
        Assert.Equal(Expanded(stored, 0), ReadTexels(rig, image));
    }

    // A target drawn with its keys while their fill was in flight: the draw changed the keys on the console, so what it drew
    // is not read as first elements once the fill has settled.
    [Fact]
    public void AFirstElementKeyDeferredByADrawLeavesWhatItDrew()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Backing.TryWriteBacking(BlockImageAddress, BlockBytes(63, layers: 1));
        FillKeys(rig, 0x55);
        Bind(rig, BlockRequest(rig, ImageRole.ColorTarget, layers: 1));
        FillKeys(rig, 0x10);
        rig.Owner.Pending = true;
        var image = Bind(rig, BlockRequest(rig, ImageRole.ColorTarget, layers: 1));
        var drawn = BlockBytes(64, layers: 1);
        StoreTexels(rig, image, drawn);
        rig.Owner.Pending = false;

        Assert.Same(image, Bind(rig, BlockRequest(rig, ImageRole.Texture, layers: 1)));

        Assert.Equal((0L, 1L), (rig.Cache.TakeDccBlockExpansions(), rig.Cache.TakeDccClearsDropped()));
        Assert.Equal(drawn, ReadTexels(rig, image));
    }

    // An expansion that could not be made leaves the keys to the next lookup, unless its own was a draw's: what that drew
    // stays.
    [Theory]
    [InlineData(ImageRole.Texture)]
    [InlineData(ImageRole.ColorTarget)]
    public void AnExpansionThatFailedIsMadeAtTheNextLookup(ImageRole role)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Backing.TryWriteBacking(BlockImageAddress, BlockBytes(71, layers: 1));
        FillKeys(rig, 0x55);
        var image = Bind(rig, BlockRequest(rig, ImageRole.ColorTarget, layers: 1));
        var texels = BlockBytes(72, layers: 1);
        StoreTexels(rig, image, texels);
        FillKeys(rig, 0x10);

        rig.Cache.RefuseWritebackForTest = _ => true;
        Assert.Same(image, Bind(rig, BlockRequest(rig, role, layers: 1)));
        Assert.Equal(0, rig.Cache.TakeDccBlockExpansions());
        rig.Cache.RefuseWritebackForTest = null;
        if (role == ImageRole.ColorTarget)
        {
            StoreTexels(rig, image, texels = BlockBytes(73, layers: 1));
        }

        for (var lookup = 0; lookup < 2; lookup++)
        {
            Assert.Same(image, Bind(rig, BlockRequest(rig, ImageRole.Texture, layers: 1)));
        }

        Assert.Equal(role == ImageRole.Texture ? 1 : 0, rig.Cache.TakeDccBlockExpansions());
        Assert.Equal(role == ImageRole.Texture ? Expanded(texels, 0) : texels, ReadTexels(rig, image));
    }
}
