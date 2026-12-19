// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Attachments found inside a larger cached image (MetalImageCache.PlaceViewInContainer): the view counts in the image
/// that holds the target, the target's own levels and metadata slices count in its own description. Each test binds the
/// target as the recorder does (MetalRenderHost.FindAttachment, whose request it keeps) and acquires it through the
/// host's IRenderHost.AcquireColorAttachment / AcquireDepthAttachment, then checks what the pass wrote or consumed.
/// </summary>
public sealed class MetalPlacedAttachmentTests(ITestOutputHelper output)
{
    private const ulong ChainAddress = MetalPassRig.GuestBase + 0x10000;
    private const ulong ArrayAddress = MetalPassRig.GuestBase + 0x100000;
    private const ulong MetadataAddress = MetalPassRig.GuestBase + 0x400000;
    private const uint Side = 64;
    private const uint ArrayLayers = 4;
    private const uint HtileGarbage = 0xDEADBEEF;
    private const float OwnLayerDepth = 0.25f;
    private const float NeighbourLayerDepth = 0.75f;
    private const uint ClampChainLevels = 4;
    private static readonly byte[] Green = [0x00, 0xFF, 0x00, 0xFF];
    private static readonly byte[] GuestTexel =
        [MetalPassRig.GuestPattern, MetalPassRig.GuestPattern, MetalPassRig.GuestPattern, MetalPassRig.GuestPattern];

    // A one-level colour target whose address is mip 1 of a cached two-level chain draws into that mip. The host clamped
    // the view's level against the target's own one-level description, which the placement (level 1) is past, and drew
    // into the chain's level 0 instead.
    [Fact]
    public void AColourTargetAtAMipOfACachedChainDrawsIntoThatMip()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 8UL * 1024 * 1024);
        var host = rig.Host;
        var (chainSize, levels) = ChainLayout();
        ResourceSlotIdentifier chain;
        using (host.BeginPreparation())
        {
            var chainRequest = ColourChain(chainSize, levels);
            chain = host.ImageCache.FindImage(ref chainRequest);
        }

        var request = MipOneTarget(levels);
        var extent = new GpuExtent2D(Side / 2, Side / 2);
        Assert.Equal(chain, host.FindAttachment(ref request, ref extent, exactFormat: false));
        Assert.Equal(1u, request.PlacedLevel);
        Assert.Equal(1u, request.View.BaseLevel);

        var bytes = DrawGreen(rig, chain, request, extent, levels[1], chainSize);
        var levelOne = bytes.AsSpan((int)levels[1].Offset, 4).ToArray();
        var levelZero = bytes.AsSpan((int)levels[0].Offset, 4).ToArray();
        output.WriteLine($"level0={Convert.ToHexString(levelZero)} level1={Convert.ToHexString(levelOne)}");
        Assert.Equal(Green, levelOne);
        Assert.Equal(GuestTexel, levelZero);
    }

    // A colour target whose surface starts at layer 1 of a cached four-layer array, three layers long and viewing its own
    // layer 1 (array layer 2), takes the deferred DCC clear of its own slice 1: its metadata numbers its own slices, as the
    // guest's fill and FindImage's metadataBaseLayer do. Indexed by the array layer it checked slice 2, which an earlier
    // pass over that layer had consumed, so the clear was skipped and slice 1 kept it.
    [Fact]
    public void AColourTargetInsideACachedArrayTakesTheDccClearOfItsOwnSlice()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 8UL * 1024 * 1024);
        var host = rig.Host;
        var array = rig.MakeTarget(ArrayAddress, GpuFormat.R8G8B8A8Unorm, Side, Side, ArrayLayers);
        var layerBytes = array.Bytes / ArrayLayers;

        var request = DccSubTarget(ArrayAddress + layerBytes, layerBytes, layers: 3, viewLayer: 1);
        var extent = new GpuExtent2D(Side, Side);
        Assert.Equal(array.State.Image, host.FindAttachment(ref request, ref extent, exactFormat: false));
        Assert.Equal(1u, request.PlacedLayer);
        Assert.Equal(2u, request.View.BaseLayer);
        var resolution = new ColorTargetResolution(
            request, ArrayAddress + layerBytes, 3 * layerBytes, extent, 0, request.View.BaseLayer, 1, default, true, true, default);
        var target = new ColorTargetState(in resolution, 0, array.State.Image);

        // The guest clears the metadata to the "clear to register" code; the first bind registers it (a pending DCC
        // fill counts once a target names it), and a pass over own layer 2 has already taken that slice's clear.
        Assert.False(host.ImageCache.TryAbsorbDccFill(MetadataAddress, 0x1000 * 3, 0x20202020));
        using (host.BeginPreparation())
        {
            _ = ((IRenderHost)host).AcquireColorAttachment(in target);
        }

        Assert.True(host.ImageCache.IsMetadataCleared(MetadataAddress, 1));
        Assert.True(host.ImageCache.SetMetadataSlice(MetadataAddress, 2, false));

        ColorAttachmentAcquisition acquisition;
        using (host.BeginPreparation())
        {
            acquisition = ((IRenderHost)host).AcquireColorAttachment(in target);
        }

        output.WriteLine($"metadata_clear={acquisition.MetadataClear} slice0={host.ImageCache.IsMetadataCleared(MetadataAddress, 0)} " +
            $"slice1={host.ImageCache.IsMetadataCleared(MetadataAddress, 1)} slice2={host.ImageCache.IsMetadataCleared(MetadataAddress, 2)}");
        Assert.True(acquisition.MetadataClear);
        Assert.False(host.ImageCache.IsMetadataCleared(MetadataAddress, 1));
        Assert.True(host.ImageCache.IsMetadataCleared(MetadataAddress, 0));
        host.FlushCommandBuffer();
    }

    // A depth target whose surface starts at layer 1 of a cached four-layer depth array, three layers long and viewing its
    // own layer 1 (array layer 2): the bind loads and consumes the HTILE clear of its own slice 1, and the HTILE words a
    // read publishes are its slice 1's, generated from array layer 2. Indexed by the array layer, the bind consumed slice
    // 2's clear and generated the words of slice 2 (own layer 2, array layer 3) from array layer 2.
    [Fact]
    public void ADepthTargetInsideACachedArrayKeepsItsHtileOnItsOwnSlice()
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 8UL * 1024 * 1024);
        var host = rig.Host;
        var layerBytes = DepthLayerBytes();
        var htileSlice = HtileAddressing.SliceSize(Side, Side);
        Assert.True(TileGeometry.TryGetDepthSize(Side, Side, 0, GuestDepthFormat.Z32Float, GuestStencilFormat.Invalid, true,
            out _, out var htileSize, out _));
        Assert.Equal((ulong)htileSize.Size, htileSlice);
        ResourceSlotIdentifier array;
        using (host.BeginPreparation())
        {
            var arrayRequest = DepthRequest(ArrayAddress, layerBytes, ArrayLayers, viewLayer: 0, htile: false, htileSlice);
            array = host.ImageCache.FindImage(ref arrayRequest);
        }

        var words = new uint[htileSlice * 3 / 4];
        Array.Fill(words, HtileGarbage);
        rig.WriteRaw(MetadataAddress, MemoryMarshal.AsBytes(words.AsSpan()));

        var request = DepthRequest(ArrayAddress + layerBytes, layerBytes, 3, viewLayer: 1, htile: true, htileSlice);
        var extent = new GpuExtent2D(Side, Side);
        Assert.Equal(array, host.FindAttachment(ref request, ref extent, exactFormat: false));
        Assert.Equal(1u, request.PlacedLayer);
        Assert.Equal(2u, request.View.BaseLayer);
        var resolution = new DepthTargetResolution(
            request, GpuFormat.D32Sfloat, Side, Side, 1, false, true, request.Description.Data.Address,
            request.Description.Data.Size, 0, 0, MetadataAddress, htileSlice * 3, false, false, false, false);
        var state = new DepthStencilState(
            false, 0.25f, true, true, GpuCompareOp.Always, false, 0f, 1f, false, 0, false,
            StencilOperations.Default, default, StencilOperations.Default, default);
        var depth = new DepthAttachmentState(new DepthTargetState(resolution, state), array);

        using (host.BeginPreparation())
        {
            var acquisition = ((IRenderHost)host).AcquireDepthAttachment(in depth);
            output.WriteLine($"metadata_clear={acquisition.MetadataClear} slice0={host.ImageCache.IsMetadataCleared(MetadataAddress, 0)} " +
                $"slice1={host.ImageCache.IsMetadataCleared(MetadataAddress, 1)} slice2={host.ImageCache.IsMetadataCleared(MetadataAddress, 2)}");
            Assert.True(acquisition.MetadataClear);
            Assert.False(host.ImageCache.IsMetadataCleared(MetadataAddress, 1));
            Assert.True(host.ImageCache.IsMetadataCleared(MetadataAddress, 0));
            Assert.True(host.ImageCache.IsMetadataCleared(MetadataAddress, 2));

            var pass = new RenderingState { Width = Side, Height = Side, Layers = 1, ColorAttachmentCount = 0, Samples = 1 };
            pass.DepthStencilAttachment = new RenderingAttachment(
                acquisition.View, GpuFormat.D32Sfloat, BitConverter.SingleToUInt32Bits(0.25f), 0, 0, 0, true, true, true, false, false);
            host.BeginRendering(in pass);
            host.EndRendering();
        }

        host.FlushCommandBuffer();
        var published = MemoryMarshal.Cast<byte, uint>(rig.Read(MetadataAddress, htileSlice * 3)).ToArray();
        var perSlice = (int)(htileSlice / 4);
        bool Untouched(int slice) => published.AsSpan(slice * perSlice, perSlice).ToArray().All(word => word == HtileGarbage);
        output.WriteLine($"untouched: slice0={Untouched(0)} slice1={Untouched(1)} slice2={Untouched(2)}");
        Assert.True(Untouched(0));
        Assert.False(Untouched(1));
        Assert.True(Untouched(2));
    }

    // The colour clamp of a placed target is judged and targeted in the target's own levels: it applies when the view's
    // level counted in the own description is past the own chain, and yields the placement plus the own last level.
    // Case 1 pins the condition: judged by the container's level (2), a two-level target placed at chain level 2 and
    // viewing its own level 0 counted as past its chain and drew into level 3. Case 2 pins the result: without the
    // placement, a one-level target at chain level 1 viewing its own level 1 drew into level 0. The lookup places only
    // one-level targets viewing their own level 0, where the old and new formulas agree, so the placement and the view
    // are set by hand, as the clamp receives them.
    [Theory]
    [InlineData(2u, 2u, 0u, 2u)]
    [InlineData(1u, 1u, 1u, 1u)]
    public void APlacedColourTargetIsClampedAgainstItsOwnLevels(uint ownLevels, uint placed, uint ownViewLevel, uint drawn)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 8UL * 1024 * 1024);
        var host = rig.Host;
        var (chainSize, levels) = ChainLayout(ClampChainLevels);
        ResourceSlotIdentifier chain;
        using (host.BeginPreparation())
        {
            var chainRequest = ColourChain(chainSize, levels, ClampChainLevels);
            chain = host.ImageCache.FindImage(ref chainRequest);
        }

        var request = ChainTail(levels, placed, ownLevels);
        request.PlacedLevel = placed;
        request.View = request.View with { BaseLevel = placed + ownViewLevel };
        Assert.Equal(ownViewLevel, request.SurfaceBaseLevel);

        // Small enough for the level after the expected one too, so a pass clamped there still renders.
        var extent = new GpuExtent2D(Side >> (int)(drawn + 1), Side >> (int)(drawn + 1));
        var bytes = DrawGreen(rig, chain, request, extent, levels[drawn], chainSize);
        var firstTexels = Enumerable.Range(0, (int)ClampChainLevels)
            .Select(level => Convert.ToHexString(bytes.AsSpan((int)levels[level].Offset, 4))).ToArray();
        var expected = Enumerable.Range(0, (int)ClampChainLevels)
            .Select(level => level == drawn ? Convert.ToHexString(Green) : Convert.ToHexString(GuestTexel)).ToArray();
        Assert.Equal(expected, firstTexels);
    }

    // The HTILE words a depth target inside a cached array publishes are generated from the texture layer its own slice
    // was rendered to: own slice 1 of a surface starting at array layer 1 is array layer 2. Generated from the layer of
    // the slice's own number (array layer 1, which holds another depth here) they encode the neighbour's depth, which
    // the test above, checking only that the slice was written, cannot see. The expected words are what an unplaced
    // depth target cleared to the same depth publishes.
    [Fact]
    public void ADepthTargetInsideACachedArrayGeneratesItsHtileFromItsOwnLayer()
    {
        if (!RequireDevice()) return;
        var ownWords = PlainDepthHtile(OwnLayerDepth);
        // The two depths must encode differently, or the comparison below cannot tell the layers apart.
        Assert.NotEqual(ownWords, PlainDepthHtile(NeighbourLayerDepth));

        using var rig = new MetalPassRig(Device.Value, 8UL * 1024 * 1024);
        var host = rig.Host;
        var layerBytes = DepthLayerBytes();
        var htileSlice = HtileAddressing.SliceSize(Side, Side);
        ResourceSlotIdentifier array;
        using (host.BeginPreparation())
        {
            var arrayRequest = DepthRequest(ArrayAddress, layerBytes, ArrayLayers, viewLayer: 0, htile: false, htileSlice);
            array = host.ImageCache.FindImage(ref arrayRequest);
        }

        // Array layer 1 takes the neighbour depth.
        var extent = new GpuExtent2D(Side, Side);
        var neighbour = DepthRequest(ArrayAddress, layerBytes, ArrayLayers, viewLayer: 1, htile: false, htileSlice);
        Assert.Equal(array, host.FindAttachment(ref neighbour, ref extent, exactFormat: false));
        ClearDepth(host, neighbour, array, NeighbourLayerDepth);

        // Own layer 1 of the three-layer surface starting at array layer 1 is array layer 2: it takes the own depth.
        var request = DepthRequest(ArrayAddress + layerBytes, layerBytes, 3, viewLayer: 1, htile: true, htileSlice);
        Assert.Equal(array, host.FindAttachment(ref request, ref extent, exactFormat: false));
        Assert.Equal(1u, request.PlacedLayer);
        Assert.Equal(2u, request.View.BaseLayer);
        ClearDepth(host, request, array, OwnLayerDepth);

        host.FlushCommandBuffer();
        var published = MemoryMarshal.Cast<byte, uint>(rig.Read(MetadataAddress + htileSlice, htileSlice)).ToArray();
        output.WriteLine($"slice1 word0=0x{published[0]:X8} expected=0x{ownWords[0]:X8}");
        Assert.Equal(ownWords, published);
    }

    // One green quad into the target `request` names, drawn at `level` of the chain; returns the chain's guest bytes.
    private static byte[] DrawGreen(
        MetalPassRig rig, ResourceSlotIdentifier chain, in ImageRequest request, GpuExtent2D extent, TileLevelSpan level,
        ulong chainSize)
    {
        var host = rig.Host;
        var resolution = new ColorTargetResolution(
            request, ChainAddress + level.Offset, level.Size, extent, request.View.BaseLevel, request.View.BaseLayer, 1,
            default, false, false, default);
        var target = new MetalPassRig.Target(
            new ColorTargetState(in resolution, 0, chain), GpuFormat.R8G8B8A8Unorm, extent.Width, extent.Height,
            resolution.BaseAddress, resolution.BackingSize);
        var pipeline = rig.Pipeline([GpuFormat.R8G8B8A8Unorm], ["0.0f, 1.0f, 0.0f, 1.0f"]);
        using (host.BeginPreparation())
        {
            rig.Draw(pipeline, [target]);
            host.EndRendering();
        }

        host.FlushCommandBuffer();
        return rig.Read(ChainAddress, chainSize);
    }

    // A linear RGBA8 64x64 mip chain, laid out as the console lays it out (TileGeometry).
    private static (ulong Size, TileLevelSpan[] Levels) ChainLayout(uint levelCount = 2)
    {
        var levels = new TileLevelSpan[TiledSurfaceLayout.MaxLevels];
        Assert.True(TileGeometry.TryGetTextureSize(
            GuestPixelFormat.Bits8_8_8_8UNorm, Side, Side, levelCount, GuestTileMode.Linear, out var total, levels, null));
        return (total.Size, levels);
    }

    private static uint LevelPitch(uint level) =>
        TileGeometry.TexturePitch(GuestPixelFormat.Bits8_8_8_8UNorm, Side >> (int)level, GuestTileMode.Linear);

    private static ImageRequest ColourChain(ulong size, TileLevelSpan[] levels, uint levelCount = 2)
    {
        var description = ColourDescription(ChainAddress, size, Side, LevelPitch(0), 1);
        description.Resources = new SubresourceCount(levelCount, 1);
        for (var level = 0; level < levelCount; level++)
        {
            description.MipLayout[level] = new MipLevelLayout
            {
                Offset = levels[level].Offset, Size = levels[level].Size, Pitch = LevelPitch((uint)level), Height = Side >> level,
            };
        }

        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LevelCount = levelCount,
            LayerCount = 1,
            Usage = GpuImageUsage.SampledBit,
        };
        return new ImageRequest(description, view, ImageRole.Texture);
    }

    private static ImageRequest MipOneTarget(TileLevelSpan[] levels)
    {
        var description = ColourDescription(ChainAddress + levels[1].Offset, levels[1].Size, Side / 2, LevelPitch(1), 1);
        return new ImageRequest(description, TargetView(viewLayer: 0), ImageRole.ColorTarget);
    }

    // A colour target whose own description is `count` levels of the chain from `first` on, viewing its own level 0.
    private static ImageRequest ChainTail(TileLevelSpan[] levels, uint first, uint count)
    {
        var origin = levels[first].Offset;
        var last = levels[first + count - 1];
        var side = Side >> (int)first;
        var description = ColourDescription(ChainAddress + origin, last.Offset + last.Size - origin, side, LevelPitch(first), 1);
        description.Resources = new SubresourceCount(count, 1);
        for (var level = 0; level < count; level++)
        {
            var span = levels[first + level];
            description.MipLayout[level] = new MipLevelLayout
            {
                Offset = span.Offset - origin, Size = span.Size, Pitch = LevelPitch(first + (uint)level), Height = side >> level,
            };
        }

        return new ImageRequest(description, TargetView(viewLayer: 0), ImageRole.ColorTarget);
    }

    private static ImageRequest DccSubTarget(ulong address, ulong layerBytes, uint layers, uint viewLayer)
    {
        var description = ColourDescription(address, layerBytes * layers, Side, Side, layers);
        description.Metadata.Kind = MetadataKind.Dcc;
        description.Metadata.Range = new GuestSpan(MetadataAddress, 0);
        description.Metadata.ColorMetadataBaseLayer = viewLayer;
        return new ImageRequest(description, TargetView(viewLayer), ImageRole.ColorTarget);
    }

    private static ImageDescription ColourDescription(ulong address, ulong size, uint side, uint pitch, uint layers)
    {
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, size);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(side, side, 1);
        description.Resources = new SubresourceCount(1, layers);
        description.Pitch = pitch;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = pitch, Height = side };
        return description;
    }

    private static ImageViewDescription TargetView(uint viewLayer) => ImageViewDescription.Default with
    {
        Format = GpuFormat.R8G8B8A8Unorm,
        Type = GpuImageViewType.Type2D,
        Aspect = GpuImageAspect.ColorBit,
        BaseLayer = viewLayer,
        LayerCount = 1,
        Usage = GpuImageUsage.ColorAttachmentBit,
    };

    private static ulong DepthLayerBytes()
    {
        Assert.True(TileGeometry.TryGetDepthSize(Side, Side, 0, GuestDepthFormat.Z32Float,
            GuestStencilFormat.Invalid, false, out _, out _, out var depthSize));
        return (ulong)depthSize.Size;
    }

    // A D32 depth surface of `layers` slices at `address`, viewing `viewLayer`; with `htile`, its HTILE at
    // MetadataAddress (slice 0 of the surface, as DB_HTILE_DATA_BASE names it).
    private static ImageRequest DepthRequest(ulong address, ulong layerBytes, uint layers, uint viewLayer, bool htile, ulong htileSlice)
    {
        var size = layerBytes * layers;
        var pitch = TileGeometry.DepthPitch(Side, 4);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, size);
        description.PixelFormat = GpuFormat.D32Sfloat;
        description.GuestFormat = GuestPixelFormat.Bits32Float;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(Side, Side, 1);
        description.Resources = new SubresourceCount(1, layers);
        description.Pitch = pitch;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Depth;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = pitch, Height = Side };
        if (htile)
        {
            description.Metadata.Kind = MetadataKind.Htile;
            description.Metadata.Range = new GuestSpan(MetadataAddress, htileSlice * layers);
        }

        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.D32Sfloat,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.DepthBit,
            BaseLayer = viewLayer,
            LayerCount = 1,
            Usage = ImageRequestBuilders.DepthTargetUsage,
        };
        return new ImageRequest(description, view, ImageRole.DepthTarget);
    }

    // A pass that clears the bound depth target to `depth`; a target with HTILE (at MetadataAddress) has its words
    // generated when they are next read.
    private static void ClearDepth(MetalRenderHost host, in ImageRequest request, ResourceSlotIdentifier image, float depth)
    {
        var htile = request.Description.Metadata.Kind == MetadataKind.Htile;
        var resolution = new DepthTargetResolution(
            request, GpuFormat.D32Sfloat, Side, Side, 1, false, htile, request.Description.Data.Address,
            request.Description.Data.Size, 0, 0, htile ? MetadataAddress : 0, htile ? request.Description.Metadata.Range.Size : 0,
            false, false, false, false);
        var state = new DepthStencilState(
            false, depth, true, true, GpuCompareOp.Always, false, 0f, 1f, false, 0, false,
            StencilOperations.Default, default, StencilOperations.Default, default);
        var binding = new DepthAttachmentState(new DepthTargetState(resolution, state), image);
        using (host.BeginPreparation())
        {
            var acquisition = ((IRenderHost)host).AcquireDepthAttachment(in binding);
            var pass = new RenderingState { Width = Side, Height = Side, Layers = 1, ColorAttachmentCount = 0, Samples = 1 };
            pass.DepthStencilAttachment = new RenderingAttachment(
                acquisition.View, GpuFormat.D32Sfloat, BitConverter.SingleToUInt32Bits(depth), 0, 0, 0, true, true, true, false, false);
            host.BeginRendering(in pass);
            host.EndRendering();
        }
    }

    // The HTILE words an unplaced one-layer depth target publishes after a pass that cleared it to `depth`.
    private static uint[] PlainDepthHtile(float depth)
    {
        using var rig = new MetalPassRig(Device.Value, 8UL * 1024 * 1024);
        var host = rig.Host;
        var htileSlice = HtileAddressing.SliceSize(Side, Side);
        var request = DepthRequest(ArrayAddress, DepthLayerBytes(), 1, viewLayer: 0, htile: true, htileSlice);
        var extent = new GpuExtent2D(Side, Side);
        ResourceSlotIdentifier image;
        using (host.BeginPreparation())
        {
            image = host.FindAttachment(ref request, ref extent, exactFormat: false);
        }

        ClearDepth(host, request, image, depth);
        host.FlushCommandBuffer();
        return MemoryMarshal.Cast<byte, uint>(rig.Read(MetadataAddress, htileSlice)).ToArray();
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Placed attachments are acquired on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
