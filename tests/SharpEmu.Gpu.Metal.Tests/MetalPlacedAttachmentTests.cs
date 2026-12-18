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
    private static readonly byte[] Green = [0x00, 0xFF, 0x00, 0xFF];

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

        var resolution = new ColorTargetResolution(
            request, ChainAddress + levels[1].Offset, levels[1].Size, extent, request.View.BaseLevel, request.View.BaseLayer, 1,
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
        var bytes = rig.Read(ChainAddress, chainSize);
        var levelOne = bytes.AsSpan((int)levels[1].Offset, 4).ToArray();
        var levelZero = bytes.AsSpan((int)levels[0].Offset, 4).ToArray();
        output.WriteLine($"level0={Convert.ToHexString(levelZero)} level1={Convert.ToHexString(levelOne)}");
        Assert.Equal(Green, levelOne);
        Assert.Equal(new byte[] { MetalPassRig.GuestPattern, MetalPassRig.GuestPattern, MetalPassRig.GuestPattern, MetalPassRig.GuestPattern }, levelZero);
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

    // A linear RGBA8 64x64 chain of two levels, laid out as the console lays it out (TileGeometry).
    private static (ulong Size, TileLevelSpan[] Levels) ChainLayout()
    {
        var levels = new TileLevelSpan[TiledSurfaceLayout.MaxLevels];
        Assert.True(TileGeometry.TryGetTextureSize(
            GuestPixelFormat.Bits8_8_8_8UNorm, Side, Side, 2, GuestTileMode.Linear, out var total, levels, null));
        return (total.Size, levels);
    }

    private static uint LevelPitch(uint level) =>
        TileGeometry.TexturePitch(GuestPixelFormat.Bits8_8_8_8UNorm, Side >> (int)level, GuestTileMode.Linear);

    private static ImageRequest ColourChain(ulong size, TileLevelSpan[] levels)
    {
        var description = ColourDescription(ChainAddress, size, Side, LevelPitch(0), 1);
        description.Resources = new SubresourceCount(2, 1);
        description.MipLayout[0] = new MipLevelLayout { Offset = levels[0].Offset, Size = levels[0].Size, Pitch = LevelPitch(0), Height = Side };
        description.MipLayout[1] = new MipLevelLayout { Offset = levels[1].Offset, Size = levels[1].Size, Pitch = LevelPitch(1), Height = Side / 2 };
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LevelCount = 2,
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
