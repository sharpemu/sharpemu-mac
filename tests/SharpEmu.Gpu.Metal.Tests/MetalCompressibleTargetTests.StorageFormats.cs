// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Storage bindings through the image cache whose view format differs from the image's (upstream 40d6eee47e and
/// 8c32abf9dd): a packed 16-bit image is bound through a writable R16Uint view, a 32_SINT or 32_32_FLOAT atomic image
/// through the R32Uint or RG32Uint view its atomics run on, and a view of a format no shader can write is counted.
/// MetalPackedStorageImageTests and MetalImageAtomicExecutionTests run the translated shaders over the same views.
/// </summary>
public sealed unsafe partial class MetalCompressibleTargetTests
{
    private const ulong Writable = Mtl.TextureUsageShaderWrite | Mtl.TextureUsagePixelFormatView;

    [Theory]
    [InlineData(GpuFormat.B5G6R5UnormPack16, GuestPixelFormat.Bits5_6_5UNorm, 2u, GpuFormat.R16Uint, MtlFormat.R16Uint)]
    [InlineData(GpuFormat.R32Sint, GuestPixelFormat.Bits32SInt, 4u, GpuFormat.R32Uint, MtlFormat.R32Uint)]
    [InlineData(GpuFormat.R32Sfloat, GuestPixelFormat.Bits32Float, 4u, GpuFormat.R32Uint, MtlFormat.R32Uint)]
    [InlineData(GpuFormat.R32G32Sfloat, GuestPixelFormat.Bits32_32Float, 8u, GpuFormat.R32G32Uint, MtlFormat.Rg32Uint)]
    public void AStorageBindingReinterpretsTheImageThroughAWritableUintView(
        GpuFormat imageFormat, GuestPixelFormat guestFormat, uint bytesPerBlock, GpuFormat viewFormat, ulong expectedView)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var sampled = FormatRequest(imageFormat, guestFormat, bytesPerBlock, imageFormat, ImageRole.Texture);
        var identifier = rig.Cache.FindImage(ref sampled);
        rig.Cache.AcquireTextureView(identifier, sampled);

        var storage = FormatRequest(imageFormat, guestFormat, bytesPerBlock, viewFormat, ImageRole.StorageImage);
        var view = rig.Cache.AcquireTextureView(identifier, storage);

        var image = rig.Cache.GetImage(identifier);
        Assert.NotEqual(image.Texture, view);
        Assert.Equal(expectedView, (ulong)MetalNative.Send(view, MetalNative.Selector("pixelFormat")));
        Assert.Equal(Writable, image.Shape.Usage & Writable);
        Assert.True(MetalV2Formats.IsShaderWritable(expectedView));
        Assert.Equal(0, rig.Cache.UnwritableStorageViews);
    }

    // The request builders never ask for it (ViewFormatRules.PackedStorageFormat), so a storage view in the packed
    // format itself, whose stores Metal leaves undefined, is reported.
    [Fact]
    public void AStorageViewOfAPackedFormatIsCountedAsUnwritable()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var storage = FormatRequest(GpuFormat.B5G6R5UnormPack16, GuestPixelFormat.Bits5_6_5UNorm, 2,
            GpuFormat.B5G6R5UnormPack16, ImageRole.StorageImage);
        var identifier = rig.Cache.FindImage(ref storage);

        rig.Cache.AcquireTextureView(identifier, storage);

        Assert.Equal(1, rig.Cache.UnwritableStorageViews);
    }

    // The device answer behind MetalV2Formats.IsShaderWritable, taken under the Metal API validation layer on an M4: of
    // the colour formats MtlFormat names, exactly the four packed 16-bit ones are refused for write access.
    [Fact]
    public void OnlyThePackedSixteenBitColourFormatsAreUnwritableAndTheirUintTwinIsR16Uint()
    {
        ulong[] packed = [MtlFormat.B5G6R5Unorm, MtlFormat.A1Bgr5Unorm, MtlFormat.Abgr4Unorm, MtlFormat.Bgr5A1Unorm];
        var colour = typeof(MtlFormat).GetFields()
            .Select(static field => (ulong)field.GetValue(null)!)
            .Where(static format => format is > 0 and < 130)
            .ToArray();
        Assert.Equal(packed, colour.Where(static format => !MetalV2Formats.IsShaderWritable(format)).ToArray());
        Assert.All(packed, static format => Assert.Equal(MtlFormat.R16Uint, MetalV2Formats.UintStorageFormat(format)));
        Assert.All(colour.Except(packed), static format => Assert.Equal(MtlFormat.Invalid, MetalV2Formats.UintStorageFormat(format)));
        Assert.False(MetalV2Formats.IsShaderWritable(MtlFormat.Depth32Float));
        Assert.False(MetalV2Formats.IsShaderWritable(MtlFormat.Bc7RgbaUnorm));
    }

    // MetalRenderHost answers NonUniformSampledImageIndexingEnabled from the device's argument buffer tier: every Apple
    // GPU has tier 2 (MetalNonUniformTextureIndexTests runs the divergent index).
    [Fact]
    public void TheHostIndexesTextureArraysNonUniformlyOnAnAppleGpu()
    {
        if (!RequireDevice()) return;
        Assert.True(MetalRenderHost.PrewarmNonUniformSampledImageIndexing);
    }

    // A linear 64x64 surface of the format, viewed as viewFormat.
    private static ImageRequest FormatRequest(GpuFormat format, GuestPixelFormat guestFormat, uint bytesPerBlock,
        GpuFormat viewFormat, ImageRole role)
    {
        var size = (ulong)Side * Side * bytesPerBlock;
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(ImageAddress, size);
        description.PixelFormat = format;
        description.GuestFormat = guestFormat;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(Side, Side, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = Side;
        description.BytesPerBlock = bytesPerBlock;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = Side, Height = Side };
        var view = ImageViewDescription.Default with
        {
            Format = viewFormat,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = role == ImageRole.StorageImage ? GpuImageUsage.StorageBit : GpuImageUsage.SampledBit,
        };
        return new ImageRequest(description, view, role);
    }
}
