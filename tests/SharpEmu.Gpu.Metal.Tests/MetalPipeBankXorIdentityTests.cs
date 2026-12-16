// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Upstream #1239 (936a7a6f3): the pipe/bank XOR of an XOR tile mode is part of an image's tiling
/// (ImageDescription.SameTiling). Two surfaces at one address that differ only in it lay their texels
/// out differently, so the Metal cache must not hand one out for the other.
/// </summary>
public sealed class MetalPipeBankXorIdentityTests(ITestOutputHelper output)
{
    private const uint Side = 64;

    private static ImageDescription Description(ulong address, uint pipeBankXor)
    {
        var bytes = (ulong)Side * Side * 4;
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, bytes);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(Side, Side, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = Side;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.PipeBankXor = pipeBankXor;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = bytes, Pitch = Side, Height = Side };
        return description;
    }

    [Fact]
    public void TexelLayoutsDifferingOnlyInPipeBankXorAreNotTheSame()
    {
        var a = Description(MetalPassRig.GuestBase, 0);
        var b = Description(MetalPassRig.GuestBase, 3);
        Assert.True(MetalImageCache.SameTexelLayout(in a, in a));
        Assert.False(MetalImageCache.SameTexelLayout(in a, in b));
        // The layer-subset device copy pairs layers byte for byte: another XOR decodes the bytes differently.
        Assert.True(MetalImageTransfer.SameLayerShape(in a, in a));
        Assert.False(MetalImageTransfer.SameLayerShape(in a, in b));
    }

    [Fact]
    public void ARequestWithAnotherPipeBankXorGetsAnotherImage()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Images are created on the device only behind the exclusive device gate.");
            return;
        }

        var device = MetalNative.MTLCreateSystemDefaultDevice();
        Assert.NotEqual(0, device);
        using var rig = new MetalPassRig(device, 1024 * 1024);
        var address = MetalPassRig.GuestBase + 0x10000;
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = GpuImageUsage.SampledBit,
        };

        var first = new ImageRequest(Description(address, 0), view, ImageRole.Texture);
        var same = new ImageRequest(Description(address, 0), view, ImageRole.Texture);
        var other = new ImageRequest(Description(address, 3), view, ImageRole.Texture);
        var firstImage = rig.Host.ImageCache.FindImage(ref first);
        Assert.Equal(firstImage, rig.Host.ImageCache.FindImage(ref same));
        var otherImage = rig.Host.ImageCache.FindImage(ref other);
        Assert.Equal(3u, rig.Host.ImageCache.GetImage(otherImage).Description.PipeBankXor);
    }
}
