// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// IRenderHost.FindAttachment on the Metal host (upstream #1243 bea02b75d, B4-1): the recorder binds every colour and
/// depth attachment through it and writes back the view narrowed to the texture's levels and layers and the render
/// extent shrunk to the viewed mip, so a pass never renders past the subresource it names.
/// </summary>
public sealed class FindAttachmentSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 64;
    private const uint Height = 32;
    private const uint Levels = 3;
    private const uint Layers = 2;

    private static ImageRequest ColorRequest(SceneRig rig, uint baseLevel, uint baseLayer, uint layerCount = 1)
    {
        var size = TileGeometry.TextureTotalSize(GuestPixelFormat.Bits8_8_8_8UNorm, Width, Height, Layers, Levels,
            GuestTileMode.Standard64KB, volume: false);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(rig.Memory.Allocate(size.Size, 0x10000), size.Size);
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(Width, Height, 1);
        description.Resources = new SubresourceCount(Levels, Layers);
        description.Pitch = TileGeometry.TexturePitch(GuestPixelFormat.Bits8_8_8_8UNorm, Width, GuestTileMode.Standard64KB);
        description.BytesPerBlock = 4;
        description.TileMode = GuestTileMode.Standard64KB;
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            BaseLevel = baseLevel,
            LevelCount = 1,
            BaseLayer = baseLayer,
            LayerCount = layerCount,
            Usage = GpuImageUsage.ColorAttachmentBit,
        };
        return new ImageRequest(description, view, ImageRole.ColorTarget);
    }

    [Theory]
    [InlineData(0u, 64u, 32u)]
    [InlineData(1u, 32u, 16u)]
    [InlineData(2u, 16u, 8u)]
    public void TheRenderExtentShrinksToTheViewedMip(uint level, uint width, uint height)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var request = ColorRequest(rig, level, 0);
        var extent = new GpuExtent2D(Width, Height);
        var id = rig.Host.FindAttachment(ref request, ref extent, exactFormat: false);
        Assert.NotEqual(default, id);
        Assert.Equal(new GpuExtent2D(width, height), extent);
        Assert.Equal(level, request.View.BaseLevel);
        Assert.Empty(rig.Fatals);
    }

    [Fact]
    public void ARenderExtentSmallerThanTheMipIsKept()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var request = ColorRequest(rig, 1, 0);
        var extent = new GpuExtent2D(20, 6);
        rig.Host.FindAttachment(ref request, ref extent, exactFormat: false);
        Assert.Equal(new GpuExtent2D(20, 6), extent);
    }

    [Theory]
    [InlineData(0u, 2u)]
    [InlineData(1u, 1u)]
    public void TheViewKeepsTheLayersItNamesInsideTheTexture(uint baseLayer, uint layerCount)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var request = ColorRequest(rig, 0, baseLayer, layerCount);
        var extent = new GpuExtent2D(Width, Height);
        rig.Host.FindAttachment(ref request, ref extent, exactFormat: false);
        Assert.Equal((baseLayer, layerCount), (request.View.BaseLayer, request.View.LayerCount));
    }

    [Theory]
    [InlineData(Layers, 1u)]
    [InlineData(1u, 4u)]
    public void AViewOfLayersPastTheTextureIsRefusedLoudly(uint baseLayer, uint layerCount)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var request = ColorRequest(rig, 0, baseLayer, layerCount);
        var extent = new GpuExtent2D(Width, Height);
        var fatal = Assert.Throws<SceneFatalException>(() => rig.Host.FindAttachment(ref request, ref extent, exactFormat: false));
        Assert.Contains("invalid", fatal.Message);
    }

    // A guest chain that runs below 1x1 views the last host level; a range outside the guest's own levels is not clamped.
    [Theory]
    [InlineData(5u, 6u, 1u, 3u, 1u, 3u)]
    [InlineData(5u, 6u, 3u, 3u, 3u, 2u)]
    [InlineData(5u, 6u, 4u, 2u, 4u, 1u)]
    [InlineData(5u, 6u, 5u, 1u, 4u, 1u)]
    [InlineData(5u, 6u, 0u, 6u, 0u, 5u)]
    [InlineData(5u, 6u, 5u, 2u, 5u, 2u)]
    [InlineData(6u, 6u, 1u, 3u, 1u, 3u)]
    public void AViewOfGuestLevelsPastTheHostChainIsClampedToIt(uint hostLevels, uint guestLevels, uint baseLevel, uint count, uint expectedBase, uint expectedCount)
    {
        var view = ImageViewDescription.Default with { BaseLevel = baseLevel, LevelCount = count };
        var clamped = MetalRenderHost.ClampAttachmentToHostLevels(in view, hostLevels, guestLevels);
        Assert.Equal((expectedBase, expectedCount), (clamped.BaseLevel, clamped.LevelCount));
    }
}
