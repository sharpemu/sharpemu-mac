// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// An image-to-image copy names the extent of one side; the region is clamped to the level
/// both textures have (upstream #1232: a 251x141x64 volume recreated at 136x77x64 lost the
/// device on the oversized copy).
/// </summary>
public sealed class MetalImageCopyClampTests(ITestOutputHelper output)
{
    private static MetalTextureShape Shape(uint width, uint height, uint depth = 1, uint levels = 1, uint layers = 1) =>
        new(0, 0, width, height, depth, levels, layers, 1, 0);

    [Fact]
    public void AVolumeCopyIntoASmallerVolumeIsClampedToTheSmallerVolume()
    {
        var size = MetalRenderHost.ClampedCopySize(
            Shape(251, 141, 64), 0, Shape(136, 77, 64), 0, new GpuExtent3D(251, 141, 64));
        Assert.Equal((136u, 77u, 64u), ((uint)size.Width, (uint)size.Height, (uint)size.Depth));

        size = MetalRenderHost.ClampedCopySize(
            Shape(136, 77, 64), 0, Shape(251, 141, 64), 0, new GpuExtent3D(251, 141, 64));
        Assert.Equal((136u, 77u, 64u), ((uint)size.Width, (uint)size.Height, (uint)size.Depth));
    }

    [Fact]
    public void EachLevelClampsToItsOwnSize()
    {
        var size = MetalRenderHost.ClampedCopySize(
            Shape(251, 141, 1, 8), 2, Shape(136, 77, 1, 8), 2, new GpuExtent3D(62, 35, 1));
        Assert.Equal((34u, 19u, 1u), ((uint)size.Width, (uint)size.Height, (uint)size.Depth));

        // A 2D texture copies one depth slice whatever the extent says.
        size = MetalRenderHost.ClampedCopySize(Shape(8, 8), 0, Shape(8, 8), 0, new GpuExtent3D(8, 8, 6));
        Assert.Equal(1u, (uint)size.Depth);
    }

    [Fact]
    public void ABlockCompressedCopyEndingInsideTheLargerTextureStopsAtAWholeBlock()
    {
        var size = MetalRenderHost.ClampedCopySize(
            Shape(64, 64), 0, Shape(30, 18), 0, new GpuExtent3D(64, 64, 1), blockSize: 4);
        Assert.Equal((28u, 16u), ((uint)size.Width, (uint)size.Height));

        // At the edge of both textures a partial block is the edge.
        size = MetalRenderHost.ClampedCopySize(
            Shape(30, 18), 0, Shape(30, 18), 0, new GpuExtent3D(30, 18, 1), blockSize: 4);
        Assert.Equal((30u, 18u), ((uint)size.Width, (uint)size.Height));
    }

    // Widths are whole 64-texel rows so the rig's linear pitch is the width.
    [Theory]
    [InlineData(64u, 16u, 128u, 32u)]
    [InlineData(128u, 32u, 64u, 16u)]
    public void ACopyBetweenTargetsOfDifferentSizesCopiesTheOverlap(uint sourceWidth, uint sourceHeight, uint targetWidth, uint targetHeight)
    {
        if (!RequireDevice()) return;
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        const ulong sourceAddress = MetalPassRig.GuestBase + 0x10000;
        const ulong targetAddress = MetalPassRig.GuestBase + 0x20000;
        var formats = new[] { GpuFormat.R8G8B8A8Unorm };
        var red = rig.Pipeline(formats, ["1.0f, 0.0f, 0.0f, 1.0f"]);
        var green = rig.Pipeline(formats, ["0.0f, 1.0f, 0.0f, 1.0f"]);
        var source = rig.MakeTarget(sourceAddress, GpuFormat.R8G8B8A8Unorm, sourceWidth, sourceHeight);
        var target = rig.MakeTarget(targetAddress, GpuFormat.R8G8B8A8Unorm, targetWidth, targetHeight);

        using (host.BeginPreparation())
        {
            rig.Draw(red, [source]);
            host.EndRendering();
            rig.Draw(green, [target]);
            host.EndRendering();
            // As the recorder resolves: the destination marked written, then the copy.
            ((IRenderHost)host).MarkGpuWritten(target.State.Image);
            ((IRenderHost)host).ResolveImage(source.State.Image, 0, 0, target.State.Image, 0, 0);
        }

        var result = rig.Read(targetAddress, targetWidth * targetHeight * 4);
        var overlapWidth = Math.Min(sourceWidth, targetWidth);
        var overlapHeight = Math.Min(sourceHeight, targetHeight);
        for (var y = 0u; y < targetHeight; y++)
        {
            for (var x = 0u; x < targetWidth; x++)
            {
                var texel = (int)((y * targetWidth + x) * 4);
                byte[] expected = x < overlapWidth && y < overlapHeight ? [0xFF, 0, 0, 0xFF] : [0, 0xFF, 0, 0xFF];
                Assert.True(
                    result.AsSpan(texel, 4).SequenceEqual(expected),
                    $"texel ({x}, {y}) is {Convert.ToHexString(result, texel, 4)}, expected {Convert.ToHexString(expected)}");
            }
        }

        var (clamped, refused) = host.ImageCopyClampCounters;
        // A resolve names the destination's size: only a smaller source cuts the region.
        Assert.Equal(sourceWidth < targetWidth ? 1 : 0, clamped);
        Assert.Equal(0, refused);
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Image copies are encoded on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
