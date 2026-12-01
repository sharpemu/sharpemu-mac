// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A guest 1D image is a 2D texture of height 1, the type the shader translator declares for it (MetalV2Formats), so one
// row of texels read through 1D and 2D views, and described by the T# as 1D or as 2D of height 1, is one image: no
// release and recreation when the view's or the description's dimension changes (the goal of upstream 7cf0ac568).
public sealed unsafe partial class MetalImageAliasTests
{
    // 256x1 RGBA8, linear: 1 KiB.
    private const uint RowWidth = 256;
    private const ulong RowBytes = RowWidth * 4;

    // The row as the T# describes it (1D, or 2D of height 1), viewed as the shader declares it.
    private static ImageRequest RowRequest(bool viewOneDimensional, bool describedOneDimensional = false,
        ImageRole role = ImageRole.Texture)
    {
        var request = Rig.Request(ImageAddress, RowWidth, 1, role);
        if (describedOneDimensional)
        {
            request.Description.Type = GuestImageType.Color1D;
        }

        request.View = request.View with { Type = viewOneDimensional ? GpuImageViewType.Type1D : GpuImageViewType.Type2D };
        return request;
    }

    private static string ReleaseCauses(Rig rig)
    {
        var causes = new StringBuilder();
        rig.Cache.AppendReleaseCauses(causes);
        return causes.ToString();
    }

    // Views of either dimension over a description of either dimension: every lookup is the first image.
    [Theory]
    [InlineData(false, "described 2D first")]
    [InlineData(true, "described 1D first")]
    public void OneAndTwoDimensionalViewsAndDescriptionsShareOneImage(bool describedOneDimensionalFirst, string name)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var first = rig.Acquire(RowRequest(describedOneDimensionalFirst, describedOneDimensionalFirst));
        for (var round = 0; round < 3; round++)
        {
            foreach (var described in new[] { describedOneDimensionalFirst, !describedOneDimensionalFirst })
            foreach (var viewed in new[] { true, false })
            {
                Assert.Equal(first, rig.Acquire(RowRequest(viewed, described)));
            }
        }

        Assert.Equal(1, rig.Cache.ImageCount);
        Assert.Equal(1, rig.Cache.Counters.Images);
        Assert.Equal(string.Empty, ReleaseCauses(rig));
        var image = rig.Cache.GetImage(first);
        Assert.Equal(describedOneDimensionalFirst ? GuestImageType.Color1D : GuestImageType.Color2D, image.Description.Type);
        Assert.Equal(Mtl.TextureType2D, image.Shape.TextureType);
        Assert.Equal(RowWidth, (uint)image.Shape.Width);
        Assert.Equal(1u, (uint)image.Shape.Height);
        output.WriteLine($"{name}: images={rig.Cache.ImageCount} type={image.Shape.TextureType}");
    }

    // A 1D array is a 2D-array texture of height-1 layers; its 1D-array and 2D-array views share it.
    [Fact]
    public void AOneDimensionalArrayIsATwoDimensionalArrayTexture()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        ImageRequest ArrayRow(bool viewOneDimensional)
        {
            var request = Rig.ArrayRequest(ImageAddress, RowWidth, 2, ImageRole.Texture);
            request.Description.Type = GuestImageType.Color1D;
            request.Description.Extent = new GpuExtent3D(RowWidth, 1, 1);
            request.Description.Data = new GuestSpan(ImageAddress, RowBytes * 2);
            request.Description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = RowBytes * 2, Pitch = RowWidth, Height = 1 };
            request.View = request.View with
            {
                Type = viewOneDimensional ? GpuImageViewType.Type1DArray : GpuImageViewType.Type2DArray, LayerCount = 2,
            };
            return request;
        }

        var array = rig.Acquire(ArrayRow(viewOneDimensional: true));
        Assert.Equal(array, rig.Acquire(ArrayRow(viewOneDimensional: false)));
        Assert.Equal(array, rig.Acquire(ArrayRow(viewOneDimensional: true)));
        var image = rig.Cache.GetImage(array);
        Assert.Equal(Mtl.TextureType2DArray, image.Shape.TextureType);
        Assert.Equal(1u, (uint)image.Shape.Height);
        Assert.Equal(2u, (uint)image.Shape.ArrayLength);
        Assert.Equal(1, rig.Cache.Counters.Images);
        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // A guest store over the row is read back through either view of the one image.
    [Fact]
    public void AGuestWriteIsReadThroughBothViews()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var row = rig.Acquire(RowRequest(viewOneDimensional: true, describedOneDimensional: true));
        rig.Harness.Submit();
        rig.Harness.Begin();

        foreach (var (seed, oneDimensionalFirst) in new[] { ((byte)0x5A, true), ((byte)0xA5, false) })
        {
            var written = MetalTileOracle.Pattern((int)RowBytes, seed);
            Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(ImageAddress, RowBytes));
            rig.WriteGuest(ImageAddress, written);
            foreach (var oneDimensional in new[] { oneDimensionalFirst, !oneDimensionalFirst })
            {
                Assert.Equal(row, rig.Acquire(RowRequest(oneDimensional, describedOneDimensional: !oneDimensional)));
                Assert.Equal(written, ReadTexture(rig, rig.Cache.GetImage(row)));
            }
        }

        Assert.Equal(1, rig.Cache.Counters.Images);
        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // The row bound as a 2D colour target: a later 1D view keeps the GPU's contents and does not refresh it from the
    // older guest bytes, release it, or write it back.
    [Fact]
    public void AGpuWrittenRowStaysThroughAOneDimensionalView()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var written = MetalTileOracle.Pattern((int)RowBytes, 0x3C);
        rig.WriteGuest(ImageAddress, written);
        var row = rig.Acquire(RowRequest(viewOneDimensional: true, describedOneDimensional: true));
        rig.Harness.Submit();
        rig.Harness.Begin();
        Assert.Equal(row, rig.Acquire(RowRequest(viewOneDimensional: false, role: ImageRole.ColorTarget)));
        var image = rig.Cache.GetImage(row);
        Assert.True(image.IsGpuModified);
        rig.Harness.Submit();
        rig.Harness.Begin();

        // Guest memory is behind the target until something publishes it.
        rig.WriteGuest(ImageAddress, MetalTileOracle.Pattern((int)RowBytes, 0xC3));
        var writebacks = rig.Cache.Counters.Writebacks;
        Assert.Equal(row, rig.Acquire(RowRequest(viewOneDimensional: true, describedOneDimensional: true)));
        Assert.Equal(row, rig.Acquire(RowRequest(viewOneDimensional: true)));
        Assert.True(image.IsGpuModified);
        Assert.False(image.IsCpuDirty);
        Assert.Equal(writebacks, rig.Cache.Counters.Writebacks);
        Assert.Equal(written, ReadTexture(rig, image));
        Assert.Equal(1, rig.Cache.Counters.Images);
        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // A 1D view of a taller 2D image is not a view of one row: the image cannot serve it (it is replaced, as before).
    [Fact]
    public void ATallTwoDimensionalImageDoesNotServeAOneDimensionalView()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var tall = Rig.Request(ImageAddress, 16, 16, ImageRole.Texture);
        var identifier = rig.Cache.FindImage(ref tall);
        var oneDimensional = tall.View with { Type = GpuImageViewType.Type1D };
        Assert.False(rig.Cache.GetImage(identifier).SupportsViewType(in oneDimensional));
        Assert.True(rig.Cache.GetImage(identifier).SupportsViewType(in tall.View));
    }
}
