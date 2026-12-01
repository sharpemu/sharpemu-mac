// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// One row of texels read through a 1D and a 2D view keeps an image of each type, linked as dimension twins and kept
// coherent as aliases (MetalImageCache.DimensionTwin.cs, upstream 7cf0ac568), instead of the image being released and
// recreated on each change of view type.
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

    [Theory]
    [InlineData(false, "described 2D")]
    [InlineData(true, "described 1D")]
    public void AlternatingOneAndTwoDimensionalViewsKeepBothImages(bool describedOneDimensional, string name)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DimensionTwins = true;
        var first = rig.Acquire(RowRequest(describedOneDimensional, describedOneDimensional));
        var second = rig.Acquire(RowRequest(!describedOneDimensional, describedOneDimensional));
        for (var round = 0; round < 3; round++)
        {
            Assert.Equal(first, rig.Acquire(RowRequest(describedOneDimensional, describedOneDimensional)));
            Assert.Equal(second, rig.Acquire(RowRequest(!describedOneDimensional, describedOneDimensional)));
        }

        Assert.NotEqual(first, second);
        Assert.Equal(2, rig.Cache.ImageCount);
        Assert.Equal(2, rig.Cache.Counters.Images);
        Assert.Equal(string.Empty, ReleaseCauses(rig));
        var (created, found) = rig.Cache.TakeDimensionTwinCounters();
        Assert.Equal(1, created);
        Assert.Equal(3, found);

        var firstImage = rig.Cache.GetImage(first);
        var secondImage = rig.Cache.GetImage(second);
        Assert.Equal(describedOneDimensional, firstImage.IsOneDimensional);
        Assert.Equal(!describedOneDimensional, secondImage.IsOneDimensional);
        Assert.Same(secondImage, firstImage.DimensionTwin);
        Assert.Same(firstImage, secondImage.DimensionTwin);
        output.WriteLine($"{name}: images={rig.Cache.ImageCount} created={created} found={found}");
    }

    // A guest store over the row is read back through either view.
    [Fact]
    public void AGuestWriteIsReadThroughBothTwins()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DimensionTwins = true;
        var flat = rig.Acquire(RowRequest(viewOneDimensional: false));
        var row = rig.Acquire(RowRequest(viewOneDimensional: true));
        rig.Harness.Submit();
        rig.Harness.Begin();

        foreach (var (seed, oneDimensionalFirst) in new[] { ((byte)0x5A, true), ((byte)0xA5, false) })
        {
            var written = MetalTileOracle.Pattern((int)RowBytes, seed);
            Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(ImageAddress, RowBytes));
            rig.WriteGuest(ImageAddress, written);
            foreach (var oneDimensional in new[] { oneDimensionalFirst, !oneDimensionalFirst })
            {
                var identifier = rig.Acquire(RowRequest(oneDimensional));
                Assert.Equal(oneDimensional ? row : flat, identifier);
                Assert.Equal(written, ReadTexture(rig, rig.Cache.GetImage(identifier)));
            }
        }

        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // The 2D twin rendered to: the 1D twin reads what the GPU wrote, not the older guest bytes.
    [Fact]
    public void AGpuWriteToOneTwinIsReadThroughTheOther()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DimensionTwins = true;
        var flat = rig.Acquire(RowRequest(viewOneDimensional: false));
        var row = rig.Acquire(RowRequest(viewOneDimensional: true));
        rig.Harness.Submit();
        rig.Harness.Begin();

        var written = MetalTileOracle.Pattern((int)RowBytes, 0x3C);
        Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(ImageAddress, RowBytes));
        rig.WriteGuest(ImageAddress, written);
        Assert.Equal(flat, rig.Acquire(RowRequest(viewOneDimensional: false, role: ImageRole.ColorTarget)));
        var flatImage = rig.Cache.GetImage(flat);
        Assert.True(flatImage.IsGpuModified);
        rig.Harness.Submit();
        rig.Harness.Begin();

        // Guest memory is behind the target until something publishes it.
        rig.WriteGuest(ImageAddress, MetalTileOracle.Pattern((int)RowBytes, 0xC3));
        Assert.Equal(row, rig.Acquire(RowRequest(viewOneDimensional: true)));
        rig.Harness.Submit();
        rig.Harness.Begin();

        var rowImage = rig.Cache.GetImage(row);
        Assert.False(rowImage.IsCpuDirty);
        Assert.Equal(written, ReadTexture(rig, rowImage));
        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // The 2D twin released (here as layer 0 of a larger array): the 1D twin is unlinked and still serves its view.
    [Fact]
    public void ReleasingOneTwinLeavesTheOtherUsable()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DimensionTwins = true;
        var flat = rig.Acquire(RowRequest(viewOneDimensional: false));
        var row = rig.Acquire(RowRequest(viewOneDimensional: true));
        var rowImage = rig.Cache.GetImage(row);
        _ = ReleaseCauses(rig);

        var array = Rig.Request(ImageAddress, RowWidth, 1, ImageRole.Texture);
        array.Description.Data = new GuestSpan(ImageAddress, RowBytes * 2);
        array.Description.Resources = new SubresourceCount(1, 2);
        array.Description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = RowBytes * 2, Pitch = RowWidth, Height = 1 };
        array.View = array.View with { Type = GpuImageViewType.Type2DArray, LayerCount = 2 };
        rig.Cache.FindImage(ref array);

        Assert.Equal(" drop_subset=1", ReleaseCauses(rig));
        Assert.False(rig.Cache.TryGetImage(flat, out _));
        Assert.Null(rowImage.DimensionTwin);

        var written = MetalTileOracle.Pattern((int)RowBytes, 0x77);
        Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(ImageAddress, RowBytes));
        rig.WriteGuest(ImageAddress, written);
        Assert.Equal(row, rig.Acquire(RowRequest(viewOneDimensional: true)));
        Assert.Equal(written, ReadTexture(rig, rowImage));
        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // SHARPEMU_METAL_V2_DIMENSION_TWIN=0: the image is released whenever the view's type changes, as before.
    [Fact]
    public void WithoutDimensionTwinsAViewTypeChangeReleasesTheImage()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DimensionTwins = false;
        // Lookups only: the image made again is of the description's type, which has no view of the other.
        var flatRequest = RowRequest(viewOneDimensional: false);
        var flat = rig.Cache.FindImage(ref flatRequest);
        var rowRequest = RowRequest(viewOneDimensional: true);
        var row = rig.Cache.FindImage(ref rowRequest);

        Assert.NotEqual(flat, row);
        Assert.False(rig.Cache.TryGetImage(flat, out _));
        Assert.Equal(1, rig.Cache.ImageCount);
        Assert.Equal(" drop_viewtype=1", ReleaseCauses(rig));
        Assert.Equal((0L, 0L), rig.Cache.TakeDimensionTwinCounters());
    }
}
