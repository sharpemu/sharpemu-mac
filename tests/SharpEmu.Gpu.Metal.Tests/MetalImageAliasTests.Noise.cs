// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A write over part of an image whose texels are laid out differently (MetalImageCache.AliasNoise.cs): on the console the
// written image starts out with those bytes scrambled, so neither of the two moves them.
public sealed unsafe partial class MetalImageAliasTests
{
    // Two rows of two 64 KiB tiles, and a target of one tile a row over the second row.
    private static readonly Surface WideTiled = new(TiledOffset, 256, 256, Tiled: true);
    private static readonly Surface NarrowOverSecondRow = new(TiledOffset + 0x20000, 128, 256, Tiled: true);
    private static readonly Surface WideOverSecondRow = new(TiledOffset + 0x20000, 256, 256, Tiled: true);
    private const ulong SecondRow = 0x20000;

    // Unreal's frame: the two targets take turns over the same bytes.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TwoTargetsOfDifferentLayoutsTakeTurnsWithoutMovingTheirBytes(bool noiseRuns)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(noiseRuns);
        var (wide, drawn, _) = GpuWritten(rig, WideTiled, 0x3D);
        var narrow = Draw(rig, NarrowOverSecondRow);
        Draw(rig, WideTiled);
        Draw(rig, NarrowOverSecondRow);
        var (_, uploads, writebacks, _) = rig.Cache.Counters;

        for (var frame = 0; frame < 3; frame++)
        {
            Draw(rig, WideTiled);
            Draw(rig, NarrowOverSecondRow);
        }

        var counts = rig.Cache.Counters;
        output.WriteLine($"noise runs {noiseRuns}: uploads={counts.Uploads - uploads} writebacks={counts.Writebacks - writebacks} {rig.Cache.AliasNoise}");
        if (noiseRuns)
        {
            Assert.Equal((0L, 0L), (counts.Uploads - uploads, counts.Writebacks - writebacks));
        }
        else
        {
            Assert.True(counts.Uploads > uploads && counts.Writebacks > writebacks);
        }

        // The wide target owns the row nothing was drawn over, the narrow one the rest.
        Assert.True(wide.IsGpuModified && narrow.IsGpuModified);
        Assert.True(wide.IsStaleOver(SecondRow, 2 * SecondRow));
        Assert.Equal(drawn[..(int)SecondRow], FlushAndRead(rig, TiledOffset, SecondRow));
    }

    // The bytes an image gives up as noise are in no texture that is read again; guest memory keeps what it held.
    [Fact]
    public void ARunGivenUpAsNoiseIsNotPublished()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, drawn, stale) = GpuWritten(rig, WideTiled, 0x3D);

        // The narrow target has no texels yet: its first use still uploads what defines them.
        var (_, uploads, writebacks, _) = rig.Cache.Counters;
        var narrow = Draw(rig, NarrowOverSecondRow);

        Assert.Equal((1L, 0L), (rig.Cache.Counters.Uploads - uploads, rig.Cache.Counters.Writebacks - writebacks));
        Assert.Equal((1L, 0L), rig.Cache.AliasNoise);
        Assert.Equal(stale[(int)SecondRow..], TexelsAsGuest(rig, narrow));
        Assert.True(wide.IsGpuModified);
        // A later draw into the wide target takes the row back the same way, and all it kept is there.
        Assert.Equal(drawn[..(int)SecondRow], TexelsAsGuest(rig, wide)[..(int)SecondRow]);
    }

    // The same rows and tiles read as the texels they are.
    [Fact]
    public void AWriteThroughTheSameLayoutStillTakesTheBytes()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (_, drawn, _) = GpuWritten(rig, WideTiled, 0x3D);

        var other = Draw(rig, WideOverSecondRow);

        Assert.Equal((0L, 0L), rig.Cache.AliasNoise);
        Assert.Equal(drawn[(int)SecondRow..], TexelsAsGuest(rig, other)[..(int)SecondRow]);
    }

    // Zeros are zeros through any layout: a heap cleared through one large target is clear for what is placed in it.
    [Fact]
    public void AClearIsNoNoise()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, _, _) = GpuWritten(rig, WideTiled, 0x3D);
        Assert.True(rig.Cache.TryClearImageFromBuffer(ImageAddress + TiledOffset, WideTiled.Size, 0));
        Assert.True(wide.HoldsClear);
        var writebacks = rig.Cache.Counters.Writebacks;

        Draw(rig, NarrowOverSecondRow);

        Assert.Equal((0L, 0L), rig.Cache.AliasNoise);
        Assert.Equal(1, rig.Cache.Counters.Writebacks - writebacks);

        // Drawn to, it holds more than the clear.
        Draw(rig, WideTiled);
        Assert.False(wide.HoldsClear);
        Draw(rig, NarrowOverSecondRow);
        Assert.Equal(1, rig.Cache.AliasNoise.Runs);
    }

    // A linear texture may be a kernel's view of plain memory it changes a few bytes of, and a pass into one layer or
    // level leaves the others, with whatever lies there, alone.
    [Theory]
    [InlineData("linear")]
    [InlineData("layers")]
    [InlineData("levels")]
    public void AWriterThatMayLeaveTheBytesAloneTakesThem(string kind)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, _, _) = GpuWritten(rig, WideTiled, 0x3D);
        var request = kind == "linear"
            ? Rig.Request(ImageAddress + NarrowOverSecondRow.Offset, 128, 256, ImageRole.ColorTarget)
            : NarrowOverSecondRow.Request(ImageRole.ColorTarget);
        var description = request.Description;
        if (kind == "layers")
        {
            description.Resources = new SubresourceCount(1, 2);
        }
        else if (kind == "levels")
        {
            description.Resources = new SubresourceCount(2, 1);
        }

        Assert.False(rig.Cache.IsNoiseToWriter(in description, wide));
        Assert.True(rig.Cache.IsNoiseToWriter(NarrowOverSecondRow.Request(ImageRole.ColorTarget).Description, wide));
    }

    private static Rig NoiseRig(bool enabled)
    {
        var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = true;
        rig.Cache.AliasWriteSkipLayout = true;
        rig.Cache.AliasNoiseRunsEnabled = enabled;
        return rig;
    }

    // The surface with texels only its texture holds: guest memory is rewritten behind its back.
    private static (MetalCachedImage Image, byte[] Drawn, byte[] Stale) GpuWritten(Rig rig, Surface surface, byte seed)
    {
        var drawn = MetalTileOracle.Pattern((int)surface.Size, seed);
        rig.WriteGuest(ImageAddress + surface.Offset, drawn);
        var image = Draw(rig, surface);
        var stale = MetalTileOracle.Pattern((int)surface.Size, (byte)(seed ^ 0xFF));
        rig.WriteGuest(ImageAddress + surface.Offset, stale);
        return (image, drawn, stale);
    }

    private static MetalCachedImage Draw(Rig rig, Surface surface)
    {
        var image = rig.Cache.GetImage(rig.Acquire(surface.Request(ImageRole.ColorTarget)));
        rig.Harness.Submit();
        rig.Harness.Begin();
        return image;
    }

    private static byte[] TexelsAsGuest(Rig rig, MetalCachedImage image)
    {
        var size = image.Description.Data.Size;
        var scratch = rig.Harness.Buffer(size);
        Assert.True(rig.Harness.Transfer.EncodeTextureToGuest(rig.Harness, image.Description, SubresourceRange.First,
            image.Texture, new MetalGuestRange(scratch, 0, size, 0), default, 0, size));
        rig.Harness.Submit();
        rig.Harness.Begin();
        return rig.Harness.Read(scratch, 0, size);
    }
}
