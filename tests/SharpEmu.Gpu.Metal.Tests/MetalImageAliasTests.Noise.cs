// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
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

    // The old target read again: guest memory never got the texels it gave up, so it keeps the ones it holds, however often
    // the two take turns, and stays off the bytes the other one owns.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AReadOfWhatWasGivenUpAsNoiseKeepsTheTexels(bool wholly)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        // Over its second row, or over all of it.
        var (surface, writer) = wholly ? (NarrowOverSecondRow, WideTiled) : (WideTiled, NarrowOverSecondRow);
        var (image, drawn, _) = GpuWritten(rig, surface, 0x3D);
        for (var turn = 0; turn < 3; turn++)
        {
            var owner = Draw(rig, writer);
            var (_, uploads, writebacks, _) = rig.Cache.Counters;
            var reads = rig.Cache.AliasNoiseReads;

            Assert.Same(image, Sample(rig, surface));

            Assert.Equal(drawn, TexelsAsGuest(rig, image));
            Assert.Equal((uploads, writebacks), (rig.Cache.Counters.Uploads, rig.Cache.Counters.Writebacks));
            Assert.True(rig.Cache.AliasNoiseReads > reads);
            Assert.True(owner.IsGpuModified);
            Assert.True(image.IsStaleOver(wholly ? 0 : SecondRow, surface.Size));
        }

        // What the CPU reads there are the texels of the target that was drawn last.
        var held = TexelsAsGuest(rig, rig.Cache.GetImage(rig.Acquire(writer.Request(ImageRole.ColorTarget))));
        Assert.Equal(held, FlushAndRead(rig, writer.Offset, writer.Size));
    }

    // Drawn to again, the old target owns every byte once more: what nothing draws over has to be what guest memory holds,
    // here the texels of the target that took the run, which the CPU has read since.
    [Fact]
    public void ADrawTakesWhatGuestMemoryHoldsOverTheNoise()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, drawn, _) = GpuWritten(rig, WideTiled, 0x3D);
        var narrow = Draw(rig, NarrowOverSecondRow);
        var held = FlushAndRead(rig, NarrowOverSecondRow.Offset, NarrowOverSecondRow.Size);
        Assert.False(narrow.IsGpuModified);
        Sample(rig, WideTiled);

        Draw(rig, WideTiled);

        Assert.Equal([.. drawn[..(int)SecondRow], .. held], TexelsAsGuest(rig, wide));
        Assert.Equal(0, wide.NoiseRuns.Length);
    }

    // Of a run given up as noise, what was stale before is guest memory's: a read loads it.
    [Fact]
    public void WhatWasStaleUnderTheNoiseIsLoaded()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.Cache.AliasRunSetsEnabled = true;
        var surface = new Surface(TiledOffset, 256, 384, Tiled: true);
        var (image, drawn, _) = GpuWritten(rig, surface, 0x3D);
        var stored = MetalTileOracle.Pattern((int)SecondRow, 0x71);
        rig.WriteGuest(ImageAddress + TiledOffset, stored);
        rig.Cache.InvalidateMemoryFromGpu(ImageAddress + TiledOffset, SecondRow);
        Assert.True(image.IsGpuModified);

        // From a tile before it: at its start it would be another size of the same surface (MetalImageCache.ResizeSiblings.cs).
        Draw(rig, new Surface(TiledOffset - 0x10000, 128, 640, Tiled: true));
        Assert.Equal([(SecondRow, 2 * SecondRow)], image.NoiseRuns.ToArray());
        Sample(rig, surface);

        Assert.Equal([.. stored, .. drawn[(int)SecondRow..]], TexelsAsGuest(rig, image));
    }

    // Bytes stored there since are the old target's to read, whoever stored them, and so is a store no watch reported.
    [Theory]
    [InlineData("cpu")]
    [InlineData("buffer")]
    [InlineData("unwatched")]
    public void ALaterStoreEndsTheNoise(string by)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (narrow, _, _) = GpuWritten(rig, NarrowOverSecondRow, 0x3D);
        Draw(rig, WideTiled);
        Assert.Equal([(0UL, NarrowOverSecondRow.Size)], narrow.NoiseRuns.ToArray());
        var stored = MetalTileOracle.Pattern((int)NarrowOverSecondRow.Size, 0x71);
        var address = ImageAddress + NarrowOverSecondRow.Offset;
        switch (by)
        {
            case "cpu":
                Assert.True(((IGuestImageStore)rig.Cache).MarkCpuWrite(address, NarrowOverSecondRow.Size));
                rig.WriteGuest(address, stored);
                break;
            case "buffer":
                rig.WriteGuest(address, stored);
                rig.Cache.InvalidateMemoryFromGpu(address, NarrowOverSecondRow.Size);
                break;
            default:
                // The store that ends the watch names its own bytes; the CPU's later ones are seen by nobody.
                rig.Cache.InvalidateMemoryFromGpu(address, 4);
                Assert.False(narrow.IsWatched);
                rig.WriteGuest(address, stored);
                break;
        }

        Sample(rig, NarrowOverSecondRow);

        Assert.Equal(stored, TexelsAsGuest(rig, narrow));
        Assert.Equal(0, narrow.NoiseRuns.Length);
    }

    // A bind that keeps the texels over the noise may be memoised, and the image is stale already when a store lands there.
    // The store ends the memo; the other target drawn again does not.
    [Theory]
    [InlineData("cpu")]
    [InlineData("buffer")]
    [InlineData("same layout")]
    public void AStoreOverTheNoiseEndsAMemoisedBind(string by)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, _, _) = GpuWritten(rig, WideTiled, 0x3D);
        Draw(rig, NarrowOverSecondRow);
        // It owes guest memory nothing any more: its first row is published, and the rest is the other target's.
        FlushAndRead(rig, TiledOffset, SecondRow);
        Sample(rig, WideTiled);
        Assert.Equal([(SecondRow, 2 * SecondRow)], wide.NoiseRuns.ToArray());
        var (version, epoch) = (wide.BindingVersion, rig.Cache.Epochs.Binding);
        wide.MarkUnderNoise(MetalImageDirtyCause.AliasWrite, SecondRow, 2 * SecondRow, givesUp: true);
        Assert.Equal((version, epoch), (wide.BindingVersion, rig.Cache.Epochs.Binding));

        var address = ImageAddress + NarrowOverSecondRow.Offset;
        switch (by)
        {
            case "cpu":
                Assert.True(((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(address, 16));
                break;
            case "buffer":
                rig.Cache.InvalidateMemoryFromGpu(address, 16);
                break;
            default:
                Draw(rig, WideOverSecondRow);
                break;
        }

        Assert.NotEqual(version, wide.BindingVersion);
        Assert.NotEqual(epoch, rig.Cache.Epochs.Binding);
    }

    // A set of noise too full gives its shortest run up to be read as any stale one, which a memoised bind has not done.
    [Fact]
    public void ANoiseRunDroppedFromAFullSetEndsAMemoisedBind()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (image, _, _) = GpuWritten(rig, WideTiled, 0x3D);
        image.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
        var (version, epoch) = (image.BindingVersion, rig.Cache.Epochs.Binding);
        for (var run = 0UL; run < MetalCachedImage.MaxRuns; run++)
        {
            image.NoteNoiseRun(run * 0x2000, (run * 0x2000) + 0x1000);
        }

        Assert.Equal((version, epoch), (image.BindingVersion, rig.Cache.Epochs.Binding));
        image.NoteNoiseRun(0x30000, 0x30800);

        Assert.Equal(MetalCachedImage.MaxRuns, image.NoiseRuns.Length);
        Assert.NotEqual(version, image.BindingVersion);
        Assert.NotEqual(epoch, rig.Cache.Epochs.Binding);
    }

    // A target of the old one's own layout over the run: its texels are the old one's to read, also once they are in
    // guest memory and no image owes them.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteThroughTheSameLayoutEndsTheNoise(bool published)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, drawn, _) = GpuWritten(rig, WideTiled, 0x3D);
        Draw(rig, NarrowOverSecondRow);
        var same = Draw(rig, WideOverSecondRow);
        var texels = TexelsAsGuest(rig, same)[..(int)SecondRow];
        if (published)
        {
            FlushAndRead(rig, WideOverSecondRow.Offset, WideOverSecondRow.Size);
            Assert.False(same.IsGpuModified);
        }

        Sample(rig, WideTiled);

        Assert.Equal([.. drawn[..(int)SecondRow], .. texels], TexelsAsGuest(rig, wide));
        Assert.NotEqual(drawn[(int)SecondRow..], texels);
    }

    // Zeros again: a target cleared over the run is zeros to the old one too.
    [Fact]
    public void AClearOverNoiseIsRead()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (wide, drawn, _) = GpuWritten(rig, WideTiled, 0x3D);
        var narrow = DrawCleared(rig, NarrowOverSecondRow);

        Sample(rig, WideTiled);

        Assert.Equal([.. drawn[..(int)SecondRow], .. new byte[SecondRow]], TexelsAsGuest(rig, wide));
    }

    // Stale over what was stored since and, beside it, over what was given up as noise: a read loads the first alone. The
    // GPU still owns a row of the one image; the other was under the write whole, and most of it is stored again.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AReadReloadsTheStaleRunBesideTheNoise(bool owned)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        rig.Cache.AliasRunSetsEnabled = true;
        var surface = new Surface(TiledOffset, 256, 384, Tiled: true);
        var (image, drawn, _) = GpuWritten(rig, surface, 0x3D);
        Draw(rig, owned
            ? new Surface(TiledOffset + (2 * SecondRow), 128, 256, Tiled: true)
            : new Surface(TiledOffset, 128, 768, Tiled: true));
        Assert.Equal([(owned ? 2 * SecondRow : 0, surface.Size)], image.NoiseRuns.ToArray());
        var stored = MetalTileOracle.Pattern((int)(owned ? SecondRow : 2 * SecondRow), 0x71);
        if (owned)
        {
            rig.WriteGuest(ImageAddress + TiledOffset, stored);
            rig.Cache.InvalidateMemoryFromGpu(ImageAddress + TiledOffset, (ulong)stored.Length);
        }
        else
        {
            Assert.True(((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(ImageAddress + TiledOffset, (ulong)stored.Length));
            rig.WriteGuest(ImageAddress + TiledOffset, stored);
        }

        Assert.Equal(owned, image.IsGpuModified);
        Assert.True(image.IsWatched);
        var uploads = rig.Cache.Counters.Uploads;

        Sample(rig, surface);

        Assert.Equal(1, rig.Cache.Counters.Uploads - uploads);
        Assert.Equal([.. stored, .. drawn[stored.Length..]], TexelsAsGuest(rig, image));
        Assert.Equal([(2 * SecondRow, surface.Size)], image.NoiseRuns.ToArray());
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

    // One row of tiles has no row length: those of a target half as wide are the old one's own.
    [Fact]
    public void AWriteOfOneRowOfTilesTakesThem()
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var (_, drawn, _) = GpuWritten(rig, WideTiled, 0x3D);

        var tile = Draw(rig, new Surface(TiledOffset + SecondRow, 128, 128, Tiled: true));

        Assert.Equal((0L, 0L), rig.Cache.AliasNoise);
        Assert.Equal(drawn[(int)SecondRow..(int)(SecondRow + 0x10000)], TexelsAsGuest(rig, tile));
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

    // Neither an image that holds a clear nor a linear one, which may be plain memory, is dropped under a write over all
    // of it; and a linear one is not dropped under a write over part of it.
    [Theory]
    [InlineData("clear")]
    [InlineData("linear owner")]
    [InlineData("linear writer")]
    public void AnImageWithBytesThatMeanSomethingIsTakenOver(string kind)
    {
        if (!RequireDevice()) return;
        using var rig = NoiseRig(true);
        var linear = new Surface(TiledOffset, 64, 512);
        var (owner, writer) = kind switch
        {
            "linear owner" => (linear, WideTiled),
            "linear writer" => (new Surface(TiledOffset, 128, 128, Tiled: true), new Surface(TiledOffset, 64, 1024)),
            _ => (NarrowOverSecondRow, WideTiled),
        };
        var (image, drawn, _) = kind == "clear"
            ? (DrawCleared(rig, owner), new byte[owner.Size], [])
            : GpuWritten(rig, owner, 0x3D);
        var writebacks = rig.Cache.Counters.Writebacks;
        var written = Draw(rig, writer);

        Assert.Equal(1, rig.Cache.Counters.Writebacks - writebacks);
        Assert.Equal(0, image.NoiseRuns.Length);
        var at = (int)(owner.Offset - writer.Offset);
        Assert.Equal(drawn, TexelsAsGuest(rig, written)[at..(at + (int)owner.Size)]);
    }

    // A linear texture may be a kernel's view of plain memory it changes a few bytes of, and a pass into one layer, level
    // or slice leaves the others, with whatever lies there, alone.
    [Theory]
    [InlineData("linear")]
    [InlineData("layers")]
    [InlineData("levels")]
    [InlineData("slices")]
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
        else if (kind == "slices")
        {
            description.Type = GuestImageType.Color3D;
            description.Extent = description.Extent with { Depth = 2 };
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

    // A target that holds a clear, zeros, and guest memory something else. The rig counts a clear without making it.
    private static MetalCachedImage DrawCleared(Rig rig, Surface surface)
    {
        rig.WriteGuest(ImageAddress + surface.Offset, new byte[surface.Size]);
        var image = Draw(rig, surface);
        rig.WriteGuest(ImageAddress + surface.Offset, MetalTileOracle.Pattern((int)surface.Size, 0x99));
        Assert.True(rig.Cache.TryClearImageFromBuffer(ImageAddress + surface.Offset, surface.Size, 0));
        Assert.True(image.HoldsClear);
        return image;
    }

    private static MetalCachedImage Sample(Rig rig, Surface surface)
    {
        var image = rig.Cache.GetImage(rig.Acquire(surface.Request(ImageRole.Texture)));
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
