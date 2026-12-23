// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Textures whose largest levels the guest unmapped while their T# still names the whole chain from level 0
/// (MetalImageCache.UnmappedLevels.cs): the levels it holds are uploaded at their own level numbers, the others read zero,
/// and mapping them again brings them in. Mirrors upstream's GuestImageCacheTests.UnmappedLevels.
/// </summary>
public sealed unsafe partial class MetalImageBudgetTests
{
    // Ghost of Yotei's BC4 2048x2048 texture of 12 levels in 4 KiB tiles; the game keeps the first 0xC0000 bytes, which end
    // inside level 0.
    private const ulong YoteiChainSize = 0x2AB000;
    private const ulong YoteiMapped = 0xC0000;

    private static ImageRequest ChainRequest(
        ulong address, GuestPixelFormat format, uint side, uint levels, GuestTileMode tile, uint layers = 1)
    {
        var words = new uint[8];
        var encoded = address >> 8;
        words[0] = (uint)encoded;
        words[1] = (uint)((encoded >> 32) & 0xFF) | ((uint)format << 20) | (((side - 1) & 0x3) << 30);
        words[2] = ((side - 1) >> 2) | ((side - 1) << 14);
        words[3] = 0xFAC | ((levels - 1) << 16) | ((uint)tile << 20) |
            ((uint)(layers > 1 ? GuestImageType.Color2DArray : GuestImageType.Color2D) << 28);
        words[4] = layers - 1;
        words[5] = (levels - 1) << 4;
        return ImageRequestBuilders.Texture(
            words, new ShaderImageShape(layers > 1, false, false, false, TextureNumericClass.Float)).Request;
    }

    private static ImageRequest YoteiRequest() =>
        ChainRequest(StreamedAddress, GuestPixelFormat.Bc4UNorm, 2048, 12, GuestTileMode.Standard4KB);

    // The guest's unmap as its memory manager reports it: before the views go away, then the images over it.
    private static void GuestUnmaps(Rig rig, ulong address, ulong size)
    {
        IGuestImageStore images = rig.Cache;
        images.NoteBackingUnmapped(address, size);
        images.Unregister(address, size);
        rig.GuestBacking.Unmapped.Add((address, size));
    }

    // The mapping's note runs on the GPU queue after the views are there.
    private static void NoteGuestMapped(Rig rig, ulong address, ulong size)
    {
        IGuestImageStore images = rig.Cache;
        images.NoteMapped(address, size);
        _ = images.MarkCpuWrite(address, size);
    }

    private static byte[] Filled(ulong size, byte value)
    {
        var bytes = new byte[size];
        Array.Fill(bytes, value);
        return bytes;
    }

    private static MetalCachedImage AcquireChain(Rig rig, ImageRequest request, bool submit = true)
    {
        var identifier = rig.Cache.FindImage(ref request);
        _ = rig.Cache.AcquireTextureView(identifier, request);
        if (submit)
        {
            rig.Harness.Submit();
            rig.Harness.Begin();
        }

        return rig.Cache.GetImage(identifier);
    }

    private static void AssertUploadFails(Rig rig, ImageRequest request)
    {
        var identifier = rig.Cache.FindImage(ref request);
        var refused = Assert.Throws<GpuFatal.AbandonedWorkException>(
            () => GpuFatal.Speculatively(() => rig.Cache.AcquireTextureView(identifier, request)));
        Assert.Contains("Could not read the mapped guest image backing", refused.Message);
    }

    [Fact]
    public void ATextureWhoseLevelZeroTheGuestUnmappedHoldsTheOthers()
    {
        if (!RequireDevice()) return;
        using var scope = new ResidentLevelsScope(baseLevelCut: true);
        using var rig = new Rig(Device.Value);
        var request = YoteiRequest();
        Assert.Equal(YoteiChainSize, request.Description.Data.Size);
        Assert.Equal(0xAB000UL, request.Description.MipLayout[0].Offset);
        rig.WriteGuest(StreamedAddress, Filled(YoteiChainSize, 0x5A));
        GuestUnmaps(rig, StreamedAddress + YoteiMapped, YoteiChainSize - YoteiMapped);
        Assert.True(rig.Cache.HoldsMappedTexels(request.Description));
        Assert.True(rig.Cache.CanMakeImageOf(request));

        var image = AcquireChain(rig, request);

        // Level numbers stay the T#'s: the texture has the whole chain.
        Assert.Equal(0u, image.FirstLevel);
        Assert.Equal(12u, image.Shape.MipLevels);
        Assert.False(image.IsCpuDirty);
        Assert.Equal(1, rig.Cache.UnmappedLevelUploads);
        for (var level = 1u; level < 12; level++)
        {
            Assert.All(ReadBlockLevel(rig, image.Texture, 2048, level), value => Assert.Equal(0x5A, value));
        }

        // Not the 84 KiB of it that stayed mapped either.
        Assert.All(ReadBlockLevel(rig, image.Texture, 2048, 0), value => Assert.Equal(0, value));

        // Mapped again, with new bytes past what stayed.
        rig.GuestBacking.Unmapped.Clear();
        rig.WriteGuest(StreamedAddress + YoteiMapped, Filled(YoteiChainSize - YoteiMapped, 0x77));
        NoteGuestMapped(rig, StreamedAddress + YoteiMapped, YoteiChainSize - YoteiMapped);
        Assert.Same(image, AcquireChain(rig, YoteiRequest()));
        AssertRemappedLevelZero(ReadBlockLevel(rig, image.Texture, 2048, 0));
        Assert.All(ReadBlockLevel(rig, image.Texture, 2048, 1), value => Assert.Equal(0x5A, value));
        Assert.Equal(1, rig.Cache.UnmappedLevelUploads);
    }

    private static void AssertRemappedLevelZero(byte[] level)
    {
        Assert.Equal(0x15000, level.Count(value => value == 0x5A));
        Assert.Equal(level.Length - 0x15000, level.Count(value => value == 0x77));
    }

    // Every held level has its own texels at its own number, and a store to one of them reaches it while level 0 is out.
    [Fact]
    public void ATextureHeldWithoutItsLargestLevelsFollowsAStoreToTheOthers()
    {
        if (!RequireDevice()) return;
        using var scope = new ResidentLevelsScope(baseLevelCut: true);
        using var rig = new Rig(Device.Value);
        var reference = AcquireReference(rig, seed: 0x41);
        var whole = StreamedRequest(StreamedAddress, baseLevel: 0).Description;
        rig.WriteGuest(StreamedAddress, MetalTileOracle.Pattern((int)whole.Data.Size, 0x41));
        var held = rig.Harness.Transfer.LevelBytes(in whole, 2).End;
        GuestUnmaps(rig, StreamedAddress + held, whole.Data.Size - held);

        var image = AcquireChain(rig, StreamedRequest(StreamedAddress, baseLevel: 0));
        for (var level = 2u; level < MipLevels; level++)
        {
            Assert.Equal(ReadLevel(rig, reference.Texture, level), ReadLevel(rig, image.Texture, level));
        }

        Assert.All(ReadLevel(rig, image.Texture, 0), value => Assert.Equal(0, value));
        Assert.All(ReadLevel(rig, image.Texture, 1), value => Assert.Equal(0, value));

        rig.WriteGuest(StreamedAddress, MetalTileOracle.Pattern((int)held, 0x92));
        _ = ((IGuestImageStore)rig.Cache).MarkCpuWrite(StreamedAddress, held);
        rig.WriteGuest(ReferenceAddress, MetalTileOracle.Pattern((int)held, 0x92));
        _ = ((IGuestImageStore)rig.Cache).MarkCpuWrite(ReferenceAddress, held);
        Assert.Same(reference, AcquireChain(rig, StreamedRequest(ReferenceAddress, baseLevel: 0)));
        Assert.Same(image, AcquireChain(rig, StreamedRequest(StreamedAddress, baseLevel: 0)));
        for (var level = 2u; level < MipLevels; level++)
        {
            Assert.Equal(ReadLevel(rig, reference.Texture, level), ReadLevel(rig, image.Texture, level));
        }

        Assert.All(ReadLevel(rig, image.Texture, 0), value => Assert.Equal(0, value));
    }

    // Holes the guest did not make by unmapping the largest levels stay the error they were.
    [Theory]
    [InlineData("never-mapped")]
    [InlineData("released-reservation")]
    [InlineData("mapped-again-then-lost")]
    [InlineData("page-inside-a-held-level")]
    public void AHoleThatIsNotAnUnmappedLevelStillStopsTheUpload(string hole)
    {
        if (!RequireDevice()) return;
        using var scope = new ResidentLevelsScope(baseLevelCut: true);
        using var rig = new Rig(Device.Value);
        var request = YoteiRequest();
        rig.WriteGuest(StreamedAddress, Filled(YoteiChainSize, 0x5A));
        var tail = (Address: StreamedAddress + YoteiMapped, Size: YoteiChainSize - YoteiMapped);
        switch (hole)
        {
            case "never-mapped":
                rig.GuestBacking.Unmapped.Add(tail);
                break;
            case "released-reservation":
                rig.GuestBacking.Unmapped.Add(tail);
                ((IGuestImageStore)rig.Cache).NoteBackingUnmapped(tail.Address, tail.Size);
                break;
            case "mapped-again-then-lost":
                GuestUnmaps(rig, tail.Address, tail.Size);
                rig.GuestBacking.Unmapped.Clear();
                NoteGuestMapped(rig, tail.Address, tail.Size);
                rig.GuestBacking.Unmapped.Add(tail);
                break;
            default:
                GuestUnmaps(rig, StreamedAddress + request.Description.MipLayout[1].Offset + 0x4000, 0x4000);
                break;
        }

        Assert.False(rig.Cache.HoldsMappedTexels(request.Description));
        Assert.False(rig.Cache.CanMakeImageOf(request));
        AssertUploadFails(rig, request);
        Assert.Equal(0, rig.Cache.UnmappedLevelUploads);
    }

    // Level 0 goes away while the upload of the whole chain is recorded but has not run: the next use makes a texture of
    // the rest, in the same command buffer.
    [Fact]
    public void ALevelUnmappedDuringTheUploadLeavesTheTextureOnItsNextUse()
    {
        if (!RequireDevice()) return;
        using var scope = new ResidentLevelsScope(baseLevelCut: true);
        using var rig = new Rig(Device.Value);
        rig.WriteGuest(StreamedAddress, Filled(YoteiChainSize, 0x5A));
        var whole = AcquireChain(rig, YoteiRequest(), submit: false);
        Assert.Equal(0, rig.Cache.UnmappedLevelUploads);
        GuestUnmaps(rig, StreamedAddress + YoteiMapped, YoteiChainSize - YoteiMapped);

        var image = AcquireChain(rig, YoteiRequest());

        Assert.NotSame(whole, image);
        Assert.Equal(1, rig.Cache.UnmappedLevelUploads);
        Assert.All(ReadBlockLevel(rig, image.Texture, 2048, 1), value => Assert.Equal(0x5A, value));
        Assert.All(ReadBlockLevel(rig, image.Texture, 2048, 0), value => Assert.Equal(0, value));
    }

    // A guest thread maps level 0 again while the upload sorts the levels, its note still queued: the upload takes the
    // whole chain rather than leave out a level that is mapped.
    [Fact]
    public void ALevelMappedWhileTheUploadSortsTheLevelsIsUploaded()
    {
        if (!RequireDevice()) return;
        using var scope = new ResidentLevelsScope(baseLevelCut: true);
        using var rig = new Rig(Device.Value);
        var request = YoteiRequest();
        var level = request.Description.MipLayout[0];
        rig.WriteGuest(StreamedAddress, Filled(YoteiChainSize, 0x5A));
        GuestUnmaps(rig, StreamedAddress + YoteiMapped, YoteiChainSize - YoteiMapped);
        var mapped = false;
        rig.GuestBacking.AfterQuery = (StreamedAddress + level.Offset, level.Size, () =>
        {
            mapped = true;
            rig.GuestBacking.Unmapped.Clear();
            rig.WriteGuest(StreamedAddress + YoteiMapped, Filled(YoteiChainSize - YoteiMapped, 0x77));
        });

        var image = AcquireChain(rig, request);

        Assert.True(mapped);
        Assert.False(image.IsCpuDirty);
        AssertRemappedLevelZero(ReadBlockLevel(rig, image.Texture, 2048, 0));
        Assert.All(ReadBlockLevel(rig, image.Texture, 2048, 1), value => Assert.Equal(0x5A, value));
    }

    // Each layer of an array holds its own chain, so its largest levels are holes in the middle of the range; a layer whose
    // level 0 is mapped again gets it while the other stays without.
    [Fact]
    public void AnArrayHoldsTheLevelsEachLayerHasMapped()
    {
        if (!RequireDevice()) return;
        using var scope = new ResidentLevelsScope(baseLevelCut: true);
        using var rig = new Rig(Device.Value);
        ImageRequest Array() => ChainRequest(
            StreamedAddress, GuestPixelFormat.Bc4UNorm, 1024, 11, GuestTileMode.Standard4KB, layers: 3);
        var description = Array().Description;
        var stride = description.Data.Size / 3;
        var level0 = (description.MipLayout[0].Offset, Size: description.MipLayout[0].Size / 3);
        rig.WriteGuest(StreamedAddress, Filled(description.Data.Size, 0x5A));
        for (var layer = 0UL; layer < 3; layer++)
        {
            GuestUnmaps(rig, StreamedAddress + (layer * stride) + level0.Offset, level0.Size);
        }

        var image = AcquireChain(rig, Array());
        for (var layer = 0u; layer < 3; layer++)
        {
            Assert.All(ReadBlockLevel(rig, image.Texture, 1024, 1, layer), value => Assert.Equal(0x5A, value));
            Assert.All(ReadBlockLevel(rig, image.Texture, 1024, 0, layer), value => Assert.Equal(0, value));
        }

        var second = StreamedAddress + stride + level0.Offset;
        rig.GuestBacking.Unmapped.RemoveAt(1);
        rig.WriteGuest(second, Filled(level0.Size, 0x77));
        NoteGuestMapped(rig, second, level0.Size);
        Assert.Same(image, AcquireChain(rig, Array()));
        Assert.All(ReadBlockLevel(rig, image.Texture, 1024, 0, 0), value => Assert.Equal(0, value));
        Assert.All(ReadBlockLevel(rig, image.Texture, 1024, 0, 1), value => Assert.Equal(0x77, value));
        Assert.All(ReadBlockLevel(rig, image.Texture, 1024, 0, 2), value => Assert.Equal(0, value));
        Assert.All(ReadBlockLevel(rig, image.Texture, 1024, 10, 2), value => Assert.Equal(0x5A, value));
    }
}
