// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.Vulkan;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Images;

// The resident-level tests describe a backend whose image cache holds only resident levels (ImageRequestBuilders.PartialMipChains,
// set by the Vulkan backend and by Metal unless SHARPEMU_METAL_V2_PARTIAL_MIP_CHAINS=0); the switch is process-wide, so this
// class shares ImageRequestBuildersTests' collection, which toggles it too.
[Collection(SchedulingStateCollection.Name)]
public sealed class TextureOutsideGuestMemoryTests : IDisposable
{
    private static readonly ShaderImageShape Shape = new(false, false, false, false, TextureNumericClass.Float);
    private readonly bool _previousPartialMipChains = ImageRequestBuilders.PartialMipChains;

    public TextureOutsideGuestMemoryTests() => ImageRequestBuilders.PartialMipChains = true;

    public void Dispose() => ImageRequestBuilders.PartialMipChains = _previousPartialMipChains;

    // Horizon Zero Dawn binds a stale table entry whose T# points past guest GPU memory; it must bind as null.
    [Fact]
    public void ATextureOutsideGuestMemoryBindsAsNull()
    {
        var words = RegisterWords.Texture(TrackerLayout.SpaceBytes + 0x1000_0000, GuestPixelFormat.Bits8_8_8_8UNorm, 256, 256);

        var description = ImageRequestBuilders.Texture(words, Shape).Request.Description;

        Assert.True(ImageDescription.IsEmptyRange(description.Data));
    }

    [Fact]
    public void ATextureInsideGuestMemoryKeepsItsRange()
    {
        var words = RegisterWords.Texture(0x2_0000_0000, GuestPixelFormat.Bits8_8_8_8UNorm, 256, 256);

        var description = ImageRequestBuilders.Texture(words, Shape).Request.Description;

        Assert.Equal(0x2_0000_0000UL, description.Data.Address);
    }

    // A 1D T# has no height; Horizon Zero Dawn leaves 2352 in the field of a 1D array T# it never samples.
    [Theory]
    [InlineData(GuestImageType.Color1D)]
    [InlineData(GuestImageType.Color1DArray)]
    public void AOneDimensionalTextureIgnoresItsHeightField(GuestImageType type)
    {
        var words = RegisterWords.Texture(0x2_0000_0000, GuestPixelFormat.Bits8_8_8_8UNorm, 1128, 2352, type,
            GuestTileMode.Depth, layers: 4);
        var oneDimensional = new ShaderImageShape(false, false, false, false, TextureNumericClass.Float) { OneDimensional = true };

        var description = ImageRequestBuilders.Texture(words, oneDimensional).Request.Description;

        Assert.Equal(1u, description.Extent.Height);
        Assert.Equal(1u, description.Extent.Depth);
    }

    // A depth swizzle has no layout for a block-compressed format; Horizon Zero Dawn leaves such words in a slot it skips.
    [Fact]
    public void ACompressedTextureWithADepthSwizzleBindsAsNull()
    {
        var words = RegisterWords.Texture(0x2_0000_0000, GuestPixelFormat.Bc7UNorm, 2776, 2350, GuestImageType.Color2D,
            GuestTileMode.Depth, maxMip: 10, lastLevel: 10);

        var description = ImageRequestBuilders.Texture(words, Shape).Request.Description;

        Assert.True(ImageDescription.IsEmptyRange(description.Data));
    }

    // Horizon Zero Dawn samples a 16-sample, one-fragment FMASK; every sample reads fragment 0, as a null texture does.
    [Fact]
    public void AOneFragmentFmaskBindsAsNull()
    {
        var words = RegisterWords.Texture(0x2_0000_0000, GuestPixelFormat.Fmask16S16F1, 256, 256);

        var description = ImageRequestBuilders.Texture(words, Shape).Request.Description;

        Assert.True(ImageDescription.IsEmptyRange(description.Data));
    }

    // A direct binding validates its texture inside the rejection scope, so an impossible description is skipped, not fatal.
    [Fact]
    public void AnInvalidDescriptionIsRejectedInsideTheRejectionScope()
    {
        var description = ImageRequestBuilders.Texture(
            RegisterWords.Texture(0x2_0000_0000, GuestPixelFormat.Bits8_8_8_8UNorm, 256, 256), Shape).Request.Description;
        description.BytesPerBlock = 0;

        using (ImageRequestBuilders.RejectInvalidDescriptors())
            Assert.Throws<TextureDescriptorRejectedException>(() => description.Validate());
    }

    // Words a game left in a slot can hold any size and format. The builder must reject them like any other
    // description of no texture; outside the scope they still stop.
    public static TheoryData<GuestPixelFormat, uint, uint, GuestImageType, GuestTileMode, uint> ImpossibleTextures => new()
    {
        { GuestPixelFormat.Bits32_32_32_32Float, 16384, 16384, GuestImageType.Color2D, GuestTileMode.Linear, 1 },
        { GuestPixelFormat.Bits32_32_32_32Float, 16384, 16384, GuestImageType.Color2D, GuestTileMode.Standard64KB, 1 },
        { GuestPixelFormat.Bits8_8_8_8UNorm, 16384, 16384, GuestImageType.Color2DArray, GuestTileMode.Standard64KB, 8 },
        { GuestPixelFormat.Bits32_32_32_32Float, 4096, 4096, GuestImageType.Color3D, GuestTileMode.Standard64KB, 4096 },
        { GuestPixelFormat.Invalid, 256, 256, GuestImageType.Color2D, GuestTileMode.Standard64KB, 1 },
        { (GuestPixelFormat)100, 256, 256, GuestImageType.Color2D, GuestTileMode.Standard64KB, 1 },
        { (GuestPixelFormat)0x1F8, 256, 256, GuestImageType.Color2D, GuestTileMode.Standard64KB, 1 },
    };

    [Theory]
    [MemberData(nameof(ImpossibleTextures))]
    public void WordsThatDescribeNoTextureAreRejectedInsideTheRejectionScope(GuestPixelFormat format, uint width, uint height,
        GuestImageType type, GuestTileMode tile, uint layers)
    {
        using var fatal = new FatalScope();
        var words = RegisterWords.Texture(0x2_0000_0000, format, width, height, type, tile, layers: layers);
        var shape = Shape with { Volume = type == GuestImageType.Color3D, Arrayed = type == GuestImageType.Color2DArray };

        using (ImageRequestBuilders.RejectInvalidDescriptors())
        {
            Assert.Throws<TextureDescriptorRejectedException>(() => ImageRequestBuilders.Texture(words, shape));
        }

        Assert.Empty(fatal.Messages);
        Assert.Throws<SchedulerFatalException>(() => ImageRequestBuilders.Texture(words, shape));
    }

    // Formats the console has and the host does not (4:2:2, an FMASK of 16 samples): a slot that holds one binds as null,
    // and the reason names the format.
    [Theory]
    [InlineData((GuestPixelFormat)147)]
    [InlineData(GuestPixelFormat.Fmask64S16F8)]
    public void AFormatWithoutAHostFormatIsRejectedInsideTheRejectionScope(GuestPixelFormat format)
    {
        using var fatal = new FatalScope();
        var words = RegisterWords.Texture(0x2_0000_0000, format, 256, 256);

        using (ImageRequestBuilders.RejectInvalidDescriptors())
        {
            var rejection = Assert.Throws<TextureDescriptorRejectedException>(() => ImageRequestBuilders.Texture(words, Shape));
            Assert.Contains($"format={(uint)format}", rejection.Message, StringComparison.Ordinal);
        }

        Assert.Empty(fatal.Messages);
    }

    // Horizon Zero Dawn streams with MIN_LOD (4.8 fixed point) while BASE_LEVEL stays 0: the levels under it are unmapped.
    private static ImageRequest StreamedTexture(uint minLod, uint maxMip = 12) =>
        ImageRequestBuilders.Texture(
            RegisterWords.Texture(0x2_0000_0000, GuestPixelFormat.Bc7UNorm, 4096, 4096, GuestImageType.Color2D,
                GuestTileMode.Standard64KB, maxMip: maxMip, lastLevel: maxMip, minLod: minLod), Shape).Request;

    [Fact]
    public void AWholeMinLodStartsTheResidentLevelsThere()
    {
        var request = StreamedTexture(3 * 256);

        Assert.Equal(3u, request.Description.FirstLevel);
        Assert.Equal(10u, request.Description.Resources.Levels);
        Assert.Equal(0u, request.View.BaseLevel);
        Assert.Equal(10u, request.View.LevelCount);
        Assert.Equal(0f, request.View.MinLod);
    }

    [Fact]
    public void AFractionalMinLodKeepsItsFractionInTheView()
    {
        var request = StreamedTexture(3 * 256 + 128);

        Assert.Equal(3u, request.Description.FirstLevel);
        Assert.Equal(0.5f, request.View.MinLod);
    }

    [Fact]
    public void AZeroMinLodKeepsTheWholeChain()
    {
        var request = StreamedTexture(0);

        Assert.Equal(0u, request.Description.FirstLevel);
        Assert.Equal(13u, request.Description.Resources.Levels);
        Assert.Equal(0u, request.View.BaseLevel);
        Assert.Equal(13u, request.View.LevelCount);
    }

    [Fact]
    public void AMinLodPastTheLastLevelKeepsTheLastLevel()
    {
        var request = StreamedTexture(15 * 256);

        Assert.Equal(12u, request.Description.FirstLevel);
        Assert.Equal(1u, request.Description.Resources.Levels);
        Assert.Equal(0u, request.View.BaseLevel);
        Assert.Equal(1u, request.View.LevelCount);
    }

    [Fact]
    public void TheWholeMipChainViewsFromTheResidentLevelWithTheTrueMinLod()
    {
        var whole = ImageRequestBuilders.WithWholeMipChain(StreamedTexture(3 * 256 + 128));

        Assert.Equal(0u, whole.Description.FirstLevel);
        Assert.Equal(13u, whole.Description.Resources.Levels);
        Assert.Equal(3u, whole.View.BaseLevel);
        Assert.Equal(10u, whole.View.LevelCount);
        Assert.Equal(3.5f, whole.View.MinLod);
    }
}
