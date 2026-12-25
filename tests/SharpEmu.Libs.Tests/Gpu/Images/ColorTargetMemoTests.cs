// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Images;

[Collection(SchedulingStateCollection.Name)]
public sealed class ColorTargetMemoTests
{
    [Fact]
    public void EquivalentMasksAndCollidingTargetsReuseBuiltLayouts()
    {
        // These addresses collide in the original eight-slot address hash.
        var targets = Enumerable.Range(0, 4).Select(i =>
            RegisterWords.Color(0x31000000UL + (ulong)i * 0x800000, 64, 64)).ToArray();
        foreach (var words in targets)
        {
            Assert.NotNull(ImageRequestBuilders.ColorTarget(words, 1, 0, false));
        }

        ulong sum = 0;
        var allocated = AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            for (var repeat = 0; repeat < 128; repeat++)
            {
                foreach (var words in targets)
                {
                    var result = ImageRequestBuilders.ColorTarget(words, 0xFFFF, 0, true)!.Value;
                    sum += result.Request.Description.MipLayout[0].Size;
                }
            }
        });
        Assert.True(sum > 0);
        Assert.True(allocated <= 512, $"Warm equivalent targets allocated {allocated} bytes.");
    }

    // Three sets of six equal-sized attachments, laid out back to back 64 KB or 8 MB apart, as a G-buffer's are: the
    // old address hash put all of them in one or two buckets of four.
    [Theory]
    [InlineData(0x10000UL)]
    [InlineData(0x800000UL)]
    public void EighteenTargetsAnAlignedStrideApartStayMemoised(ulong stride)
    {
        var targets = Enumerable.Range(0, 18).Select(i => RegisterWords.Color(0x40000000UL + (ulong)i * stride, 64, 64)).ToArray();
        foreach (var words in targets)
        {
            Assert.NotNull(ImageRequestBuilders.ColorTarget(words, 15, 0, false));
        }

        ulong sum = 0;
        var allocated = AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            for (var repeat = 0; repeat < 32; repeat++)
            {
                foreach (var words in targets)
                {
                    sum += ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value.Request.Description.MipLayout[0].Size;
                }
            }
        });
        Assert.True(sum > 0);
        Assert.True(allocated <= 512, $"Eighteen warm targets {stride:X} bytes apart allocated {allocated} bytes.");
    }

    [Fact]
    public void NativeMetadataModeIsPartOfTheMemoKey()
    {
        var previous = (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata);
        var words = RegisterWords.Color(0x32000000, 64, 64, GuestTileMode.RenderTarget);
        words = words with { Info = words.Info | (1u << 13), CmaskAddress = 0x34000000, ClearWord0 = 0xff000000 };
        try
        {
            ImageRequestBuilders.CmaskClearMetadata = false;
            ImageRequestBuilders.NativeColorClearMetadata = true;
            var enabled = ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value;
            Assert.True(enabled.Request.Description.Metadata.NativeColorClear);
            ImageRequestBuilders.NativeColorClearMetadata = false;
            var disabled = ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value;
            Assert.False(disabled.Request.Description.Metadata.NativeColorClear);
            Assert.Equal(MetadataKind.None, disabled.Request.Description.Metadata.Kind);
            ImageRequestBuilders.NativeColorClearMetadata = true;
            Assert.True(ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value.Request.Description.Metadata.NativeColorClear);
        }
        finally
        {
            (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata) = previous;
        }
    }

    // The Metal backend: its own DCC tracking, and the CMASK description alone.
    [Fact]
    public void CmaskMetadataAloneDescribesTheTileMaskAndIsPartOfTheMemoKey()
    {
        var previous = (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata);
        var words = RegisterWords.Color(0x36000000, 64, 64, GuestTileMode.RenderTarget);
        words = words with { Info = words.Info | (1u << 13), CmaskAddress = 0x37000000, ClearWord0 = 0xff000000 };
        try
        {
            ImageRequestBuilders.NativeColorClearMetadata = false;
            ImageRequestBuilders.CmaskClearMetadata = false;
            Assert.Equal(MetadataKind.None, Metadata(words).Kind);

            ImageRequestBuilders.CmaskClearMetadata = true;
            var described = Metadata(words);
            Assert.Equal(MetadataKind.Cmask, described.Kind);
            Assert.True(described.NativeColorClear);
            Assert.Equal(new GuestSpan(0x37000000, 0x1000), described.Range);
            Assert.Equal(1f, described.PackedColorClear.Float32_3);

            // A target the colour block does not fast-clear, and one that has DCC keys, name no tile mask.
            Assert.Equal(MetadataKind.None, Metadata(words with { Info = words.Info & ~(1u << 13) }).Kind);
            Assert.NotEqual(MetadataKind.Cmask, Metadata(words with { Info = words.Info | (1u << 28), DccAddress = 0x38000000 }).Kind);
        }
        finally
        {
            (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata) = previous;
        }

        static MetadataDescription Metadata(in ColorTargetWords words) =>
            ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value.Request.Description.Metadata;
    }

    // The clear words are one packed texel of any size; only a value that cannot be carried (a NaN) is not described.
    [Theory]
    [InlineData(1u, 0u, 0u, 0u, true)] // COLOR_8 UNORM
    [InlineData(2u, 7u, 0u, 0u, true)] // COLOR_16 FLOAT
    [InlineData(2u, 7u, 0x3C00u, 0u, true)]
    [InlineData(2u, 7u, 0x7E00u, 0u, false)]
    [InlineData(5u, 7u, 0x0000F0E2u, 0u, true)] // COLOR_16_16 FLOAT
    [InlineData(12u, 7u, 0u, 0u, true)] // COLOR_16_16_16_16 FLOAT
    [InlineData(12u, 7u, 0u, 0x3C000000u, true)]
    [InlineData(12u, 7u, 0u, 0x7E000000u, false)]
    [InlineData(10u, 0u, 0x01020304u, 0u, true)] // COLOR_8_8_8_8 UNORM
    public void AFastClearIsDescribedWhenItsColourIsKnown(uint format, uint numberType, uint clearWord0, uint clearWord1, bool described)
    {
        var previous = (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata);
        var words = RegisterWords.Color(0x3A000000 + (format << 16), 64, 64, GuestTileMode.RenderTarget);
        words = words with
        {
            Info = (words.Info & ~((0x1Fu << 2) | (7u << 8))) | (format << 2) | (numberType << 8) | (1u << 13),
            CmaskAddress = 0x3B000000,
            ClearWord0 = clearWord0,
            ClearWord1 = clearWord1,
        };
        try
        {
            ImageRequestBuilders.NativeColorClearMetadata = false;
            ImageRequestBuilders.CmaskClearMetadata = true;
            var metadata = ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value.Request.Description.Metadata;
            Assert.Equal(described ? MetadataKind.Cmask : MetadataKind.None, metadata.Kind);
            Assert.Equal(described, metadata.PackedColorClearSupported);
        }
        finally
        {
            (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata) = previous;
        }
    }

    // Every fast clear that is not described is reported, with what stands in its way.
    [Theory]
    [InlineData("multisampled", GuestTileMode.RenderTarget, 0u, 2u, 0u)]
    [InlineData("layout", GuestTileMode.RenderTarget, 1u, 0u, 0u)]
    [InlineData("layout", GuestTileMode.Linear, 0u, 0u, 0u)]
    [InlineData("valid range", GuestTileMode.RenderTarget, 0u, 0u, 0x100u)]
    public void AFastClearThatIsNotDescribedIsReported(string reason, GuestTileMode tile, uint maxMip, uint samplesLog2, uint maskOffset)
    {
        var previous = (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata);
        var words = RegisterWords.Color(
            0x3C000000, 64, 64, tile, maxMip, samplesLog2: samplesLog2, fragmentsLog2: samplesLog2, type: ChannelType.SNorm);
        words = words with { Info = words.Info | (1u << 13), CmaskAddress = 0x3D000000 + maskOffset };
        try
        {
            ImageRequestBuilders.NativeColorClearMetadata = false;
            ImageRequestBuilders.CmaskClearMetadata = true;
            var description = ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value.Request.Description;
            Assert.Equal(MetadataKind.None, description.Metadata.Kind);
            Assert.Contains(ImageRequestBuilders.IgnoredCmaskClears(description.PixelFormat), said => said.Contains(reason));
        }
        finally
        {
            (ImageRequestBuilders.NativeColorClearMetadata, ImageRequestBuilders.CmaskClearMetadata) = previous;
        }
    }

    [Fact]
    public void MaskedTargetAndChangedRegistersDoNotReuseAnActiveRequest()
    {
        var words = RegisterWords.Color(0x35000000, 64, 64);
        var active = ImageRequestBuilders.ColorTarget(words, 1, 0, false)!.Value;
        Assert.Null(ImageRequestBuilders.ColorTarget(words, 0xF0, 0, false));
        Assert.NotNull(ImageRequestBuilders.ColorTarget(words, 0, 0, true));
        Assert.Null(ImageRequestBuilders.ColorTarget(words with { BaseAddress = 0 }, 0, 0, true));
        var changed = RegisterWords.Color(words.BaseAddress, 128, 32);
        var resolved = ImageRequestBuilders.ColorTarget(changed, 2, 0, false)!.Value;
        Assert.Equal(128u, resolved.Extent.Width);
        Assert.Equal(32u, resolved.Extent.Height);
        Assert.Equal(64u, active.Extent.Width);
        var copied = active.Request.Description;
        copied.MipLayout[0] = default;
        Assert.NotEqual(0UL, ImageRequestBuilders.ColorTarget(words, 15, 0, false)!.Value.Request.Description.MipLayout[0].Size);
    }
}
