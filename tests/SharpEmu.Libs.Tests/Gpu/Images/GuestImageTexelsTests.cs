// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Images;

/// <summary>
/// The shared rule both image caches apply to a T# read from a table (GuestImageTexels, upstream's
/// GuestImageCache.HoldsMappedTexels / CanMakeImageOf): a texture from level 0 needs every texel page mapped, a streamed
/// one (FirstLevel above 0) only its first page, and metadata it enables must be mapped and, for one-level DCC, laid out
/// in whole 4 KiB blocks per slice.
/// </summary>
public sealed class GuestImageTexelsTests
{
    private const ulong Page = 0x10000;
    private const ulong Texels = 0x10_0000;

    // Pages mapped one by one, as a title maps and unmaps a texture's 64 KiB pages.
    private sealed class Pages : IGuestBackedSpace
    {
        public readonly HashSet<ulong> Mapped = [];

        public bool IsBackedRange(ulong address, ulong size)
        {
            for (var page = address / Page; page <= (address + size - 1) / Page; page++)
            {
                if (!Mapped.Contains(page)) return false;
            }

            return true;
        }

        public bool IsBackedView(ulong address) => IsBackedRange(address, 1);
        public bool TryHoldRange(ulong address, ulong size) => throw new NotSupportedException();
        public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) => throw new NotSupportedException();
        public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) =>
            throw new NotSupportedException();
        public bool TryUnmapBacked(ulong address, ulong size) => throw new NotSupportedException();
        public bool TryClearBacking(ulong offset, ulong size) => throw new NotSupportedException();
        public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => throw new NotSupportedException();
        public bool TryReadBacking(ulong address, Span<byte> data) => throw new NotSupportedException();

        public void Map(ulong address, ulong size)
        {
            for (var page = address / Page; page < (address + size + Page - 1) / Page; page++) Mapped.Add(page);
        }
    }

    private static ImageDescription Texture(uint firstLevel = 0) => new()
    {
        Data = new GuestSpan(Texels, 4 * Page),
        FirstLevel = firstLevel,
        Resources = new SubresourceCount(1, 1),
    };

    [Fact]
    public void ATextureFromLevelZeroNeedsEveryTexelPageMapped()
    {
        var pages = new Pages();
        pages.Map(Texels, 3 * Page);
        Assert.True(GuestImageTexels.IsBackedImageRange(pages, Texture().Data));
        Assert.False(GuestImageTexels.HoldsMappedTexels(pages, Texture()));
        pages.Map(Texels + 3 * Page, Page);
        Assert.True(GuestImageTexels.HoldsMappedTexels(pages, Texture()));
    }

    [Fact]
    public void AStreamedTextureNeedsOnlyItsMappedPrefix()
    {
        var pages = new Pages();
        pages.Map(Texels, Page);
        Assert.True(GuestImageTexels.HoldsMappedTexels(pages, Texture(firstLevel: 2)));
        Assert.False(GuestImageTexels.HoldsMappedTexels(new Pages(), Texture(firstLevel: 2)));
        Assert.False(GuestImageTexels.HoldsMappedTexels(pages, new ImageDescription()));
    }

    [Fact]
    public void MetadataAnImageEnablesMustBeMappedAndOneLevelDccLaidOutInBlocks()
    {
        var pages = new Pages();
        pages.Map(Texels, 4 * Page);
        var request = new ImageRequest { Description = Texture() };
        Assert.True(GuestImageTexels.CanMakeImageOf(pages, request));

        const ulong keys = 0x80_0000;
        request.Description.Metadata = new MetadataDescription { Kind = MetadataKind.Htile, Range = new GuestSpan(keys, 0x1000) };
        Assert.False(GuestImageTexels.CanMakeImageOf(pages, request));
        pages.Map(keys, Page);
        Assert.True(GuestImageTexels.CanMakeImageOf(pages, request));

        request.Description.Metadata = new MetadataDescription { Kind = MetadataKind.Dcc, Range = new GuestSpan(keys, 0x1800) };
        Assert.False(GuestImageTexels.CanMakeImageOf(pages, request));
        request.Description.Metadata.Range = new GuestSpan(keys, 0x2000);
        Assert.True(GuestImageTexels.CanMakeImageOf(pages, request));
    }
}
