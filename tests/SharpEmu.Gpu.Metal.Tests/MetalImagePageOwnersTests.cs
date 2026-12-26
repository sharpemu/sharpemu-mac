// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Buffers;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The image owner index (MetalImagePageOwners): an image smaller than an owner page is listed per 64 KiB fine page,
/// a larger one per 1 MiB owner page, and either way the owner page's version moves and its live count shows it.
/// </summary>
public sealed class MetalImagePageOwnersTests
{
    private const ulong OwnerPage = 1UL << MetalImagePageOwners.PageBits;
    private const ulong FinePage = 1UL << MetalImagePageOwners.FinePageBits;
    private const ulong Base = 0x2_0000_0000;

    [Fact]
    public void SmallImageIsListedOnTheFinePagesItCovers()
    {
        if (!MetalImagePageOwners.FinePagesEnabled)
        {
            return;
        }

        var owners = new MetalImagePageOwners();
        var image = new ResourceSlotIdentifier(1, 1);
        var address = Base + 3 * FinePage + 0x100;
        var page = address >> MetalImagePageOwners.PageBits;
        var versionBefore = owners.VersionSum(address, 1);

        owners.Add(address, FinePage, image);

        Assert.True(owners.Find(page) is null or { Count: 0 });
        Assert.True(owners.HasFineOwners(page));
        Assert.Contains(image, owners.FindFine(address >> MetalImagePageOwners.FinePageBits)!);
        Assert.Contains(image, owners.FindFine((address + FinePage - 1) >> MetalImagePageOwners.FinePageBits)!);
        Assert.True(owners.FindFine((address >> MetalImagePageOwners.FinePageBits) + 2) is null or { Count: 0 });
        Assert.True(owners.MayHaveOwners(address, 1));
        Assert.NotEqual(versionBefore, owners.VersionSum(address, 1));
    }

    [Fact]
    public void SmallImageAcrossAnOwnerPageBoundaryMarksBothOwnerPages()
    {
        if (!MetalImagePageOwners.FinePagesEnabled)
        {
            return;
        }

        var owners = new MetalImagePageOwners();
        var image = new ResourceSlotIdentifier(2, 1);
        var address = Base + 5 * OwnerPage - FinePage / 2;

        owners.Add(address, FinePage, image);

        Assert.True(owners.HasFineOwners(address >> MetalImagePageOwners.PageBits));
        Assert.True(owners.HasFineOwners((address + FinePage - 1) >> MetalImagePageOwners.PageBits));
        Assert.False(owners.HasFineOwners((address >> MetalImagePageOwners.PageBits) - 1));
    }

    [Fact]
    public void LargeImageStaysOnTheOwnerPages()
    {
        var owners = new MetalImagePageOwners();
        var image = new ResourceSlotIdentifier(3, 1);
        var address = Base + 9 * OwnerPage;

        owners.Add(address, 2 * OwnerPage, image);

        for (var page = address >> MetalImagePageOwners.PageBits; page < (address + 2 * OwnerPage) >> MetalImagePageOwners.PageBits; page++)
        {
            Assert.Contains(image, owners.Find(page)!);
            Assert.False(owners.HasFineOwners(page));
        }

        Assert.True(owners.FindFine(address >> MetalImagePageOwners.FinePageBits) is null or { Count: 0 });
    }

    [Fact]
    public void TheFineMaskMarksTheFinePagesThatListAnOwner()
    {
        if (!MetalImagePageOwners.FinePagesEnabled)
        {
            return;
        }

        var owners = new MetalImagePageOwners();
        var address = Base + 20 * OwnerPage;
        var page = address >> MetalImagePageOwners.PageBits;
        var first = new ResourceSlotIdentifier(6, 1);
        var second = new ResourceSlotIdentifier(7, 1);
        var third = new ResourceSlotIdentifier(8, 1);

        // Fine pages 2-3 (one image across both), 3 again, and 15.
        owners.Add(address + 2 * FinePage + 0x8000, FinePage, first);
        owners.Add(address + 3 * FinePage, 0x2000, second);
        owners.Add(address + 15 * FinePage, 0x2000, third);
        Assert.Equal((ushort)0b1000_0000_0000_1100, owners.FineMask(page));

        // A fine page keeps its bit while any owner is left on it.
        owners.Remove(address + 3 * FinePage, 0x2000, second);
        Assert.Equal((ushort)0b1000_0000_0000_1100, owners.FineMask(page));
        owners.Remove(address + 2 * FinePage + 0x8000, FinePage, first);
        Assert.Equal((ushort)0b1000_0000_0000_0000, owners.FineMask(page));
        owners.Remove(address + 15 * FinePage, 0x2000, third);
        Assert.Equal((ushort)0, owners.FineMask(page));
        Assert.False(owners.HasFineOwners(page));
    }

    [Fact]
    public void RemovingASmallImageClearsItsFinePagesAndMovesTheVersion()
    {
        var owners = new MetalImagePageOwners();
        var image = new ResourceSlotIdentifier(4, 1);
        var other = new ResourceSlotIdentifier(5, 1);
        var address = Base + 12 * OwnerPage + FinePage;
        var page = address >> MetalImagePageOwners.PageBits;

        owners.Add(address, 0x4000, image);
        owners.Add(address + 4 * FinePage, 0x4000, other);
        var versionAdded = owners.VersionSum(address, 1);

        owners.Remove(address, 0x4000, image);

        Assert.NotEqual(versionAdded, owners.VersionSum(address, 1));
        Assert.False(owners.MayHaveOwners(address, 0x4000));
        Assert.True(owners.FindFine(address >> MetalImagePageOwners.FinePageBits) is null or { Count: 0 });
        if (MetalImagePageOwners.FinePagesEnabled)
        {
            Assert.True(owners.HasFineOwners(page));
            owners.Remove(address + 4 * FinePage, 0x4000, other);
            Assert.False(owners.HasFineOwners(page));
        }
    }

    // A texture memo stamp's sum (StampVersionSum) moves for an image within 64 KiB of the stamp's bytes, whole page or
    // fine, and not for one elsewhere in the same 1 MiB page; a page the range covers whole moves for any image in it.
    [Fact]
    public void StampVersionsMoveOnlyForImagesNearTheStampedBytes()
    {
        if (!MetalImagePageOwners.FineStampVersions)
        {
            return;
        }

        var owners = new MetalImagePageOwners();
        var stamped = Base + 2 * FinePage;
        var before = owners.StampVersionSum(stamped, FinePage);

        owners.Add(Base + 10 * FinePage, FinePage, new ResourceSlotIdentifier(10, 1));
        Assert.Equal(before, owners.StampVersionSum(stamped, FinePage));
        Assert.NotEqual(0L, owners.VersionSum(Base, 1));

        owners.Add(Base + 2 * FinePage + 0x1000, 0x1000, new ResourceSlotIdentifier(11, 1));
        var near = owners.StampVersionSum(stamped, FinePage);
        Assert.NotEqual(before, near);

        owners.Add(Base, OwnerPage, new ResourceSlotIdentifier(12, 1));
        var whole = owners.StampVersionSum(stamped, FinePage);
        Assert.NotEqual(near, whole);

        owners.Remove(Base + 10 * FinePage, FinePage, new ResourceSlotIdentifier(10, 1));
        Assert.Equal(whole, owners.StampVersionSum(stamped, FinePage));

        // A range over two whole pages reads their owner versions: an image anywhere in them moves it.
        var wide = owners.StampVersionSum(Base, 2 * OwnerPage);
        owners.Add(Base + OwnerPage + 7 * FinePage, FinePage, new ResourceSlotIdentifier(13, 1));
        Assert.NotEqual(wide, owners.StampVersionSum(Base, 2 * OwnerPage));
    }
}
