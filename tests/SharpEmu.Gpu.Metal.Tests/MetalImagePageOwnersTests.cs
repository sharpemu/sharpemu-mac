// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Scheduling;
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

    // A holder of a version sum that reads the change count before it checked the sum may skip the sum while the count
    // stands, so every image that comes or goes has to move it, on fine pages and on whole ones.
    [Theory]
    [InlineData(FinePage)]
    [InlineData(2 * OwnerPage)]
    public void EveryImageThatComesOrGoesMovesTheChangeCount(ulong size)
    {
        var owners = new MetalImagePageOwners();
        var image = new ResourceSlotIdentifier(9, 1);
        var before = owners.Changes;
        Assert.True(before >= 0, "-1 stands for a sum never checked");

        owners.Add(Base, size, image);
        var added = owners.Changes;
        Assert.NotEqual(before, added);
        _ = owners.StampVersionSum(Base, size);
        Assert.Equal(added, owners.Changes);

        owners.Remove(Base, size, image);
        Assert.NotEqual(added, owners.Changes);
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

    // The counts are looked at whole vectors at a time, a leaf of 256 MiB after the other: the first and last page of a range, a
    // leaf no image was ever in, and one whose images all left.
    [Fact]
    public void ARangeOfAnySizeHasOwnersExactlyWhereItSharesAFinePageWithAnImage()
    {
        const ulong Leaf = 1UL << 28;
        var random = new Random(5);
        var owners = new MetalImagePageOwners();
        var images = new List<(ulong First, ulong Last, ulong Address, ulong Size, ResourceSlotIdentifier Id)>();
        for (var step = 0; step < 4_000; step++)
        {
            if (images.Count > 12 || (images.Count != 0 && random.Next(4) == 0))
            {
                var gone = random.Next(images.Count);
                owners.Remove(images[gone].Address, images[gone].Size, images[gone].Id);
                images.RemoveAt(gone);
            }
            else
            {
                // Often at the end of a leaf.
                var at = Base + (ulong)random.Next(4) * 2 * Leaf + (random.Next(2) == 0 ? Leaf - (ulong)random.Next(1, 4) * FinePage : (ulong)random.Next(4096) * FinePage);
                var bytes = (ulong)random.Next(1, 6) * FinePage / 2;
                var id = new ResourceSlotIdentifier((uint)step + 1, 1);
                owners.Add(at, bytes, id);
                images.Add((at / FinePage, (at + bytes - 1) / FinePage, at, bytes, id));
            }

            var address = Base + (ulong)random.Next(8 * 4096) * FinePage + (ulong)random.Next((int)FinePage);
            var size = random.Next(3) == 0 ? (ulong)random.Next(1, 0x2000) : (ulong)random.Next(1, 3 * 4096) * FinePage;
            var (first, last) = (address / FinePage, (address + size - 1) / FinePage);
            Assert.Equal(images.Any(image => image.First <= last && first <= image.Last), owners.MayHaveOwners(address, size));
        }
    }
}

/// <summary>Which blocks of guest memory hold one of a set of addresses (MetalStartBlocks).</summary>
public sealed class MetalStartBlocksTests
{
    [Fact]
    public void ARangeMayHoldAnAddressExactlyWhileOneIsInItsBlocks()
    {
        const ulong Block = 1UL << MetalStartBlocks.BlockBits;
        var blocks = new MetalStartBlocks();
        Assert.False(blocks.MayHold(0, ulong.MaxValue));

        blocks.Add(5 * Block + 7);
        blocks.Add(6 * Block - 1);
        Assert.True(blocks.MayHold(5 * Block + 100, 5 * Block + 200));
        Assert.True(blocks.MayHold(0, 5 * Block));
        Assert.True(blocks.MayHold(6 * Block - 1, 900 * Block));
        Assert.False(blocks.MayHold(0, 5 * Block - 1));
        Assert.False(blocks.MayHold(6 * Block, 900 * Block));

        blocks.Remove(5 * Block + 7);
        Assert.True(blocks.MayHold(5 * Block, 5 * Block));
        blocks.Remove(6 * Block - 1);
        Assert.False(blocks.MayHold(0, ulong.MaxValue));
    }

    // Nothing past the tracked address space is lost: it shares the last block.
    [Fact]
    public void AnAddressPastTheTrackedSpaceIsStillFound()
    {
        var blocks = new MetalStartBlocks();
        blocks.Add(ulong.MaxValue - 5);
        Assert.True(blocks.MayHold(1UL << 60, ulong.MaxValue));
        Assert.True(blocks.MayHold(0, MetalImagePageOwners.AddressSpaceSize - 1));
        Assert.False(blocks.MayHold(0, MetalImagePageOwners.AddressSpaceSize / 2));
    }

    // Refused, not counted below zero; a speculative thread's fatal is an exception instead of the end of the process.
    [Fact]
    public void AnAddressThatWasNeverAddedCannotLeave()
    {
        var blocks = new MetalStartBlocks();
        blocks.Add(0x1000);
        blocks.Remove(0x1000);

        Assert.Throws<GpuFatal.AbandonedWorkException>(() => GpuFatal.Speculatively(() =>
        {
            blocks.Remove(0x1000);
            return 0;
        }));
    }
}
