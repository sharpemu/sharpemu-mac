// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Keys that share a host page with something else: an arm64 process opens 16 KiB for a store that faults, while keys are
// known by 4 KiB (MetalImageCache.MetadataPages.cs).
public sealed unsafe partial class MetalDccMaterializationTests
{
    private const ulong Label = MetadataAddress + SliceSize;
    private static readonly bool PagesHoldSeveralSlices = TrackerLayout.PageBytes > SliceSize;

    // The keys still say "cleared" after the target was drawn to, so taking the label for a rewrite of them would clear the
    // target once more.
    [Fact]
    public void MaterializeDcc_AStoreBesideTheKeysIsNoNewClear()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        ClaimKeys(rig, SliceSize);

        var store = (IGuestImageStore)rig.Cache;
        Assert.Equal(PagesHoldSeveralSlices, store.MarkCpuWrite(Label, 8));
        Assert.Equal(PagesHoldSeveralSlices ? 1 : 0, rig.Cache.TakeMetadataWatchesOpened());
        Assert.Equal(!PagesHoldSeveralSlices, rig.Cache.MetadataWatchOverlaps(MetadataAddress, SliceSize));

        LookupKeys(rig, SliceSize);
        Assert.Equal(1, rig.Owner.Clears);

        // The lookup watched the keys again, so a store into them is a new clear.
        Assert.True(store.MarkCpuWrite(MetadataAddress + 0x40, 8));
        LookupKeys(rig, SliceSize);
        Assert.Equal(2, rig.Owner.Clears);
    }

    // A store that goes past the protection opens no page.
    [Fact]
    public void MaterializeDcc_AnExactStoreBesideTheKeysLeavesThemWatched()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        ClaimKeys(rig, SliceSize);

        var store = (IGuestImageStore)rig.Cache;
        Assert.False(store.MarkPreciseCpuWrite(Label, 8));
        Assert.False(store.MarkCpuWriteLanded(Label, 8));
        Assert.True(rig.Cache.MetadataWatchOverlaps(MetadataAddress, SliceSize));
        Assert.Equal(0, rig.Cache.TakeMetadataWatchesOpened());
    }

    // The keys fill two host pages and end in a third, which the label opens. A store into the first page rewrites the
    // slice as much as one into the third would.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MaterializeDcc_KeysOpenedInPartAreRewrittenWhole(bool lookedUpBetween)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const ulong Pages = 2 * 0x4000;
        const ulong Keys = Pages + SliceSize;
        ClaimKeys(rig, Keys);

        var store = (IGuestImageStore)rig.Cache;
        Assert.Equal(PagesHoldSeveralSlices, store.MarkCpuWrite(MetadataAddress + Keys, 8));
        Assert.True(rig.Cache.MetadataWatchOverlaps(MetadataAddress, Pages));
        if (lookedUpBetween)
        {
            LookupKeys(rig, Keys);
            Assert.Equal(1, rig.Owner.Clears);
            Assert.True(rig.Cache.MetadataWatchOverlaps(MetadataAddress + Pages, SliceSize));
        }

        Assert.True(store.MarkCpuWrite(MetadataAddress + (Pages / 2), 8));
        Assert.False(rig.Cache.MetadataWatchOverlaps(MetadataAddress, Keys));
        LookupKeys(rig, Keys);
        Assert.Equal(2, rig.Owner.Clears);
        Assert.True(rig.Cache.MetadataWatchOverlaps(MetadataAddress + Pages, SliceSize));
    }

    // The target's keys say "cleared" and one lookup has applied it.
    private static void ClaimKeys(Rig rig, ulong size)
    {
        FillKeys(rig, size, 0x55);
        LookupKeys(rig, size);
        FillKeys(rig, size, 0x00);
        LookupKeys(rig, size);
        Assert.Equal(1, rig.Owner.Clears);
        Assert.True(rig.Cache.MetadataWatchOverlaps(MetadataAddress, size));
    }

    private static void FillKeys(Rig rig, ulong size, byte key) =>
        rig.Backing.TryWriteBacking(MetadataAddress, Enumerable.Repeat(key, (int)size).ToArray());

    private static void LookupKeys(Rig rig, ulong size)
    {
        var request = rig.Request(ImageRole.ColorTarget);
        request.Description.Metadata.Range = new GuestSpan(MetadataAddress, size);
        rig.Cache.FindImage(ref request);
    }
}
