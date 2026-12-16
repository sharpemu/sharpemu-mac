// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The late rule dates each depth slice of a volume on its own (upstream CachedImage.NoteLayerWrite counts a volume's layers
// as Extent.Depth; GuestImageCache.Metadata MaterializeDccClear reads LayerWriteSequence(slice)). A GPU write of one plane
// after a host fill of the volume's keys makes that plane's clear late, not every plane's.
public sealed unsafe partial class MetalDccMaterializationTests
{
    [Fact]
    public void CacheFix_AGpuWriteOfOneVolumePlaneLeavesTheOtherPlanesClearsDue()
    {
        if (!RequireDevice()) return;
        const uint Written = VolumePlanes - 1;
        using var rig = new Rig(Device.Value);
        FillVolumeMetadata(rig, [0x55, 0x55, 0x55, 0x55]);
        var request = VolumeRequest();
        rig.Cache.FindImage(ref request);
        Assert.Equal(0, rig.Owner.Clears);

        // The host fills the keys of every plane but the last with a clear code.
        FillVolumeMetadata(rig, [0x00, 0x00, 0x00, 0x55]);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize * Written, 0);

        // The GPU then writes the last plane alone: a GPU store of its keys, read through a view of that plane, clears it.
        rig.Backing.TryWriteBacking(MetadataAddress + SliceSize * Written, Enumerable.Repeat((byte)0x00, (int)SliceSize).ToArray());
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress + SliceSize * Written, SliceSize);
        var plane = PlaneRequest(Written);
        rig.Cache.FindImage(ref plane);
        Assert.Equal([Written, 1u], rig.Owner.ClearRanges.SelectMany(static range => new[] { range.BaseLayer, range.LayerCount }));

        // The volume's lookup: the filled planes were not written since their fill, so their clear is due; the written
        // plane's keys were consumed by its own clear.
        request = VolumeRequest();
        rig.Cache.FindImage(ref request);

        Assert.Equal(
            [Written, 1u, 0u, Written],
            rig.Owner.ClearRanges.SelectMany(static range => new[] { range.BaseLayer, range.LayerCount }));
        Assert.Equal(0, rig.Cache.TakeDccLateClearsSkipped());
    }

    // A 2D view of one depth plane of VolumeRequest's volume: its DCC scan reads that plane's keys alone.
    private static ImageRequest PlaneRequest(uint plane)
    {
        var request = VolumeRequest();
        return new ImageRequest(request.Description, request.View with
        {
            Type = GpuImageViewType.Type2D,
            BaseLayer = plane,
            LayerCount = 1,
        }, ImageRole.Texture);
    }
}
