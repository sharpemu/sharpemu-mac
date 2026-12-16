// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Unmapping guest memory ends what the host recorded about the surfaces there (upstream GuestImageCache.Tracking Unregister:
// _dccKeyFills.Forget, ForgetMaskedHtileDepthClears). A surface the guest places in the reused memory owes neither.
public sealed unsafe partial class MetalDccMaterializationTests
{
    // A host fill of the old surface's keys, an unmap, then a new surface there whose keys a GPU store writes after the GPU
    // wrote the surface: the clear those keys hold applies. With the old record kept, the lookup would date the new
    // surface's write after the old fill and skip the clear as late.
    [Fact]
    public void CacheFix_UnmapForgetsHostKeyFillsOfTheOldSurface()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Lookup(ImageRole.ColorTarget);
        rig.FillMetadata(0x00);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);

        ((IGuestImageStore)rig.Cache).Unregister(ImageAddress, MetadataAddress + SliceSize - ImageAddress);

        // The new surface: uncompressed keys, drawn to, then its keys rewritten by a GPU store.
        rig.FillMetadata(0x55);
        var target = rig.Lookup(ImageRole.ColorTarget);
        rig.Cache.MarkGpuWritten(target);
        rig.FillMetadata(0x00);
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);
        rig.Lookup();

        Assert.Equal(1, rig.Owner.Clears);
        Assert.Equal(0, rig.Cache.TakeDccLateClearsSkipped());
    }

    // A masked HTILE depth clear over unmapped words is not applied to a surface registered there later.
    [Fact]
    public void CacheFix_UnmapForgetsMaskedHtileDepthClears()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.NoteMaskedHtileDepthClear(MetadataAddress, SliceSize, 0.5f);
        Assert.Equal(1, rig.Cache.MaskedHtileDepthClearCount);

        ((IGuestImageStore)rig.Cache).Unregister(MetadataAddress, SliceSize);

        Assert.Equal(0, rig.Cache.MaskedHtileDepthClearCount);
    }
}
