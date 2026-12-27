// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// DCC keys 0x40, 0x80 and 0xC0 over surfaces of integer formats (MetalImageCache.DccFixedClears.cs). The clear of real texels
// is in ComputeSceneTests.DccIntegerClear.cs.
public sealed unsafe partial class MetalDccMaterializationTests
{
    // A target whose keys the cache tracks as surface metadata (no range in its request) loads the clear as its pass begins.
    [Theory]
    [InlineData((byte)0xC0, 0xFFFFFFFFu)]
    [InlineData((byte)0x00, 0u)]
    public void AnIntegerTargetLoadsTheOnesOfItsFormat(byte key, uint expected)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = IntegerTargetRequest();
        rig.Cache.TryAbsorbDccFill(MetadataAddress, SliceSize, key * 0x01010101u);
        rig.Cache.AcquireColorTargetView(rig.Cache.FindImage(ref request), in request);
        var resolution = new ColorTargetResolution(
            request, request.Description.Data.Address, request.Description.Data.Size, new GpuExtent2D(4, 4), 0, 0, 1, default,
            true, PackedClearValue.SupportsDccFixedColor(GpuFormat.R32Uint), default);

        Assert.True(rig.Cache.TryConsumeDccAttachmentClear(in request, in resolution, out var clear));

        Assert.Equal(expected, clear.Uint32_0);
        Assert.Equal(0, rig.Cache.TakeDccClearsRefused());
        // Consumed: the next pass loads what this one stored.
        Assert.False(rig.Cache.TryConsumeDccAttachmentClear(in request, in resolution, out _));
    }

    // A volume is cleared in the format its texture has; the ones of another integer format are not a colour of it. Said and
    // counted, and the image is left alone. A clear to zero is the same in every format.
    [Theory]
    [InlineData((byte)0xC0, 0, 1)]
    [InlineData((byte)0x00, 1, 0)]
    public void AVolumeHeldInAnotherFormatRefusesTheOnesOfAnIntegerView(byte key, int clears, long refused)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillVolumeMetadata(rig, [0x55, 0x55, 0x55, 0x55]);
        var request = VolumeRequest();
        rig.Cache.FindImage(ref request);

        FillVolumeMetadata(rig, [key, 0x55, 0x55, 0x55]);
        request = VolumeRequest();
        request = new ImageRequest(request.Description, request.View with { Format = GpuFormat.R32Uint }, ImageRole.Texture);
        rig.Cache.FindImage(ref request);

        Assert.Equal(clears, rig.Owner.Clears);
        Assert.Equal(refused, rig.Cache.TakeDccClearsRefused());
    }

    // Keys that only start like a clear are no clear: nothing is refused.
    [Fact]
    public void KeysThatAreNotUniformAreNotCountedAsARefusedClear()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        FillVolumeMetadata(rig, [0x55, 0x55, 0x55, 0x55]);
        var request = VolumeRequest();
        rig.Cache.FindImage(ref request);

        FillVolumeMetadata(rig, [0xC0, 0x55, 0x55, 0x55]);
        rig.Backing.TryWriteBacking(MetadataAddress + SliceSize - 1, [0xFF]);
        request = VolumeRequest();
        request = new ImageRequest(request.Description, request.View with { Format = GpuFormat.R32Uint }, ImageRole.Texture);
        rig.Cache.FindImage(ref request);

        Assert.Equal(0, rig.Owner.Clears);
        Assert.Equal(0, rig.Cache.TakeDccClearsRefused());
    }

    private static ImageRequest IntegerTargetRequest()
    {
        var sampled = SampledDccRequest();
        var description = sampled.Description;
        description.PixelFormat = GpuFormat.R32Uint;
        description.GuestFormat = GuestPixelFormat.Bits32UInt;
        return new ImageRequest(
            description, sampled.View with { Format = GpuFormat.R32Uint, Usage = GpuImageUsage.ColorAttachmentBit }, ImageRole.ColorTarget);
    }
}
