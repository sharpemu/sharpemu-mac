// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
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

    // The ones of a float surface seen through an integer view are other bits than those its own view reads. Each view finds its
    // own, however often they take turns, while nothing is drawn; what is drawn stays. By every way a repeat is settled: the
    // standing claim, the marker of a settled run (after the second look), and the full path; and the surface whose keys a
    // sampled lookup finds.
    [Theory]
    [InlineData(true, true, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, false)]
    [InlineData(true, true, true)]
    public void AViewOfTheOtherClassFindsItsOwnOnes(bool claimFirst, bool runMarkers, bool sampled)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DccClaimFirst = claimFirst;
        rig.Cache.DccRunMarkers = runMarkers;
        if (sampled)
        {
            // Its first lookup as a target tells the cache whose keys these are.
            Look(GpuFormat.R32Sfloat);
        }

        rig.FillMetadata(0xC0);
        var clears = 0;
        ResourceSlotIdentifier image = default;
        foreach (var (format, ones) in new[]
        {
            (GpuFormat.R32Uint, 0xFFFFFFFFu), (GpuFormat.R32Sfloat, 0x3F800000u), (GpuFormat.R32Uint, 0xFFFFFFFFu), (GpuFormat.R32Sfloat, 0x3F800000u),
        })
        {
            clears++;
            for (var look = 0; look < 4; look++)
            {
                image = Look(format);
                Assert.Equal((clears, ones), (rig.Owner.Clears, rig.Owner.LastClear.Uint32_0));
            }
        }

        rig.Cache.MarkGpuWritten(image);
        for (var look = 0; look < 4; look++) Look(GpuFormat.R32Uint);
        Assert.Equal(clears, rig.Owner.Clears);

        ResourceSlotIdentifier Look(GpuFormat format)
        {
            var request = sampled ? SampledDccRequest() : rig.Request(ImageRole.Texture);
            var description = request.Description;
            description.PixelFormat = GpuFormat.R32Sfloat;
            description.GuestFormat = GuestPixelFormat.Bits32Float;
            request = new ImageRequest(description, request.View with { Format = format }, ImageRole.Texture);
            var found = rig.Cache.FindImage(ref request);
            rig.Cache.AcquireTextureView(found, in request);
            return found;
        }
    }

    // Zero is zero in both.
    [Fact]
    public void AViewOfTheOtherClassTakesAClearToZeroAsItIs()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.FillMetadata(0x00);
        foreach (var format in new[] { GpuFormat.R32Uint, GpuFormat.R32Sfloat, GpuFormat.R32Uint })
        {
            var request = rig.Request(ImageRole.Texture);
            var description = request.Description;
            description.PixelFormat = GpuFormat.R32Sfloat;
            description.GuestFormat = GuestPixelFormat.Bits32Float;
            request = new ImageRequest(description, request.View with { Format = format }, ImageRole.Texture);
            rig.Cache.FindImage(ref request);
        }

        Assert.Equal(1, rig.Owner.Clears);
    }

    // A pass that begins on a surface loads what a lookup of it would have cleared it to: a format of one or two channels keeps
    // the alpha of the key in its last one.
    [Theory]
    [InlineData(GpuFormat.R8G8Unorm, (byte)0x40, 0f, 1f)]
    [InlineData(GpuFormat.R8G8Unorm, (byte)0x80, 1f, 0f)]
    [InlineData(GpuFormat.R16G16SNorm, (byte)0x40, 0f, 1f)]
    [InlineData(GpuFormat.R32Sfloat, (byte)0x40, 1f, 0f)]
    public void ATargetLoadsTheColourALookupClearsTo(GpuFormat format, byte key, float first, float second)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = IntegerTargetRequest();
        request = new ImageRequest(request.Description with { PixelFormat = format }, request.View with { Format = format }, ImageRole.ColorTarget);
        rig.Cache.TryAbsorbDccFill(MetadataAddress, SliceSize, key * 0x01010101u);
        rig.Cache.AcquireColorTargetView(rig.Cache.FindImage(ref request), in request);
        var resolution = new ColorTargetResolution(
            request, request.Description.Data.Address, request.Description.Data.Size, new GpuExtent2D(4, 4), 0, 0, 1, default,
            true, PackedClearValue.SupportsDccFixedColor(format), default);

        Assert.True(rig.Cache.TryConsumeDccAttachmentClear(in request, in resolution, out var clear));

        Assert.Equal(first, clear.Float32_0);
        if (format != GpuFormat.R32Sfloat) Assert.Equal(second, clear.Float32_1);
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
