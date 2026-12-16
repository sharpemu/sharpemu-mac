// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A fast clear stands for the surface as it was when the host wrote its keys (upstream 3b5896ee4, GuestImageCache.Metadata
// MaterializeDccClear "late"). When the GPU writes the surface after a host fill of its keys through a binding that does not
// read the metadata (a G-buffer prepass whose target has DCC off, a storage store), the next lookup that reads the keys comes
// late: applying the clear then would erase that pass. The keys are consumed without the clear.
public sealed unsafe partial class MetalDccMaterializationTests
{
    [Fact]
    public void Cache2_LateLookupAfterHostFillDoesNotClearOverLaterGpuWrites()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Lookup(ImageRole.ColorTarget);

        // The host fills the keys with a clear code.
        rig.FillMetadata(0x00);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);
        // The GPU then writes the surface through a binding without the metadata.
        var plain = PlainRequest(rig, ImageRole.ColorTarget);
        var target = rig.Cache.FindImage(ref plain);
        rig.Cache.MarkGpuWritten(target);

        // The sample that reads the keys comes late: no clear over the pass, and the keys are consumed.
        rig.Lookup();
        rig.Lookup();

        Assert.Equal(0, rig.Owner.Clears);
        Assert.Equal(1, rig.Cache.TakeDccLateClearsSkipped());
    }

    // Control: without a GPU write after the fill the clear applies once, and a later write does not make it late.
    [Fact]
    public void Cache2_HostFillClearsWhenNothingWroteTheSurfaceSince()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var target = rig.Lookup(ImageRole.ColorTarget);
        rig.Cache.MarkGpuWritten(target);

        rig.FillMetadata(0x00);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);
        rig.Lookup();
        Assert.Equal(1, rig.Owner.Clears);

        // The consumed fill is no longer a reason to skip: a new fill after a later write clears again.
        rig.Cache.MarkGpuWritten(target);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);
        rig.Lookup();

        Assert.Equal(2, rig.Owner.Clears);
        Assert.Equal(0, rig.Cache.TakeDccLateClearsSkipped());
    }

    // A CPU write over the keys makes them the CPU's: the clear they hold is current at the next lookup, whatever the GPU
    // wrote between the host fill and that write.
    [Fact]
    public void Cache2_CpuRewriteOfFilledKeysEndsTheLateRule()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Lookup(ImageRole.ColorTarget);
        rig.FillMetadata(0x00);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);
        var plain = PlainRequest(rig, ImageRole.ColorTarget);
        rig.Cache.MarkGpuWritten(rig.Cache.FindImage(ref plain));

        ((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(MetadataAddress, 8);
        rig.Lookup();

        Assert.Equal(1, rig.Owner.Clears);
        Assert.Equal(0, rig.Cache.TakeDccLateClearsSkipped());
    }

    // A storage binding through an integer view of an RGBA8 DCC surface decodes the clear code as the surface's texel
    // (upstream 8ebfb64fc, ImageRequest.ColorMetadataFormat): code 0x40 is (0, 0, 0, 1) in RGBA8, not 1 in R32Uint.
    [Fact]
    public void Cache2_StorageViewDecodesTheDccClearInTheSurfaceFormat()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Lookup(ImageRole.ColorTarget);
        rig.FillMetadata(0x40);
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);

        var texture = rig.Request(ImageRole.Texture);
        var storage = new ImageRequest(texture.Description, texture.View with
        {
            Format = SharpEmu.Libs.Gpu.Abstractions.GpuFormat.R32Uint,
            Usage = SharpEmu.Libs.Gpu.Abstractions.GpuImageUsage.StorageBit,
        }, ImageRole.StorageImage);
        rig.Cache.FindImage(ref storage);

        Assert.Equal(1, rig.Owner.Clears);
        Assert.Equal(0f, rig.Owner.LastClear.Float32_0);
        Assert.Equal(0f, rig.Owner.LastClear.Float32_1);
        Assert.Equal(0f, rig.Owner.LastClear.Float32_2);
        Assert.Equal(1f, rig.Owner.LastClear.Float32_3);
    }

    // The sampled path (MaterializeSampledDccClear: a render-target surface whose T# names DCC keys without a metadata
    // range) follows the same late rule: a host fill of the keys, then a GPU write of the layer, then the sample.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Cache2_SampledDccClearIsLateAfterAGpuWriteSinceTheHostFill(bool writtenSince)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = SampledDccRequest();
        var image = rig.Cache.FindImage(ref request);
        rig.Cache.AcquireTextureView(image, in request);
        Assert.Equal(0, rig.Owner.Clears);

        rig.FillMetadata(0x00);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);
        if (writtenSince)
        {
            rig.Cache.MarkGpuWritten(image);
        }

        request = SampledDccRequest();
        rig.Cache.AcquireTextureView(rig.Cache.FindImage(ref request), in request);

        Assert.Equal(writtenSince ? 0 : 1, rig.Owner.Clears);
        Assert.Equal(writtenSince ? 1 : 0, rig.Cache.TakeDccLateClearsSkipped());
        Assert.Equal(writtenSince ? 0 : 1, rig.Cache.TakeSampledDccClears());
    }

    // A 4x4 RGBA8 render-target surface (one 64 KiB tile) whose DCC keys are one 4 KiB slice at MetadataAddress.
    private static ImageRequest SampledDccRequest()
    {
        const ulong address = GuestBase + 0x100000;
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, 0x10000);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(4, 4, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = 128;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.RenderTarget;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = 0x10000, Pitch = 128, Height = 128 };
        description.Metadata.Kind = MetadataKind.Dcc;
        description.Metadata.Range = new GuestSpan(MetadataAddress, 0);
        description.Metadata.DccAlphaMsb = true;
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = GpuImageUsage.SampledBit,
        };
        return new ImageRequest(description, view, ImageRole.Texture);
    }

    private static ImageRequest PlainRequest(Rig rig, ImageRole role)
    {
        var request = rig.Request(role);
        var description = request.Description;
        description.Metadata = default;
        return new ImageRequest(description, request.View, role);
    }
}
