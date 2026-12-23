// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Fast clears through a colour target's tile mask (MetalImageCache.CmaskClears.cs). A mask of zeros is a cleared target:
// binding it clears the texture to the register colour and leaves the mask all ones, which is what Unreal's decal pass
// reads back to find out which of its buffers were drawn to.
public sealed unsafe partial class MetalDccMaterializationTests
{
    [Fact]
    public void Cmask_ZeroMaskClearsTheTargetToTheRegisterColourAndMarksEveryTileDrawn()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0x00);

        var target = LookupCmask(rig);

        Assert.Equal(1, rig.Owner.Clears);
        Assert.Equal((0.25f, 0.5f, 0.75f, 1f),
            (rig.Owner.LastClear.Float32_0, rig.Owner.LastClear.Float32_1, rig.Owner.LastClear.Float32_2, rig.Owner.LastClear.Float32_3));
        Assert.Equal([(byte)0xFF], rig.ReadMetadata().Distinct());
        Assert.True(rig.Cache.GetImage(target).IsGpuModified);
        Assert.Equal(1, rig.Cache.TakeCmaskClears());

        // The draws that follow find their target drawn, and a later clear by the guest counts again.
        rig.Cache.MarkGpuWritten(target);
        LookupCmask(rig);
        Assert.Equal(1, rig.Owner.Clears);
        rig.FillMetadata(0x00);
        LookupCmask(rig);
        Assert.Equal(2, rig.Owner.Clears);
        Assert.Equal(2, rig.Owner.Fills);
    }

    // A tile mask with one tile drawn is not a cleared target: the texture holds that tile.
    [Theory]
    [InlineData(0)]
    [InlineData(1500)]
    [InlineData((int)SliceSize - 1)]
    public void Cmask_AMaskWithOneDrawnTileIsLeftAlone(int drawn)
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0x00);
        rig.Backing.TryWriteBacking(MetadataAddress + (ulong)drawn, [0x0F]);

        LookupCmask(rig);

        Assert.Equal(0, rig.Owner.Clears);
        Assert.Equal(0, rig.Owner.Fills);
        Assert.Equal(0x0F, rig.ReadMetadata()[drawn]);
    }

    // The digging game's frame: a compute shader zeroes the mask, the host runs that fill itself, and the decals are drawn
    // while it is still in flight. The mask the target leaves is in flight too, and the next draw must not clear again.
    [Fact]
    public void Cmask_AFillInFlightClearsOnceAFrame()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0xFF);
        rig.Owner.Filled = (address, size, value) => FillInFlight(rig, address, size, value);
        LookupCmask(rig);
        Assert.True(rig.Cache.OverlapsDccMetadata(MetadataAddress, SliceSize));
        rig.Owner.Pending = true;

        for (var frame = 1; frame <= 3; frame++)
        {
            FillInFlight(rig, MetadataAddress, SliceSize, 0);

            for (var draw = 0; draw < 3; draw++)
            {
                rig.Cache.MarkGpuWritten(LookupCmask(rig));
                Assert.Equal((frame, frame), (rig.Owner.Clears, rig.Owner.Fills));
            }
        }

        Assert.Equal(0, rig.Cache.TakeCmaskUnsettled());
        Assert.Equal(0, rig.Cache.TakeCmaskClearsDropped());
    }

    // Unrecognised work writes the mask while the target binds: nothing is assumed about it. Once it has landed as a
    // clear, that clear is due when nothing was drawn since, and is only consumed when something was.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Cmask_AMaskOfUnknownContentWaitsForItsBytes(bool drawnMeanwhile)
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0xFF);
        LookupCmask(rig);
        rig.FillMetadata(0x00);
        rig.Owner.Pending = true;

        var target = LookupCmask(rig);
        Assert.Equal((0, 0), (rig.Owner.Clears, rig.Owner.Fills));
        Assert.Equal(1, rig.Cache.TakeCmaskUnsettled());
        if (drawnMeanwhile)
        {
            rig.Cache.MarkGpuWritten(target);
        }

        rig.Owner.Pending = false;
        LookupCmask(rig);

        Assert.Equal((drawnMeanwhile ? 0 : 1, 1), (rig.Owner.Clears, rig.Owner.Fills));
        Assert.Equal(drawnMeanwhile ? 1 : 0, rig.Cache.TakeCmaskClearsDropped());
        Assert.Equal([(byte)0xFF], rig.ReadMetadata().Distinct());
    }

    // A mask the guest writes over after a target consumed it is unknown again, not drawn.
    [Fact]
    public void Cmask_AStoreOverAConsumedMaskIsReadAgain()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.Owner.Filled = (address, size, value) => FillInFlight(rig, address, size, value);
        rig.FillMetadata(0x00);
        rig.Cache.MarkGpuWritten(LookupCmask(rig));
        Assert.Equal(1, rig.Owner.Clears);

        // A dispatch the host does not know as a fill.
        rig.Owner.Pending = true;
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);
        LookupCmask(rig);
        Assert.Equal(1, rig.Cache.TakeCmaskUnsettled());
        rig.Owner.Pending = false;
        LookupCmask(rig);

        Assert.Equal(2, rig.Owner.Clears);
    }

    // A mask no target has named before: what wrote it went unrecorded, so the first lookup waits for the GPU, once. A
    // wait that ends early leaves the mask unknown.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Cmask_TheFirstLookupOfAMaskWaitsForTheWorkThatWritesIt(bool lands)
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0x00);
        rig.Owner.Pending = true;
        rig.Owner.Waited = () => rig.Owner.Pending = !lands;

        LookupCmask(rig);

        Assert.Equal((1, lands ? 1 : 0), (rig.Owner.Waits, rig.Owner.Clears));
        Assert.Equal(1, rig.Cache.TakeCmaskWaits());
        rig.Owner.Pending = true;
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);
        LookupCmask(rig);
        Assert.Equal(1, rig.Owner.Waits);
        Assert.Equal(lands ? 1 : 2, rig.Cache.TakeCmaskUnsettled());
    }

    // One fill zeroes the masks of three layers, which bind one by one while it is in flight. Marking the first drawn
    // leaves the fill known for the others, and its clear is no draw to them.
    [Fact]
    public void Cmask_AFillOverSeveralLayersClearsEachOfThem()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.Backing.TryWriteBacking(MetadataAddress, Enumerable.Repeat((byte)0xFF, 3 * (int)SliceSize).ToArray());
        for (var layer = 0u; layer < 3; layer++) LookupCmaskLayer(rig, layer);
        rig.Owner.Filled = (address, size, value) => FillInFlight(rig, address, size, value);
        rig.Owner.Pending = true;
        rig.Owner.ClearRanges.Clear();
        FillInFlight(rig, MetadataAddress, 3 * SliceSize, 0);
        rig.Owner.Fills = 0;

        for (var pass = 0; pass < 2; pass++)
        {
            for (var layer = 0u; layer < 3; layer++) LookupCmaskLayer(rig, layer);
        }

        Assert.Equal([0u, 1u, 2u], rig.Owner.ClearRanges.Select(range => range.BaseLayer));
        Assert.Equal(3, rig.Owner.Fills);
        Assert.Equal(0, rig.Cache.TakeCmaskUnsettled());
    }

    // Two layers wait for unknown work. The clear of one does not date the other.
    [Fact]
    public void Cmask_AWaitingLayerIsDatedByItsOwnDraws()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.Backing.TryWriteBacking(MetadataAddress, Enumerable.Repeat((byte)0xFF, 3 * (int)SliceSize).ToArray());
        for (var layer = 0u; layer < 3; layer++) LookupCmaskLayer(rig, layer);
        rig.Backing.TryWriteBacking(MetadataAddress, new byte[3 * SliceSize]);
        rig.Owner.Pending = true;
        for (var layer = 0u; layer < 3; layer++) LookupCmaskLayer(rig, layer);
        Assert.Empty(rig.Owner.ClearRanges);

        rig.Owner.Pending = false;
        for (var layer = 0u; layer < 3; layer++) LookupCmaskLayer(rig, layer);

        Assert.Equal([0u, 1u, 2u], rig.Owner.ClearRanges.Select(range => range.BaseLayer));
        Assert.Equal(0, rig.Cache.TakeCmaskClearsDropped());
    }

    // A fill the host stored itself has no GPU store of its own to come: the next one is somebody else's.
    [Fact]
    public void Cmask_AStoreAfterAHostFillIsNotTakenForIt()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0xFF);
        LookupCmask(rig);
        rig.Cache.RecordDccFill(MetadataAddress, SliceSize, 0);
        rig.FillMetadata(0x00);
        rig.Cache.InvalidateMemory(MetadataAddress, SliceSize);
        rig.Cache.NoteDccFillWritten(MetadataAddress, SliceSize);

        rig.Owner.Pending = true;
        rig.Cache.InvalidateMemoryFromGpu(MetadataAddress, SliceSize);

        Assert.Null(rig.Cache.RecordedDccFillForTest(MetadataAddress, SliceSize));
        LookupCmask(rig);
        Assert.Equal(0, rig.Owner.Clears);
        Assert.Equal(1, rig.Cache.TakeCmaskUnsettled());
    }

    // The mask stays out of the image: a texture request for the surface does not name it, and the metadata of an image
    // decides how it is bound, transferred and released.
    [Fact]
    public void Cmask_IsNotPartOfTheImage()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0x00);
        var request = CmaskRequest(rig);

        var target = rig.Cache.FindImage(ref request);

        Assert.Equal(MetadataKind.Cmask, request.Description.Metadata.Kind);
        Assert.Equal(MetadataKind.None, rig.Cache.GetImage(target).Description.Metadata.Kind);
        var plain = PlainRequest(rig, ImageRole.Texture);
        Assert.Equal(target, rig.Cache.FindImage(ref plain));
        Assert.Equal(1, rig.Owner.Clears);
    }

    [Fact]
    public void Cmask_SwitchedOffLeavesTargetAndMaskAlone()
    {
        if (!RequireDevice()) return;
        using var rig = CmaskRig();
        rig.FillMetadata(0x00);
        rig.Cache.CmaskClears = false;
        LookupCmask(rig);

        Assert.Equal((0, 0), (rig.Owner.Clears, rig.Owner.Fills));
        Assert.Equal([(byte)0], rig.ReadMetadata().Distinct());
    }

    // What the host does for a fill it records as GPU work.
    private static void FillInFlight(Rig rig, ulong address, ulong size, uint value)
    {
        rig.Cache.InvalidateMemoryFromGpu(address, size);
        rig.Cache.NoteFillRecorded(address, size, value);
    }

    // A target of three layers, one bound at a time.
    private static void LookupCmaskLayer(Rig rig, uint layer)
    {
        var request = CmaskRequest(rig);
        var description = request.Description;
        description.Data = new GuestSpan(ImageAddress, 3 * 4 * 4 * 4);
        description.Resources = new SubresourceCount(1, 3);
        description.Metadata.Range = new GuestSpan(MetadataAddress, 3 * SliceSize);
        var view = request.View with { BaseLayer = layer, LayerCount = 1 };
        var layered = new ImageRequest(description, view, ImageRole.ColorTarget);
        rig.Cache.FindImage(ref layered);
    }

    private static Rig CmaskRig()
    {
        var rig = new Rig(Device.Value);
        rig.Owner.Filled = (address, size, value) =>
            rig.Backing.TryWriteBacking(address, Enumerable.Repeat((byte)value, (int)size).ToArray());
        return rig;
    }

    private static ResourceSlotIdentifier LookupCmask(Rig rig)
    {
        var request = CmaskRequest(rig);
        return rig.Cache.FindImage(ref request);
    }

    private static ImageRequest CmaskRequest(Rig rig)
    {
        var request = rig.Request(ImageRole.ColorTarget);
        var description = request.Description;
        description.Metadata = new MetadataDescription
        {
            Kind = MetadataKind.Cmask,
            Range = new GuestSpan(MetadataAddress, SliceSize),
            NativeColorClear = true,
            PackedColorClearSupported = true,
            PackedColorClear = new GpuClearColor { Float32_0 = 0.25f, Float32_1 = 0.5f, Float32_2 = 0.75f, Float32_3 = 1f },
        };
        return new ImageRequest(description, request.View, ImageRole.ColorTarget);
    }
}
