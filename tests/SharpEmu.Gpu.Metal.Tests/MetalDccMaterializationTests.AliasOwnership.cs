// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A DCC fast-cleared target over memory another target of the same frame drew into, the
// way Demon's Souls' 4K HUD layer shares its bytes with the 1440p scene's transients. The
// clear is the layer's newest write: the alias hands its bytes over to guest memory, and
// nothing it drew is reloaded over the cleared texture when the layer binds.
public sealed unsafe partial class MetalDccMaterializationTests
{
    // A 64x64 linear RGBA8 layer, and an alias over its last 32 rows.
    private const uint LayerSide = 64;
    private const ulong LayerSize = LayerSide * LayerSide * 4;
    private const ulong TailAliasOffset = LayerSize / 2;
    private const ulong TailAliasSize = LayerSize / 2;

    private static ImageRequest LayerRequest(Rig rig, ulong offset, uint rows, bool dcc, uint width = LayerSide)
    {
        var request = rig.Request(ImageRole.ColorTarget);
        var description = request.Description;
        var size = (ulong)LayerSide * rows * 4;
        description.Data = new GuestSpan(ImageAddress + offset, size);
        description.Extent = new GpuExtent3D(width, rows, 1);
        description.Pitch = LayerSide;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = LayerSide, Height = rows };
        if (!dcc)
        {
            description.Metadata = default;
        }

        return new ImageRequest(description, request.View, ImageRole.ColorTarget);
    }

    // The clear replaces every texel of the layer, so what the alias drew there has no reader left and is not written back
    // first (MetalImageCache.ReplacedRuns.cs); without that rule it goes out ahead of the clear. Its next use reloads the
    // clear from guest memory either way.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADccClearTakesTheImageFromAnAliasDrawnBeforeIt(bool replacedRuns)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = replacedRuns;
        var layerRequest = LayerRequest(rig, 0, LayerSide, dcc: true);
        var layer = rig.Cache.FindImage(ref layerRequest);
        rig.Cache.AcquireColorTargetView(layer, in layerRequest);
        var image = rig.Cache.GetImage(layer);
        var (alias, drawn) = Draw(rig, LayerRequest(rig, TailAliasOffset, LayerSide / 2, dcc: false), 0x77);
        Assert.NotSame(image, alias);
        var writebacks = rig.Cache.Counters.Writebacks;
        var before = ReadGuest(rig, TailAliasOffset, TailAliasSize);

        // The guest fast-clears the layer; its next lookup applies the clear.
        rig.FillMetadata(0x00);
        var lookup = LayerRequest(rig, 0, LayerSide, dcc: true);
        Assert.Equal(layer, rig.Cache.FindImage(ref lookup));
        Assert.Equal(1, rig.Owner.Clears);
        StoreClear(rig, image, 0, LayerSize);
        Assert.False(alias.IsGpuModified);
        Assert.True(alias.IsCpuDirty);
        var uploads = rig.Cache.Counters.Uploads;

        rig.Cache.AcquireColorTargetView(layer, in layerRequest);
        NextBuffer(rig);

        Assert.Equal(uploads, rig.Cache.Counters.Uploads);
        Assert.False(image.IsCpuDirty);
        Assert.True(image.IsGpuModified);
        Assert.Equal(writebacks + (replacedRuns ? 0 : 1), rig.Cache.Counters.Writebacks);
        Assert.Equal(replacedRuns ? before : drawn, ReadGuest(rig, TailAliasOffset, TailAliasSize));
        Assert.Equal(Cleared(LayerSize), FlushAndRead(rig, 0, LayerSize));
    }

    // The same clear inside a larger target: that one keeps the rows outside the layer, and reads the clear inside it. A
    // layer 48 texels wide has rows of 64: the clear is of whole blocks, so the unused end of its rows is replaced too.
    [Theory]
    [InlineData(true, LayerSide)]
    [InlineData(false, LayerSide)]
    [InlineData(true, 48u)]
    [InlineData(false, 48u)]
    public void ADccClearInsideALargerTargetLeavesItTheRest(bool replacedRuns, uint width)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = replacedRuns;
        const ulong offset = LayerSize / 2, largeSize = 2 * LayerSize, row = LayerSide * 4;
        var layerRequest = LayerRequest(rig, offset, LayerSide, dcc: true, width);
        var layer = rig.Cache.FindImage(ref layerRequest);
        rig.Cache.AcquireColorTargetView(layer, in layerRequest);
        var (large, drawn) = Draw(rig, LayerRequest(rig, 0, 2 * LayerSide, dcc: false), 0x31);
        var writebacks = rig.Cache.Counters.Writebacks;

        rig.FillMetadata(0x00);
        var lookup = LayerRequest(rig, offset, LayerSide, dcc: true, width);
        Assert.Equal(layer, rig.Cache.FindImage(ref lookup));
        Assert.Equal(1, rig.Owner.Clears);
        Assert.Equal(replacedRuns, rig.Cache.Counters.Writebacks == writebacks);
        StoreClear(rig, rig.Cache.GetImage(layer), 0, LayerSize);
        NextBuffer(rig);

        var expected = (byte[])drawn.Clone();
        Cleared(LayerSize).CopyTo(expected, (int)offset);
        var largeRequest = LayerRequest(rig, 0, 2 * LayerSide, dcc: false);
        Assert.Same(large, rig.Cache.GetImage(rig.Cache.FindImage(ref largeRequest)));
        rig.Cache.AcquireColorTargetView(rig.Cache.FindImage(ref largeRequest), in largeRequest);
        NextBuffer(rig);
        var guest = FlushAndRead(rig, 0, largeSize);
        for (var unused = offset + (width * 4); unused < offset + LayerSize; unused += row)
        {
            // No surface has a texel there.
            guest.AsSpan((int)unused, (int)(row - (width * 4))).CopyTo(expected.AsSpan((int)unused));
        }

        Assert.Equal(expected, guest);
    }

    // A clear of some planes replaces those alone: what an older target drew over the others is the volume's from here,
    // and has to reach it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADccClearOfSomePlanesTakesTheOthersFromAnAlias(bool replacedRuns)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = replacedRuns;
        const ulong planeBytes = LayerSide * 4 * 4;
        FillVolumeMetadata(rig, [0x55, 0x55, 0x55, 0x55]);
        var volumeRequest = WideVolumeRequest();
        var volumeIdentifier = rig.Cache.FindImage(ref volumeRequest);
        rig.Cache.AcquireTextureView(volumeIdentifier, in volumeRequest);

        // Planes 1 to 3 of the volume and a plane's worth of bytes after it.
        var (_, drawn) = Draw(rig, LayerRequest(rig, planeBytes, 4 * 4, dcc: false), 0x59);

        FillVolumeMetadata(rig, [0x00, 0x00, 0x55, 0x55]);
        volumeRequest = WideVolumeRequest();
        Assert.Equal(volumeIdentifier, rig.Cache.FindImage(ref volumeRequest));
        Assert.Equal(1, rig.Owner.Clears);
        StoreClear(rig, rig.Cache.GetImage(volumeIdentifier), 0, 2 * planeBytes);
        NextBuffer(rig);

        var expected = new byte[5 * planeBytes];
        drawn.CopyTo(expected, (int)planeBytes);
        Cleared(2 * planeBytes).CopyTo(expected, 0);
        Assert.Equal(expected, FlushAndRead(rig, 0, 5 * planeBytes));
    }

    // The suite's volume with rows of the 256 bytes a linear surface's rows are aligned to.
    private static ImageRequest WideVolumeRequest()
    {
        var request = VolumeRequest();
        var description = request.Description;
        const ulong size = LayerSide * 4 * 4 * VolumePlanes;
        description.Data = new GuestSpan(ImageAddress, size);
        description.Extent = new GpuExtent3D(LayerSide, 4, VolumePlanes);
        description.Pitch = LayerSide;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = LayerSide, Height = 4 };
        return new ImageRequest(description, request.View, request.Role);
    }

    // The suite's host records clears without making them: this puts the texels one leaves into the bytes [start, end).
    private static void StoreClear(Rig rig, MetalCachedImage image, ulong start, ulong end) =>
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
            rig.Harness, image.Description, new SubresourceRange(0, 1, 0, image.Description.TransferLayers),
            new MetalGuestRange(rig.Harness.Buffer(Cleared(end - start)), 0, end - start, 0), default, image.Texture,
            start, end - start));

    private static byte[] Cleared(ulong size) => Enumerable.Repeat((byte)0xC1, (int)size).ToArray();

    private static void NextBuffer(Rig rig)
    {
        rig.Harness.Submit();
        rig.Harness.Begin();
    }

    // Binds the image as a colour target and fills it with a pattern, as a pass over all of it would.
    private static (MetalCachedImage Image, byte[] Drawn) Draw(Rig rig, ImageRequest request, byte seed)
    {
        var identifier = rig.Cache.FindImage(ref request);
        rig.Cache.AcquireColorTargetView(identifier, in request);
        var image = rig.Cache.GetImage(identifier);
        var size = image.Description.Data.Size;
        var drawn = MetalTileOracle.Pattern((int)size, seed);
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
            rig.Harness, image.Description, new SubresourceRange(0, 1, 0, 1),
            new MetalGuestRange(rig.Harness.Buffer(drawn), 0, size, 0), default, image.Texture, 0, size));
        NextBuffer(rig);
        Assert.True(image.IsGpuModified);
        return (image, drawn);
    }

    private static byte[] ReadGuest(Rig rig, ulong offset, ulong size)
    {
        var bytes = new byte[size];
        Assert.True(rig.Backing.TryReadBacking(ImageAddress + offset, bytes));
        return bytes;
    }

    private static byte[] FlushAndRead(Rig rig, ulong offset, ulong size)
    {
        rig.Cache.FlushGpuWrites(ImageAddress + offset, size, MetalWritebackCause.HostRead);
        NextBuffer(rig);
        return ReadGuest(rig, offset, size);
    }
}
