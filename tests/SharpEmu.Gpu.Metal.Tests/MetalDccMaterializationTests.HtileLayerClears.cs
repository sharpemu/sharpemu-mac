// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The clear state of a depth array's HTILE, slice by slice, whatever address and size a fill, a store or a bind names it by
// (MetalImageCache.HtileClears.cs; upstream 041ecb6c2, 51a4401e9 and 84f5fb3df).
public sealed unsafe partial class MetalDccMaterializationTests
{
    private const ulong HtileSliceBytes = 0x1000;
    private const uint HtileArrayLayers = 4;

    // An array bound once, with every clear of that bind taken and its clear value noted.
    private static ResourceSlotIdentifier BoundArray(Rig rig, out ImageRequest depth, bool stencil = false)
    {
        depth = HtileDepth(HtileArrayLayers, stencil);
        var depthId = rig.Cache.FindImage(ref depth);
        rig.Cache.AcquireDepthTargetView(depthId, in depth);
        rig.Cache.ConsumeHtileClears(SampledHtileAddress, 0, HtileArrayLayers, stencil: true);
        rig.Cache.NoteDepthClearValue(SampledHtileAddress, 0.25f);
        rig.Owner.DepthClears.Clear();
        return depthId;
    }

    // One layer of the array as a surface with addresses of its own.
    private static ImageRequest HtileLayer(in ImageRequest array, uint layer)
    {
        var request = HtileDepth(1);
        var layerBytes = array.Description.Data.Size / HtileArrayLayers;
        request.Description.Data = new GuestSpan(array.Description.Data.Address + (layer * layerBytes), layerBytes);
        request.Description.Metadata.Range = new GuestSpan(SampledHtileAddress + (layer * HtileSliceBytes), HtileSliceBytes);
        return request;
    }

    private static uint ClearedSlices(Rig rig)
    {
        var mask = 0u;
        for (var slice = 0u; slice < HtileArrayLayers; slice++)
        {
            mask |= rig.Cache.CountPendingHtileClears(SampledHtileAddress, slice, 1).Depth << (int)slice;
        }

        return mask;
    }

    [Theory]
    [InlineData(0ul, 1ul, 0b0001u)]
    [InlineData(2ul, 1ul, 0b0100u)]
    [InlineData(1ul, 2ul, 0b0110u)]
    [InlineData(0ul, 4ul, 0b1111u)]
    [InlineData(3ul, 9ul, 0b1000u)]
    public void AnHtileFillMarksTheSlicesItCovers(ulong first, ulong count, uint expected)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        BoundArray(rig, out _);
        rig.Cache.NoteHtileFill(SampledHtileAddress + (first * HtileSliceBytes), count * HtileSliceBytes, 0);
        Assert.Equal(expected, ClearedSlices(rig));

        // Words of data over slice 1 end its mark alone.
        rig.Cache.NoteHtileFill(SampledHtileAddress + HtileSliceBytes, HtileSliceBytes, 0xFFFFFFFF);
        Assert.Equal(expected & ~0b0010u, ClearedSlices(rig));
    }

    // The image goes, its HTile words stay: the next image over them starts from what was rendered and filled, before or after it went.
    [Fact]
    public void AnImageMadeAgainFindsTheClearStateOfItsWords()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DropForTest(BoundArray(rig, out var depth));
        rig.Cache.NoteHtileFill(SampledHtileAddress + HtileSliceBytes, HtileSliceBytes, 0);

        // One layer by its own address first: rendered already, and the pass over the filled one takes its clear.
        foreach (var layer in new[] { 2u, 1u })
        {
            var own = HtileLayer(in depth, layer);
            rig.Cache.AcquireDepthTargetView(rig.Cache.FindImage(ref own), in own);
            var address = own.Description.Metadata.Range.Address;
            Assert.Equal(layer == 1 ? (1u, 1u) : (0u, 0u), rig.Cache.CountPendingHtileClears(address, 0, 1));
            rig.Cache.ConsumeHtileClears(address, 0, 1, stencil: true);
        }

        rig.Cache.NoteHtileFill(SampledHtileAddress + (3 * HtileSliceBytes), HtileSliceBytes, 0);
        var again = HtileDepth(HtileArrayLayers);
        rig.Cache.AcquireDepthTargetView(rig.Cache.FindImage(ref again), in again);
        Assert.Equal(0b1000u, ClearedSlices(rig));
    }

    // Unmapped memory has no words: the surface placed there next starts as a fresh one, cleared.
    [Fact]
    public void AnImageOverUnmappedWordsStartsFresh()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.DropForTest(BoundArray(rig, out _));
        ((IGuestImageStore)rig.Cache).Unregister(SampledHtileAddress, HtileArrayLayers * HtileSliceBytes);
        var again = HtileDepth(HtileArrayLayers);
        rig.Cache.AcquireDepthTargetView(rig.Cache.FindImage(ref again), in again);
        Assert.Equal(0b1111u, ClearedSlices(rig));
    }

    // Part of a slice says nothing about its layer, and a run of slices only what it covers whole.
    [Fact]
    public void AnHtileFillOfPartOfASliceMarksNoLayer()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        BoundArray(rig, out _);
        rig.Cache.NoteHtileFill(SampledHtileAddress, HtileSliceBytes - 4, 0);
        rig.Cache.NoteHtileFill(SampledHtileAddress + HtileSliceBytes + 4, HtileSliceBytes, 0);
        Assert.Equal(0u, ClearedSlices(rig));
        rig.Cache.NoteHtileFill(SampledHtileAddress + 4, 2 * HtileSliceBytes, 0);
        Assert.Equal(0b0010u, ClearedSlices(rig));
    }

    // The last bind had one slice, so the fill of that slice is one of a whole surface; it still clears one layer.
    [Fact]
    public void AClearOfTheSurfaceAsLastBoundMarksItsOwnSlices()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depthId = BoundArray(rig, out var depth);
        var first = HtileLayer(in depth, 0);
        Assert.Equal(depthId, rig.Cache.FindImage(ref first));
        rig.Cache.AcquireDepthTargetView(depthId, in first);
        Assert.True(rig.Cache.CoversMetadata(SampledHtileAddress, HtileSliceBytes));
        Assert.True(rig.Cache.ClearMetadata(SampledHtileAddress, 0, HtileSliceBytes));
        Assert.Equal(0b0001u, ClearedSlices(rig));
        // And a fill of the array's whole HTile reaches the layers that bind did not name.
        Assert.True(rig.Cache.ClearMetadata(SampledHtileAddress, 0, HtileArrayLayers * HtileSliceBytes));
        Assert.Equal(0b1111u, ClearedSlices(rig));
    }

    [Theory]
    [InlineData(1u, 1u, 0b1101u)]
    [InlineData(0u, 1u, 0b1110u)]
    [InlineData(0u, 4u, 0u)]
    public void AStoreIntoTheHtileEndsTheClearOfTheSlicesItTouches(uint first, uint count, uint expected)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        BoundArray(rig, out _);
        rig.Cache.NoteHtileFill(SampledHtileAddress, HtileArrayLayers * HtileSliceBytes, 0);
        Assert.True(rig.Cache.NoteHtileWritten(SampledHtileAddress + (first * HtileSliceBytes), count * HtileSliceBytes));
        Assert.Equal(expected, ClearedSlices(rig));
    }

    // The words of a layer are the same under the array's address and under its own.
    [Fact]
    public void ALayerNamedByItsOwnHtileAddressSharesTheClearStateOfTheArray()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depthId = BoundArray(rig, out var depth);
        var layer = HtileLayer(in depth, 2);
        Assert.Equal(depthId, rig.Cache.FindImage(ref layer));
        Assert.Equal(2u, layer.PlacedLayer);
        rig.Cache.AcquireDepthTargetView(depthId, in layer);
        var own = layer.Description.Metadata.Range.Address;
        // Rendered already, whatever it is called now.
        Assert.Equal(0u, rig.Cache.CountPendingHtileClears(own, 0, 1).Depth);

        rig.Cache.NoteHtileFill(SampledHtileAddress, HtileArrayLayers * HtileSliceBytes, 0);
        Assert.Equal((1u, 1u), rig.Cache.CountPendingHtileClears(own, 0, 1));
        rig.Cache.ConsumeHtileClears(own, 0, 1, stencil: true);
        Assert.Equal(0b1011u, ClearedSlices(rig));
        rig.Cache.NoteHtileFill(own, HtileSliceBytes, 0);
        Assert.Equal(0b1111u, ClearedSlices(rig));
        rig.Cache.ConsumeHtileClears(SampledHtileAddress, 0, HtileArrayLayers, stencil: true);
        Assert.Equal((0u, 0u), rig.Cache.CountPendingHtileClears(own, 0, 1));
    }

    [Fact]
    public void ASampleOfAnArrayClearsTheFilledLayersOfItsView()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depthId = BoundArray(rig, out var depth);
        rig.Cache.NoteHtileFill(SampledHtileAddress, HtileArrayLayers * HtileSliceBytes, 0);
        var sampled = SampledDepth(depth);
        sampled.View = sampled.View with { BaseLayer = 1, LayerCount = 2 };
        rig.Cache.AcquireTextureView(depthId, in sampled);
        Assert.Empty(rig.Owner.DepthClears);

        sampled.TextureHtileAddress = SampledHtileAddress;
        rig.Cache.AcquireTextureView(depthId, in sampled);
        Assert.Equal([0.25f, 0.25f], rig.Owner.DepthClears.Select(static clear => clear.Depth));
        Assert.Equal([1u, 2u], rig.Owner.DepthClears.Select(static clear => clear.Range.BaseLayer));
        Assert.All(rig.Owner.DepthClears, static clear => Assert.False(clear.ClearStencil));
        Assert.Equal(0b1001u, ClearedSlices(rig));

        rig.Cache.AcquireTextureView(depthId, in sampled);
        Assert.Equal(2, rig.Owner.DepthClears.Count);
        rig.Harness.Submit();
    }

    // A surface registered fresh starts cleared for its next bind, but no fill says so: its texels are what a sample reads.
    [Fact]
    public void ASampleLeavesTheLayersNoFillCleared()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depth = HtileDepth(HtileArrayLayers);
        var depthId = rig.Cache.FindImage(ref depth);
        rig.Cache.AcquireDepthTargetView(depthId, in depth);
        rig.Cache.NoteDepthClearValue(SampledHtileAddress, 0.25f);
        rig.Owner.DepthClears.Clear();
        Assert.Equal(0b1111u, ClearedSlices(rig));
        var sampled = SampledDepth(depth);
        sampled.TextureHtileAddress = SampledHtileAddress;
        rig.Cache.AcquireTextureView(depthId, in sampled);
        Assert.Empty(rig.Owner.DepthClears);
        rig.Harness.Submit();
    }

    // A command-processor write over the words of a filled slice leaves neither its stencil nor its texels for a sample cleared.
    [Fact]
    public void AWriteOverTheWordsEndsWhatTheFillSaid()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depthId = BoundArray(rig, out var depth);
        rig.Cache.NoteHtileFill(SampledHtileAddress, HtileArrayLayers * HtileSliceBytes, 0);
        Assert.Equal((4u, 4u), rig.Cache.CountPendingHtileClears(SampledHtileAddress, 0, HtileArrayLayers));
        rig.Cache.PublishUnderGpuWrite(SampledHtileAddress + HtileSliceBytes, 4);
        rig.Cache.InvalidateMemory(SampledHtileAddress + (3 * HtileSliceBytes) - 4, 4);
        Assert.Equal((4u, 2u), rig.Cache.CountPendingHtileClears(SampledHtileAddress, 0, HtileArrayLayers));

        var sampled = SampledDepth(depth);
        sampled.TextureHtileAddress = SampledHtileAddress;
        rig.Cache.AcquireTextureView(depthId, in sampled);
        Assert.Equal([0u, 3u], rig.Owner.DepthClears.Select(static clear => clear.Range.BaseLayer));
        rig.Harness.Submit();
    }

    // A memoised sampled binding of the array takes the full acquire again after a fill of its HTile.
    [Fact]
    public void AMemoisedSampledArrayMissesOnceItsHtileIsFilled()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depthId = BoundArray(rig, out var depth);
        var sampled = SampledDepth(depth);
        sampled.TextureHtileAddress = SampledHtileAddress;
        var pages = rig.Cache.RequestPageVersions(in sampled);
        Assert.Equal(depthId, rig.Cache.FindImage(ref sampled));
        rig.Cache.AcquireTextureViewForMemo(depthId, in sampled, pages, out _, out var stamp);
        Assert.NotNull(stamp);
        Assert.True(rig.Cache.TryReacquireTextureView(depthId, in sampled, stamp!.Value));
        rig.Cache.NoteHtileFill(SampledHtileAddress + HtileSliceBytes, HtileSliceBytes, 0);
        Assert.False(rig.Cache.TryReacquireTextureView(depthId, in sampled, stamp.Value));
        rig.Harness.Submit();
    }

    // A store into some layers of the array through its HTILE: those are cleared ahead of it, so that the next bind does not
    // clear what it stored.
    [Fact]
    public void AStoreIntoAnArrayTakesTheClearsOfItsLayers()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        BoundArray(rig, out var depth);
        rig.Cache.NoteHtileFill(SampledHtileAddress, HtileArrayLayers * HtileSliceBytes, 0);
        var storage = StoredDepth(SampledHtileAddress);
        storage.Description.Data = depth.Description.Data;
        storage.Description.Resources = depth.Description.Resources;
        storage.Description.MipLayout[0] = depth.Description.MipLayout[0];
        storage.View = storage.View with { Type = GpuImageViewType.Type2DArray, BaseLayer = 1, LayerCount = 2 };
        rig.Cache.AcquireTextureView(rig.Cache.FindImage(ref storage), in storage);
        Assert.Equal([1u, 2u], rig.Owner.DepthClears.Select(static clear => clear.Range.BaseLayer));
        Assert.Equal(0b1001u, ClearedSlices(rig));
        rig.Harness.Submit();
    }

    // The masked clear of a depth and its stencil, and one of the depth alone after it (upstream 84f5fb3df): the second keeps the
    // stencil bits of the words.
    [Theory]
    [InlineData(false, false, 0u)]
    [InlineData(true, false, 1u)]
    [InlineData(false, true, 1u)]
    [InlineData(true, true, 1u)]
    public void AMaskedDepthClearKeepsThePendingStencilClear(bool first, bool second, uint pending)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var depth = HtileDepth(1, stencil: true);
        var depthId = rig.Cache.FindImage(ref depth);
        // The first clear comes before any target names the HTILE.
        rig.Cache.NoteMaskedHtileDepthClear(SampledHtileAddress, HtileSliceBytes, 1f, first);
        rig.Cache.NoteMaskedHtileDepthClear(SampledHtileAddress, HtileSliceBytes, 0.5f, second);
        rig.Cache.AcquireDepthTargetView(depthId, in depth);
        Assert.Equal((1u, pending), rig.Cache.CountPendingHtileClears(SampledHtileAddress, 0, 1));

        // Loaded, it does not come back with a later clear of the depth alone.
        rig.Cache.ConsumeHtileClears(SampledHtileAddress, 0, 1, stencil: true);
        rig.Cache.NoteMaskedHtileDepthClear(SampledHtileAddress, HtileSliceBytes, 0.5f);
        rig.Cache.AcquireDepthTargetView(depthId, in depth);
        Assert.Equal((1u, 0u), rig.Cache.CountPendingHtileClears(SampledHtileAddress, 0, 1));
        rig.Harness.Submit();
    }
}
