// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Per-layer change tracking of big texture arrays (MetalImageCache.Layers.cs), upstream's LayerTrackingTests on Metal: a
/// guest store costs the upload of its layer, an array in partially resident memory outlives the unmap of some layers, and
/// after every change the texture holds what a full upload of the same guest bytes would. The partially resident range is
/// mirrored (PartiallyResidentRanges), as the split's GPU process sees it. Device work is behind the exclusive device gate.
/// </summary>
public sealed unsafe class MetalLayerTrackingTests(ITestOutputHelper output)
{
    public enum ArrayKind
    {
        Color,
        BlockChain,
        DepthTexture,
        DepthTarget,
    }

    private const ulong GuestBase = 0x2_0000_0000;
    private const ulong ArrayAddress = GuestBase + 0x100000;
    private const float Quarter = 0.25f;
    private const float Half = 0.5f;
    private const float ThreeQuarters = 0.75f;
    private const float Eighth = 0.125f;
    private const float Rendered = 0.875f;
    private const ulong LayerBytes = 4UL << 20;

    [Theory]
    [InlineData(ArrayKind.Color, false)]
    [InlineData(ArrayKind.Color, true)]
    [InlineData(ArrayKind.DepthTexture, false)]
    [InlineData(ArrayKind.DepthTexture, true)]
    [InlineData(ArrayKind.DepthTarget, false)]
    public void AGuestWriteReloadsOnlyItsLayer(ArrayKind kind, bool sparseTexture)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes, sparseTexture);
        float[] stored = [Quarter, Half, ThreeQuarters, Eighth];
        for (var layer = 0u; layer < stored.Length; layer++)
        {
            rig.Write(ArrayAddress + (layer * LayerBytes), Filled(stored[layer], LayerBytes));
        }

        var identifier = rig.Acquire(Request(kind, ArrayAddress));
        var image = rig.Cache.GetImage(identifier);
        Assert.True(image.TracksLayers);
        AssertLayers(rig, image, stored);
        rig.Render(kind, 0, 1, 2, 3);
        AssertLayers(rig, image, Rendered, Rendered, Rendered, Rendered);

        // What a store into a GPU-written image waits for (MetalImageCache.CpuStores.cs): guest memory has it all.
        rig.Cache.FlushGpuWrites(ArrayAddress, 4 * LayerBytes, MetalWritebackCause.HostRead);
        rig.Submit();
        Assert.False(image.IsGpuModified);

        var written = ArrayAddress + (2 * LayerBytes);
        Assert.False(rig.AllowsWrite(written + 0x5000));
        rig.Fault(written + 0x5000);
        Assert.True(rig.AllowsWrite(written));
        Assert.True(rig.AllowsWrite(written + LayerBytes - 0x1000));
        Assert.False(rig.AllowsWrite(written - 0x1000));
        Assert.False(rig.AllowsWrite(written + LayerBytes));
        Assert.True(image.IsCpuDirty);
        Assert.False(image.IsWatchedWhole);
        rig.Write(written, Filled(Half, LayerBytes));

        Assert.Equal(identifier, rig.Acquire(Request(kind, ArrayAddress)));
        Assert.False(image.IsCpuDirty);
        Assert.True(image.IsWatchedWhole);
        Assert.False(rig.AllowsWrite(written + 0x5000));
        AssertLayers(rig, image, Rendered, Rendered, Half, Rendered);
        Assert.Equal((1, 1, (long)LayerBytes),
            (rig.Cache.LayerCounts.Stores, rig.Cache.LayerCounts.Reloads, rig.Cache.LayerCounts.ReloadedBytes));
    }

    [Fact]
    public void AGuestWriteBeforeTheFirstUploadStillUploadsEveryLayer()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes);
        rig.Write(ArrayAddress, Filled(Quarter, 4 * LayerBytes));
        var request = Request(ArrayKind.Color, ArrayAddress);
        var identifier = rig.Cache.FindImage(ref request);
        rig.Fault(ArrayAddress + LayerBytes);
        Assert.Equal(identifier, rig.Acquire(request));
        AssertLayers(rig, rig.Cache.GetImage(identifier), Quarter, Quarter, Quarter, Quarter);
    }

    // More layers apart than a run set holds runs: the runs are merged over the layers between them, which stay current.
    [Fact]
    public void ManyLayersApartReloadThoseLayersAlone()
    {
        if (!RequireDevice()) return;
        const uint layers = 16;
        const ulong layerBytes = 1UL << 20;
        using var rig = new Rig(Device.Value, layers * layerBytes);
        rig.Write(ArrayAddress, Filled(Quarter, layers * layerBytes));
        var request = Request(ArrayKind.Color, ArrayAddress, 512, layers);
        var identifier = rig.Acquire(request);
        var image = rig.Cache.GetImage(identifier);
        var expected = Enumerable.Repeat(Quarter, (int)layers).ToArray();
        AssertLayers(rig, image, expected);
        // Three neighbours among them, and more than half of the array: neither makes it a whole upload.
        uint[] changed = [0, 2, 4, 5, 6, 8, 10, 12, 15];
        foreach (var layer in changed)
        {
            rig.Fault(ArrayAddress + (layer * layerBytes) + 0x8000);
            rig.Write(ArrayAddress + (layer * layerBytes), Filled(Half, layerBytes));
            expected[layer] = Half;
        }

        // Unseen by the cache, so only a reload of a layer nothing wrote would bring it in.
        rig.Write(ArrayAddress + layerBytes, Filled(Eighth, layerBytes));

        Assert.Equal(identifier, rig.Acquire(request));
        Assert.False(image.IsCpuDirty);
        Assert.Equal((long)(changed.Length * (int)layerBytes), rig.Cache.LayerCounts.ReloadedBytes);
        AssertLayers(rig, image, expected);

        // Current again as a whole: the next store starts from a clean set.
        rig.Fault(ArrayAddress + (3 * layerBytes));
        Assert.Equal(new (ulong, ulong)[] { (3 * layerBytes, 4 * layerBytes) }, image.StaleRuns.ToArray());
    }

    // A write of known bytes leaves the watch in place and marks those bytes; the layer rule must not widen or lose them.
    [Fact]
    public void APreciseWriteReloadsOnlyWhatItCovers()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes);
        rig.Write(ArrayAddress, Filled(Quarter, 4 * LayerBytes));
        var request = Request(ArrayKind.Color, ArrayAddress);
        var image = rig.Cache.GetImage(rig.Acquire(request));
        var store = ArrayAddress + LayerBytes + 0x20000;
        rig.Write(store, Filled(Half, 0x10000));
        _ = ((IGuestImageStore)rig.Cache).MarkPreciseCpuWrite(store, 0x10000);
        rig.Fault(ArrayAddress + (3 * LayerBytes));
        rig.Write(ArrayAddress + (3 * LayerBytes), Filled(Eighth, LayerBytes));
        rig.Acquire(request);
        Assert.False(image.IsCpuDirty);
        Assert.InRange(rig.Cache.LayerCounts.ReloadedBytes, (long)LayerBytes + 0x10000, (long)LayerBytes + 0x100000);
        AssertMatchesFullUpload(rig, ArrayKind.Color, image);
    }

    [Fact]
    public void WithTheSwitchOffAGuestWriteCostsTheArray()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes);
        rig.Write(ArrayAddress, Filled(Quarter, 4 * LayerBytes));
        var request = Request(ArrayKind.Color, ArrayAddress);
        var image = rig.Cache.GetImage(rig.Acquire(request));
        rig.Fault(ArrayAddress);
        Assert.False(rig.AllowsWrite(ArrayAddress + LayerBytes));

        // Turned off with a layer unwatched: the next store takes the rest of the watch, once.
        rig.Cache.LayerTrackingEnabled = false;
        rig.Fault(ArrayAddress + LayerBytes);
        Assert.False(image.IsWatched);
        Assert.True(rig.AllowsWrite(ArrayAddress + (3 * LayerBytes)));
        rig.Write(ArrayAddress + (3 * LayerBytes), Filled(Half, LayerBytes));
        rig.Acquire(request);
        AssertLayers(rig, image, Quarter, Quarter, Quarter, Half);
        Assert.Equal(0, rig.Cache.LayerCounts.Reloads);

        rig.Cache.LayerTrackingEnabled = true;
        rig.Fault(ArrayAddress + LayerBytes);
        Assert.False(rig.AllowsWrite(ArrayAddress));
        Assert.True(rig.AllowsWrite(ArrayAddress + LayerBytes));
    }

    [Fact]
    public void APartialUnmapOutsidePartiallyResidentMemoryDropsTheArray()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes);
        var image = rig.Cache.GetImage(rig.Acquire(Request(ArrayKind.Color, ArrayAddress)));
        rig.Unmap(LayerBytes, LayerBytes);
        Assert.False(image.Registered);
        Assert.Equal(0, rig.Pages.LiveWriteWatches);
    }

    [Theory]
    [InlineData(ArrayKind.Color, false)]
    [InlineData(ArrayKind.Color, true)]
    [InlineData(ArrayKind.DepthTexture, false)]
    [InlineData(ArrayKind.DepthTexture, true)]
    [InlineData(ArrayKind.DepthTarget, false)]
    [InlineData(ArrayKind.DepthTarget, true)]
    public void AResidentArrayKeepsTheOtherLayersWhenOneIsReplaced(ArrayKind kind, bool sparseTexture)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes, sparseTexture, partlyResident: true);
        rig.Map(0, Filled(Quarter, LayerBytes));
        rig.Map(LayerBytes, Filled(Half, LayerBytes));
        rig.Map(3 * LayerBytes, Filled(ThreeQuarters, LayerBytes));
        var identifier = rig.Acquire(Request(kind, ArrayAddress));
        var image = rig.Cache.GetImage(identifier);
        AssertLayers(rig, image, Quarter, Half, 0, ThreeQuarters);
        Assert.Equal((long)LayerBytes, rig.Cache.LayerCounts.ZeroedBytes);
        rig.Render(kind, 0, 3);
        Assert.True(image.IsGpuModified);

        rig.Unmap(LayerBytes, LayerBytes);
        Assert.True(image.Registered);
        Assert.Equal(identifier, rig.Acquire(Request(kind, ArrayAddress)));
        AssertLayers(rig, image, Rendered, 0, 0, Rendered);

        // Mapped with the GPU's layers still only in the texture: they go to guest memory before the store, and the
        // writeback goes around what is not mapped.
        rig.Cache.FlushGpuWrites(ArrayAddress, LayerBytes, MetalWritebackCause.HostRead);
        rig.Cache.FlushGpuWrites(ArrayAddress + (3 * LayerBytes), LayerBytes, MetalWritebackCause.HostRead);
        rig.Submit();
        rig.Map(LayerBytes, Filled(Eighth, LayerBytes));
        Assert.Equal(identifier, rig.Acquire(Request(kind, ArrayAddress)));
        AssertLayers(rig, image, Rendered, Eighth, 0, Rendered);

        rig.Unmap(0, 2 * LayerBytes);
        Assert.True(image.Registered);
        rig.Unmap(3 * LayerBytes, LayerBytes);
        Assert.False(image.Registered);
        // The two flushes hold a write fence of their own until the cache sees their submission completed.
        _ = rig.Cache.Collect();
        Assert.Equal(0, rig.Pages.LiveWriteWatches);
    }

    // The mapping is told on the GPU worker, which cannot wait for a writeback: what the GPU wrote into the other layers
    // stays in the texture. The whole array was reloaded from guest memory, which never had it.
    [Theory]
    [InlineData(ArrayKind.Color, false)]
    [InlineData(ArrayKind.Color, true)]
    [InlineData(ArrayKind.DepthTexture, false)]
    [InlineData(ArrayKind.DepthTarget, false)]
    public void MappingALayerBackKeepsWhatTheGpuWroteIntoTheOthers(ArrayKind kind, bool sparseTexture)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes, sparseTexture, partlyResident: true);
        for (var layer = 0u; layer < 4; layer++)
        {
            rig.Map(layer * LayerBytes, Filled(Quarter, LayerBytes));
        }

        var identifier = rig.Acquire(Request(kind, ArrayAddress));
        var image = rig.Cache.GetImage(identifier);
        rig.Render(kind, 0, 3);
        rig.Unmap(LayerBytes, LayerBytes);
        rig.Map(LayerBytes, Filled(Eighth, LayerBytes));
        Assert.True(image.IsGpuModified);
        Assert.Equal(identifier, rig.Acquire(Request(kind, ArrayAddress)));
        AssertLayers(rig, image, Rendered, Eighth, Quarter, Rendered);

        // Without an unmap before it, over a layer the GPU wrote: that one is the guest's now.
        rig.Map(3 * LayerBytes, Filled(Half, LayerBytes));
        Assert.Equal(identifier, rig.Acquire(Request(kind, ArrayAddress)));
        AssertLayers(rig, image, Rendered, Eighth, Quarter, Half);
        Assert.Equal(0, rig.Cache.StorePublishCounts.Fallbacks);
    }

    // Each mapping is told while the views of all of them are still there, so every other layer looked mapped and the array
    // stayed for good.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OneUnmapOverTheMappingsOfAllLayersReleasesTheArray(bool rendered)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, 4 * LayerBytes, partlyResident: true);
        for (var layer = 0u; layer < 4; layer++)
        {
            rig.Map(layer * LayerBytes, Filled(Quarter, LayerBytes));
        }

        var image = rig.Cache.GetImage(rig.Acquire(Request(ArrayKind.Color, ArrayAddress)));
        if (rendered)
        {
            rig.Render(ArrayKind.Color, 0, 3);
        }

        rig.Unmap((0, LayerBytes), (LayerBytes, LayerBytes));
        Assert.True(image.Registered);
        // Layer 1 is mapped again, so it holds the array once more.
        rig.Map(LayerBytes, Filled(Eighth, LayerBytes));
        rig.Unmap((2 * LayerBytes, LayerBytes), (3 * LayerBytes, LayerBytes));
        Assert.True(image.Registered);
        rig.Map(3 * LayerBytes, Filled(Half, LayerBytes));
        rig.Unmap((LayerBytes, LayerBytes), (3 * LayerBytes, LayerBytes));
        Assert.False(image.Registered);
        Assert.Equal(0, rig.Pages.LiveWriteWatches);
    }

    [Theory]
    [InlineData(ArrayKind.Color, false)]
    [InlineData(ArrayKind.Color, true)]
    [InlineData(ArrayKind.BlockChain, false)]
    [InlineData(ArrayKind.DepthTexture, false)]
    [InlineData(ArrayKind.DepthTexture, true)]
    [InlineData(ArrayKind.DepthTarget, false)]
    public void AResidentArrayMatchesAFullUploadAfterEveryChange(ArrayKind kind, bool sparseTexture)
    {
        if (!RequireDevice()) return;
        var description = Request(kind, ArrayAddress).Description;
        var layerBytes = description.Data.Size / description.Resources.Layers;
        var last = (description.Resources.Layers - 1) * layerBytes;
        var random = new Random(7);
        using var rig = new Rig(Device.Value, description.Data.Size, sparseTexture, partlyResident: true);
        rig.Map(0, RandomUnitFloats(random, layerBytes));
        rig.Map(last, RandomUnitFloats(random, layerBytes));
        var identifier = rig.Acquire(Request(kind, ArrayAddress));
        var image = rig.Cache.GetImage(identifier);
        Assert.True(image.TracksLayers);
        AssertMatches();

        // Half of one layer and half of the next.
        var split = (layerBytes / 2) & ~0xFFFFUL;
        rig.Map(layerBytes + split, RandomUnitFloats(random, layerBytes));
        AssertMatches();

        rig.Fault(ArrayAddress + split);
        rig.Write(ArrayAddress + split + 0x800, RandomUnitFloats(random, 0x400));
        AssertMatches();

        rig.Unmap(last, layerBytes);
        rig.Unmap(split, layerBytes);
        Assert.True(image.Registered);
        AssertMatches();

        rig.Map(split, RandomUnitFloats(random, layerBytes));
        AssertMatches();
        Assert.True(rig.Cache.LayerCounts.UnmapsKept >= 2);
        output.WriteLine($"{kind} sparse={sparseTexture}: {rig.Cache.LayerCounts}");

        void AssertMatches()
        {
            Assert.Equal(identifier, rig.Acquire(Request(kind, ArrayAddress)));
            Assert.False(image.IsCpuDirty);
            AssertMatchesFullUpload(rig, kind, image);
        }
    }

    // An image under the size, one of volumes, levels or samples the rule leaves out: upstream's HoldsSeparateLayers.
    [Fact]
    public void OnlyBigArraysOfSeparateLayersAreTracked()
    {
        var array = Request(ArrayKind.Color, ArrayAddress).Description;
        Assert.True(MetalCachedImage.HoldsSeparateLayers(in array));
        var small = Request(ArrayKind.Color, ArrayAddress, 512, 4).Description;
        Assert.False(MetalCachedImage.HoldsSeparateLayers(in small));
        var linear = array;
        linear.TileMode = GuestTileMode.Linear;
        Assert.False(MetalCachedImage.HoldsSeparateLayers(in linear));
        var single = array;
        single.Resources = new SubresourceCount(1, 1);
        Assert.False(MetalCachedImage.HoldsSeparateLayers(in single));
        var offset = array;
        offset.Data = new GuestSpan(ArrayAddress + 0x1000, array.Data.Size);
        Assert.False(MetalCachedImage.HoldsSeparateLayers(in offset));
        var stencil = array;
        stencil.Stencil = new GuestSpan(ArrayAddress + array.Data.Size, 0x100000);
        Assert.False(MetalCachedImage.HoldsSeparateLayers(in stencil));
    }

    private static ImageRequest Request(ArrayKind kind, ulong address, uint side = 1024, uint layers = 4)
    {
        if (kind == ArrayKind.BlockChain)
        {
            return ChainRequest(address, GuestPixelFormat.Bc3UNorm, 1024, 11, 12);
        }

        var depth = kind != ArrayKind.Color;
        var size = (ulong)side * side * 4 * layers;
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, size);
        description.PixelFormat = depth ? GpuFormat.D32Sfloat : GpuFormat.R32Sfloat;
        description.GuestFormat = GuestPixelFormat.Bits32Float;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(side, side, 1);
        description.Resources = new SubresourceCount(1, layers);
        description.Pitch = side;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = depth ? GuestTileMode.Depth : GuestTileMode.RenderTarget;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = side, Height = side };
        return Viewed(description, kind == ArrayKind.DepthTarget ? ImageRole.DepthTarget : ImageRole.Texture, 0, layers);
    }

    private static ImageRequest Viewed(in ImageDescription description, ImageRole role, uint baseLayer, uint layers)
    {
        var view = ImageViewDescription.Default with
        {
            Format = description.PixelFormat,
            Type = layers == 1 ? GpuImageViewType.Type2D : GpuImageViewType.Type2DArray,
            Aspect = description.IsDepth ? GpuImageAspect.DepthBit : GpuImageAspect.ColorBit,
            BaseLayer = baseLayer,
            LayerCount = layers,
            Usage = role switch
            {
                ImageRole.DepthTarget => GpuImageUsage.DepthStencilAttachmentBit,
                ImageRole.ColorTarget => GpuImageUsage.ColorAttachmentBit,
                _ => GpuImageUsage.SampledBit,
            },
        };
        return new ImageRequest(description, view, role);
    }

    private static ImageRequest ChainRequest(ulong address, GuestPixelFormat format, uint side, uint levels, uint layers)
    {
        var words = new uint[8];
        var encoded = address >> 8;
        words[0] = (uint)encoded;
        words[1] = (uint)((encoded >> 32) & 0xFF) | ((uint)format << 20) | (((side - 1) & 0x3) << 30);
        words[2] = ((side - 1) >> 2) | ((side - 1) << 14);
        words[3] = 0xFAC | ((levels - 1) << 16) | ((uint)GuestTileMode.Standard64KB << 20) | ((uint)GuestImageType.Color2DArray << 28);
        words[4] = layers - 1;
        words[5] = (levels - 1) << 4;
        return ImageRequestBuilders.Texture(words, new ShaderImageShape(true, false, false, false, TextureNumericClass.Float)).Request;
    }

    private static byte[] Filled(float value, ulong size)
    {
        var bytes = new byte[size];
        MemoryMarshal.Cast<byte, float>(bytes.AsSpan()).Fill(value);
        return bytes;
    }

    private static byte[] RandomUnitFloats(Random random, ulong size)
    {
        var bytes = new byte[size];
        foreach (ref var value in MemoryMarshal.Cast<byte, float>(bytes.AsSpan()))
        {
            value = random.NextSingle();
        }

        return bytes;
    }

    private static void AssertLayers(Rig rig, MetalCachedImage image, params float[] expected)
    {
        for (var layer = 0u; layer < expected.Length; layer++)
        {
            var texels = MemoryMarshal.Cast<byte, float>(rig.ReadLevel(image, 0, layer).AsSpan());
            var other = texels.IndexOfAnyExcept(expected[layer]);
            Assert.True(other < 0, $"layer={layer} texel={other} expected={expected[layer]} actual={(other < 0 ? 0 : texels[other])}");
        }
    }

    // The same guest bytes, with zeros where nothing is mapped, in an ordinary range uploaded whole.
    private static void AssertMatchesFullUpload(Rig rig, ArrayKind kind, MetalCachedImage image)
    {
        var dense = Request(kind, rig.CopyDense());
        var reference = rig.Cache.GetImage(rig.Acquire(dense));
        var any = false;
        for (var layer = 0u; layer < image.Description.Resources.Layers; layer++)
        {
            for (var level = 0u; level < image.Description.Resources.Levels; level++)
            {
                var expected = rig.ReadLevel(reference, level, layer);
                any |= expected.AsSpan().ContainsAnyExcept((byte)0);
                Assert.True(expected.AsSpan().SequenceEqual(rig.ReadLevel(image, level, layer)), $"layer={layer} level={level}");
            }
        }

        Assert.True(any);
    }

    private sealed class Rig : IDisposable
    {
        private readonly PageGuard _pages = new(new AddressSpace());
        private readonly MetalGuestMemory _memory;
        private readonly Backing _backing;
        private readonly ulong _arrayBytes;
        private readonly bool _linearViews = MetalLinearWindowView.Enabled;

        public Rig(nint device, ulong arrayBytes, bool sparseTexture = false, bool partlyResident = false)
        {
            MetalLinearWindowView.Enabled = false;
            _arrayBytes = arrayBytes;
            _backing = new Backing((2 * arrayBytes) + (4 * 1024 * 1024));
            Harness = new MetalTransferHarness(device);
            Harness.Begin();
            _memory = new MetalGuestMemory(device, _backing, new NoMemory());
            Cache = new MetalImageCache(new Owner(Harness), Harness.Transfer, _memory, _pages, _backing)
            {
                LossyTextures = false,
                SparseLargeTextures = sparseTexture,
                SparseMinimumBytes = 4 * 1024 * 1024,
                LayerTrackingEnabled = true,
            };
            PartiallyResidentRanges.ResetMirror();
            if (partlyResident)
            {
                _ = PartiallyResidentRanges.Mirror(new PartiallyResidentRanges.Range(1, ArrayAddress, arrayBytes, LazilyBacked: false));
                _backing.SetMapped(ArrayAddress, arrayBytes, mapped: false);
            }
        }

        public MetalTransferHarness Harness { get; }
        public MetalImageCache Cache { get; }
        public PageGuard Pages => _pages;

        public void Write(ulong address, ReadOnlySpan<byte> bytes) => Assert.True(_backing.TryWriteBacking(address, bytes));

        public bool AllowsWrite(ulong address) => _pages.Allows(address, FaultKind.Write);

        // A store the guest makes: the page watch reports the page it hit.
        public void Fault(ulong address) => _ = ((IGuestImageStore)Cache).MarkCpuWrite(address & ~(TrackerLayout.PageBytes - 1), TrackerLayout.PageBytes);

        public void Submit()
        {
            Harness.Submit();
            Harness.Begin();
        }

        // As the guest's memory manager reports it: before the views go away, then the images over them.
        public void Unmap(ulong offset, ulong size) => Unmap((offset, size));

        // One unmap over several mappings: every mapping is reported before the first view goes away.
        public void Unmap(params (ulong Offset, ulong Size)[] mappings)
        {
            IGuestImageStore images = Cache;
            foreach (var (offset, size) in mappings)
            {
                images.NoteBackingUnmapped(ArrayAddress + offset, size);
                images.Unregister(ArrayAddress + offset, size);
            }

            foreach (var (offset, size) in mappings)
            {
                _backing.SetMapped(ArrayAddress + offset, size, mapped: false);
            }
        }

        public void Map(ulong offset, byte[] contents)
        {
            IGuestImageStore images = Cache;
            var address = ArrayAddress + offset;
            _backing.SetMapped(address, (ulong)contents.Length, mapped: true);
            images.NoteMapped(address, (ulong)contents.Length);
            _ = images.MarkMapped(address, (ulong)contents.Length);
            Write(address, contents);
        }

        public ulong CopyDense()
        {
            var dense = (ArrayAddress + _arrayBytes + 0xFFFFF) & ~0xFFFFFUL;
            var bytes = new byte[_arrayBytes];
            Assert.True(ResidentImageBacking.TryRead(_backing, ArrayAddress, bytes, allowHoles: false));
            ((IGuestImageStore)Cache).Unregister(dense, _arrayBytes);
            Write(dense, bytes);
            return dense;
        }

        public ResourceSlotIdentifier Acquire(ImageRequest request)
        {
            var identifier = Cache.FindImage(ref request);
            _ = request.Role == ImageRole.DepthTarget
                ? Cache.AcquireDepthTargetView(identifier, request)
                : Cache.AcquireTextureView(identifier, request);
            Submit();
            return identifier;
        }

        // A pass that clears one layer at a time to Rendered.
        public void Render(ArrayKind kind, params uint[] layers)
        {
            var description = Request(kind, ArrayAddress).Description;
            foreach (var layer in layers)
            {
                var request = Viewed(in description, description.IsDepth ? ImageRole.DepthTarget : ImageRole.ColorTarget, layer, 1);
                var identifier = Cache.FindImage(ref request);
                var view = description.IsDepth
                    ? Cache.AcquireDepthTargetView(identifier, request)
                    : Cache.AcquireColorTargetView(identifier, request);
                EncodeClear(view, description.IsDepth);
            }

            Submit();
        }

        private void EncodeClear(nint view, bool depth)
        {
            var descriptor = MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("renderPassDescriptor"));
            var attachment = depth
                ? MetalNative.Send(descriptor, MetalNative.Selector("depthAttachment"))
                : MetalNative.SendAtIndex(MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")),
                    MetalNative.Selector("objectAtIndexedSubscript:"), 0);
            MetalNative.SendVoid(attachment, MetalNative.Selector("setTexture:"), view);
            MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setLoadAction:"), 2);
            MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setStoreAction:"), 1);
            if (depth)
            {
                MetalNative.SendVoidDouble(attachment, MetalNative.Selector("setClearDepth:"), Rendered);
            }
            else
            {
                MetalNative.SendVoidClearColor(attachment, MetalNative.Selector("setClearColor:"),
                    new MtlClearColor { Red = Rendered, Green = 0, Blue = 0, Alpha = 1 });
            }

            var encoder = MetalNative.Send(Harness.CommandBuffer, MetalNative.Selector("renderCommandEncoderWithDescriptor:"), descriptor);
            Assert.NotEqual(0, encoder);
            MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
        }

        public byte[] ReadLevel(MetalCachedImage image, uint level, uint layer)
        {
            ref readonly var description = ref image.Description;
            var block = description.IsBlock ? 4u : 1u;
            var width = Math.Max(description.Extent.Width >> (int)level, 1);
            var height = Math.Max(description.Extent.Height >> (int)level, 1);
            var rowBytes = (ulong)((width + block - 1) / block) * description.BytesPerBlock;
            var rows = (height + block - 1) / block;
            var buffer = Harness.Buffer(rowBytes * rows);
            var blit = MetalNative.Send(Harness.CommandBuffer, MetalNative.Selector("blitCommandEncoder"));
            MetalNative.SendCopyTextureToBufferOptions(
                blit,
                MetalNative.Selector(
                    "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
                    "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:"),
                image.Texture, layer, level, default, new MtlSize { Width = width, Height = height, Depth = 1 },
                buffer, 0, (nuint)rowBytes, (nuint)(rowBytes * rows), 0);
            MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
            Submit();
            return Harness.Read(buffer, 0, rowBytes * rows);
        }

        public void Dispose()
        {
            PartiallyResidentRanges.ResetMirror();
            Cache.StopWatching();
            Assert.Equal(0, _pages.LiveWriteWatches);
            Cache.Dispose();
            _pages.Dispose();
            Harness.Dispose();
            _backing.Dispose();
            MetalLinearWindowView.Enabled = _linearViews;
        }
    }

    private sealed class Owner(MetalTransferHarness harness) : IMetalImageCacheOwner
    {
        public nint Device => harness.Device;
        public ulong CurrentSerial => harness.SubmissionSerial;
        public ulong CompletedSerial => harness.CompletedSerial;
        public bool IsCompletionThread => false;
        public bool WaitForSubmissionOffWorker(ulong serial, int timeoutMilliseconds) => harness.CompleteThrough(serial);
        public IMetalSubmissionContext BeginTransfer(MetalTransferCause cause) => harness;
        public bool HasPendingGpuWrite(ulong address, ulong size) => false;
        public void FillGuestRange(ulong address, ulong size, uint value) { }
        public void NoteGuestWrite(ulong address, ulong size) { }
        public bool WaitForGpu() => true;

        public void ClearTextureColor(nint texture, ulong pixelFormat, in SubresourceRange range, uint width, uint height, in GpuClearColor color)
        {
        }

        public void ClearTextureDepthStencil(nint texture, ulong pixelFormat, in SubresourceRange range, uint width, uint height,
            float depth, byte stencil, bool clearDepth, bool clearStencil)
        {
        }
    }

    private sealed class NoMemory : ICpuMemory
    {
        public bool TryRead(ulong virtualAddress, Span<byte> destination) => false;
        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) => false;
        public bool CanRead(ulong address, ulong size) => false;
    }

    private sealed class AddressSpace : IGuestAddressSpace
    {
        public ulong ProtectionPageSize => TrackerLayout.PageBytes;
        public bool TryProtect(ulong address, ulong size, GuestPageProtection protection) => true;
        public ulong AllocateAt(ulong desiredAddress, ulong size, bool executable = true, bool allowAlternative = true) => throw new NotSupportedException();
        public bool TryBackFixedRange(ulong address, ulong size, bool executable) => throw new NotSupportedException();
        public bool TryAllocateAtOrAbove(ulong desiredAddress, ulong size, bool executable, ulong alignment, out ulong actualAddress) => throw new NotSupportedException();
        public bool TryEnsureRangeCommitted(ulong address, ulong size) => throw new NotSupportedException();
        public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address) => throw new NotSupportedException();
        public bool TryFreeGuestMemory(ulong address) => throw new NotSupportedException();
    }

    // Guest memory of 16 KiB pages, each mapped or not.
    private sealed class Backing : IGuestBackedSpace, IDisposable
    {
        private const ulong PageBytes = 0x4000;
        private readonly ulong _size;
        private readonly byte* _block;
        private readonly bool[] _unmapped;

        public Backing(ulong size)
        {
            _size = (size + 0xFFFFF) & ~0xFFFFFUL;
            _block = (byte*)NativeMemory.AlignedAlloc((nuint)_size, 16384);
            _unmapped = new bool[_size / PageBytes];
            NativeMemory.Clear(_block, (nuint)_size);
        }

        public void SetMapped(ulong address, ulong size, bool mapped)
        {
            Assert.Equal(0UL, (address | size) % PageBytes);
            _unmapped.AsSpan((int)((address - GuestBase) / PageBytes), (int)(size / PageBytes)).Fill(!mapped);
        }

        public void Dispose() => NativeMemory.AlignedFree(_block);

        private bool Mapped(ulong address, ulong length)
        {
            if (address < GuestBase || address - GuestBase + length > _size || length == 0)
            {
                return false;
            }

            var first = (address - GuestBase) / PageBytes;
            var last = (address - GuestBase + length - 1) / PageBytes;
            return !_unmapped.AsSpan((int)first, (int)(last - first + 1)).Contains(true);
        }

        public bool TryHoldRange(ulong address, ulong size) => false;
        public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) { address = 0; return false; }
        public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) { failure = HostViewFailure.None; return false; }
        public bool TryUnmapBacked(ulong address, ulong size) => false;
        public bool TryClearBacking(ulong offset, ulong size) => false;
        public bool IsBackedView(ulong address) => Mapped(address, 1);
        public bool IsBackedRange(ulong address, ulong size) => Mapped(address, size);
        public (ulong Base, ulong Size) BackingAliasRange => ((ulong)_block, _size);

        public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias)
        {
            alias = Mapped(address, size) ? (ulong)_block + (address - GuestBase) : 0;
            return alias != 0;
        }

        public bool TryResolveBackingAliasSpan(ulong address, ulong size, out ulong alias) =>
            TryResolveBackingAlias(address, size, out alias);

        public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data)
        {
            if (!Mapped(address, (ulong)data.Length)) return false;
            data.CopyTo(new Span<byte>(_block + (address - GuestBase), data.Length));
            return true;
        }

        public bool TryReadBacking(ulong address, Span<byte> data)
        {
            if (!Mapped(address, (ulong)data.Length)) return false;
            new ReadOnlySpan<byte>(_block + (address - GuestBase), data.Length).CopyTo(data);
            return true;
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Layer tracking runs on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
