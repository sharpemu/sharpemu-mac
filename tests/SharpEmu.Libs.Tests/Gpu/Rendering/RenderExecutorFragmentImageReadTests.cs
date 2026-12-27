// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ImageResourceClass = SharpEmu.Libs.Gpu.Rendering.ImageResourceClass;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// A tile-based host keeps the pass open after a draw whose fragment stage stores to an image
// (RenderRecorder.NoteFragmentWrites). A later draw of that pass that reads the image must not
// race those stores: Demon's Souls' character-creation face bake samples the face and stores the
// blended layer back, draw after draw, and lost most layers while they shared one pass.
[Collection(SchedulingStateCollection.Name)]
public sealed partial class RenderExecutorFragmentImageReadTests : IDisposable
{
    private const ulong FaceAddress = 0x1_7000_0000;
    private const ulong OtherAddress = 0x1_7800_0000;
    private const string FragmentBarrier = $"write_barrier {nameof(GpuPipelineStage.FragmentShaderBit)}";
    private const string Draw = "draw_indexed 3 1 0 0 0";

    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly bool _releaseForImageReads = RenderRecorder.ReleaseForImageReads;

    public RenderExecutorFragmentImageReadTests()
    {
        _host.OrdersVertexWritesInsidePass = true;
        _host.DefersFragmentWritePassEnd = true;
        _executor = new RenderExecutor(_host, _pipelines);
    }

    public void Dispose()
    {
        RenderRecorder.ReleaseForImageReads = _releaseForImageReads;
        _fatal.Dispose();
    }

    private static uint[] Face(ulong address) =>
        RegisterWords.Texture(address, GuestPixelFormat.Bits8_8_8_8UNorm, 256, 256, tile: GuestTileMode.RenderTarget);

    // A pixel program whose one image is the given class and use, with its descriptor.
    private static ShaderStageResources PixelStage(ImageResourceClass kind, bool read, bool written, uint[] descriptor, bool withShape = true) =>
        ImageStage(ShaderStageKind.Pixel, kind, read, written, descriptor, withShape);

    private static ShaderStageResources ImageStage(
        ShaderStageKind stage, ImageResourceClass kind, bool read, bool written, uint[] descriptor, bool withShape = true, bool atomic = false,
        bool plain = true, ulong hash = 0xFACE, bool deviceStores = false, bool ownPixel = false)
    {
        var shape = new ImageResource
        {
            ResourceClass = kind == ImageResourceClass.Storage
                ? SharpEmu.ShaderCompiler.Resources.ImageResourceClass.Storage
                : SharpEmu.ShaderCompiler.Resources.ImageResourceClass.Sampled,
            NumericClass = ImageNumericClass.Float,
            Dimension = ImageDimension.Dim2D,
            Read = read,
            Written = written,
            Atomic = atomic,
            PlainAccess = plain,
        };
        var program = new ShaderProgramInfo
        {
            Stage = stage,
            Hash = hash,
            WritesDeviceAddresses = deviceStores,
            UsesDeviceAddresses = deviceStores,
            ParameterExportMask = 1,
            Images = [new ImageResourceInfo(kind, written, ownPixel)],
            Resources = withShape ? new SpecializedResourceInfo { Info = new ShaderResourceInfo { Images = [shape] } } : null,
        };
        return new ShaderStageResources(program, new ResourceSnapshot { Images = [descriptor] });
    }

    private void DrawWith(ShaderStageResources pixel, ShaderStageResources? vertex = null)
    {
        _pipelines.Graphics = Programs(vertexStage: vertex ?? Stage(Program(ShaderStageKind.Vertex)), pixelStage: pixel);
        _executor.DrawIndexed(1, Banks(), Indexed(3));
    }

    // The first layer stores into the face; its pass stays open.
    private void StoreIntoTheFace(bool withShape = true) => StoreInto(Face(FaceAddress), withShape);

    private void StoreInto(uint[] descriptor, bool withShape = true)
    {
        DrawWith(PixelStage(ImageResourceClass.Storage, read: false, written: true, descriptor, withShape));
        Assert.DoesNotContain(_host.Calls, call => call == "end_rendering" || call == FragmentBarrier);
        _host.Calls.Clear();
    }

    private void AssertReleasedBeforeTheDraw()
    {
        var end = _host.Calls.IndexOf("end_rendering");
        Assert.True(end >= 0, string.Join(" | ", _host.Calls));
        Assert.Equal(FragmentBarrier, _host.Calls[end + 1]);
        Assert.True(_host.Calls.IndexOf(Draw) > end + 1, string.Join(" | ", _host.Calls));
    }

    // A draw that only ever updates the face atomically (ImageResource.AtomicOnly), as the shader tracker records it.
    private void UpdateTheFaceAtomically() =>
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: true, written: true, Face(FaceAddress), atomic: true, plain: false));

    private int Releases => _host.Calls.Count(call => call == FragmentBarrier);

    private void AssertPassKeptOpen()
    {
        Assert.Contains(Draw, _host.Calls);
        Assert.DoesNotContain(_host.Calls, call => call == "end_rendering" || call == FragmentBarrier);
    }

    [Fact]
    public void ADrawThatSamplesTheStoredImageEndsThePassFirst()
    {
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertReleasedBeforeTheDraw();
        Assert.False(_executor.HasUnorderedStoresInOpenPass);
    }

    [Fact]
    public void ADrawThatLoadsAndStoresTheImageEndsThePassFirst()
    {
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Storage, read: true, written: true, Face(FaceAddress)));

        AssertReleasedBeforeTheDraw();
        // Its own stores are deferred again.
        Assert.True(_executor.HasUnorderedStoresInOpenPass);
    }

    [Fact]
    public void ADrawThatSamplesAnotherImageKeepsThePassOpen()
    {
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress)));

        AssertPassKeptOpen();
        Assert.True(_executor.HasUnorderedStoresInOpenPass);
    }

    [Fact]
    public void ADrawThatOnlyStoresTheImageAgainKeepsThePassOpen()
    {
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Storage, read: false, written: true, Face(FaceAddress)));

        AssertPassKeptOpen();
    }

    [Fact]
    public void AStoredImageWhoseBytesAreUnknownOverlapsEveryRead()
    {
        StoreIntoTheFace(withShape: false);
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AReadAfterTheGuestReleasedTheStoresKeepsThePassOpen()
    {
        StoreIntoTheFace();
        _executor.ReleaseShaderWrites();
        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        Assert.DoesNotContain(_host.Calls, call => call == FragmentBarrier);
    }

    [Fact]
    public void AReadWhoseBytesAreUnknownOverlapsTheStores()
    {
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress), withShape: false));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AVertexStageThatSamplesTheStoredImageEndsThePassFirst()
    {
        StoreIntoTheFace();
        DrawWith(
            PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress)),
            ImageStage(ShaderStageKind.Vertex, ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AnAtomicUpdateOfTheStoredImageEndsThePassFirst()
    {
        StoreIntoTheFace();
        // Even one that only updates it atomically: the store before it was plain.
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: true, written: true, Face(FaceAddress), atomic: true, plain: false));

        AssertReleasedBeforeTheDraw();
    }

    // A leftover T# that describes no texture binds as null (MetalRenderHost.ResolveDirectTexture): it
    // neither reads nor stores, and resolving it here must not stop the GPU.
    [Fact]
    public void ADescriptorThatDescribesNoTextureReadsNothing()
    {
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, NoTexture(FaceAddress)));

        AssertPassKeptOpen();
    }

    [Fact]
    public void ADescriptorThatDescribesNoTextureStoresNothing()
    {
        StoreInto(NoTexture(FaceAddress));
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertPassKeptOpen();
    }

    [Fact]
    public void AtomicUpdatesAfterAtomicUpdatesKeepThePassOpen()
    {
        for (var i = 0; i < 10; i++)
        {
            UpdateTheFaceAtomically();
        }

        Assert.Equal(0, Releases);
        Assert.DoesNotContain("end_rendering", _host.Calls);
    }

    [Fact]
    public void ASampleOfAnAtomicallyUpdatedImageEndsThePassFirst()
    {
        UpdateTheFaceAtomically();
        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AnAtomicUpdateBesideAPlainLoadIsARead()
    {
        UpdateTheFaceAtomically();
        _host.Calls.Clear();
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: true, written: true, Face(FaceAddress), atomic: true, plain: true));

        AssertReleasedBeforeTheDraw();
    }

    // Draw after draw storing to one image keeps one recorded span, so an unrelated read stays in the pass.
    [Fact]
    public void ManyStoresToOneImageDoNotMakeItsBytesUnknown()
    {
        for (var i = 0; i < 100; i++)
        {
            DrawWith(PixelStage(ImageResourceClass.Storage, read: false, written: true, Face(FaceAddress)));
        }

        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress)));

        AssertPassKeptOpen();
    }

    [Fact]
    public void StoresToMoreImagesThanTheCapOverlapEveryRead()
    {
        for (ulong i = 0; i < 65; i++)
        {
            DrawWith(PixelStage(ImageResourceClass.Storage, read: false, written: true, Face(FaceAddress + i * 0x100_0000)));
        }

        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress + 0x1000_0000)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AReaderWhoseHashIsZeroStillEndsThePass()
    {
        StoreIntoTheFace();
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress), hash: 0));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AReadWhoseDescriptorIsMissingOverlapsTheStores()
    {
        StoreIntoTheFace();
        var reader = PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress));
        DrawWith(new ShaderStageResources(reader.Program, new ResourceSnapshot { Images = [] }));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void ASampleOfBytesADeferredBufferStoreWroteEndsThePassFirst()
    {
        DrawWith(Stage(Program(ShaderStageKind.Pixel, buffers: [new BufferResourceInfo(false, true, false, false, false, 4)]),
            buffers: [BufferDescriptor(FaceAddress, 4, 16)]));
        Assert.True(_executor.HasUnorderedStoresInOpenPass);
        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    // Stores through device addresses name no bytes; counting them as overlapping every image read would end the
    // pass before nearly every later draw, so they are not checked (see the RenderRecorder.FragmentImageReads header).
    [Fact]
    public void AStoreThroughADeviceAddressIsNotCheckedAgainstImageReads()
    {
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress), deviceStores: true));
        Assert.True(_executor.HasUnorderedStoresInOpenPass);
        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertPassKeptOpen();
    }

    [Fact]
    public void WithTheSwitchOffTheStoresAreNotNoted()
    {
        RenderRecorder.ReleaseForImageReads = false;
        StoreIntoTheFace();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));
        AssertPassKeptOpen();

        // Nothing was noted while it was off, so turning it on mid-pass finds no stored image.
        RenderRecorder.ReleaseForImageReads = true;
        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));
        AssertPassKeptOpen();
    }

    // The base layer lies outside the one-layer image, so the texture builder rejects the words.
    private static uint[] NoTexture(ulong address) =>
        RegisterWords.Texture(address, GuestPixelFormat.Bits8_8_8_8UNorm, 256, 256, tile: GuestTileMode.RenderTarget, baseArray: 4);

    [Fact]
    public void AReadInALaterPassNeedsNoRelease()
    {
        StoreIntoTheFace();
        _host.RenderPassSerial++;
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        Assert.DoesNotContain(_host.Calls, call => call == FragmentBarrier);
    }

    // Own-pixel accesses (ImageResourceInfo.OwnPixel): a host that orders them per pixel inside the pass (raster order
    // groups) needs no pass end between an own-pixel store and a later own-pixel load of the same image layout. The
    // Demon's Souls world runs ~200 such G-buffer decal draws a frame, each of which ended the pass before.
    private static uint[] GBuffer(ulong address, uint width = 1920, uint baseArray = 0, uint baseLevel = 0, uint levels = 1) =>
        RegisterWords.Texture(address, GuestPixelFormat.Bits32UInt, width, 1080, type: GuestImageType.Color2DArray,
            tile: GuestTileMode.RenderTarget, baseLevel: baseLevel, lastLevel: levels - 1, maxMip: levels - 1, layers: 4, baseArray: baseArray);

    private static ShaderStageResources Decal(uint[] descriptor, bool ownPixel = true) =>
        ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: true, written: true, descriptor, ownPixel: ownPixel);

    private static ShaderStageResources OwnPixelLoad(uint[] descriptor) =>
        ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Sampled, read: true, written: false, descriptor, ownPixel: true);

    private void StoreOwnPixel(uint[] descriptor)
    {
        DrawWith(Decal(descriptor));
        _host.Calls.Clear();
    }

    [Fact]
    public void AnOwnPixelLoadAfterOwnPixelStoresKeepsThePassOpenOnAHostThatOrdersThem()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        RenderRecorder.TakeOwnPixelReads();
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertPassKeptOpen();
        Assert.Equal(1, RenderRecorder.TakeOwnPixelReads());
    }

    [Fact]
    public void ARunOfOwnPixelDecalsEndsNoPass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        for (var decal = 0; decal < 200; decal++)
        {
            DrawWith(Decal(GBuffer(FaceAddress)));
        }

        Assert.Equal(0, Releases);
        Assert.DoesNotContain("end_rendering", _host.Calls);
    }

    [Fact]
    public void AnOwnPixelLoadOfAnotherLayerOfTheSameImageKeepsThePassOpen()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress, baseArray: 0));
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress, baseArray: 2)));

        AssertPassKeptOpen();
    }

    [Fact]
    public void AnOwnPixelLoadOnAHostThatDoesNotOrderThemEndsThePass()
    {
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AnOwnPixelLoadAfterAStoreThatIsNotOwnPixelEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        DrawWith(Decal(GBuffer(FaceAddress), ownPixel: false));
        _host.Calls.Clear();
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AStoreThatIsNotOwnPixelAfterOwnPixelOnesStillEndsThePassForAnOwnPixelLoad()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(Decal(GBuffer(FaceAddress), ownPixel: false));
        _host.Calls.Clear();
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    // The host orders own-pixel loads and stores only, never an atomic: an atomic update of own-pixel stored bytes
    // ends the pass (an atomic reads them), and a later own-pixel load meets the atomic's span, not only the stores'.
    [Fact]
    public void AnAtomicUpdateAfterOwnPixelStoresStillEndsThePassForAnOwnPixelLoad()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: true, written: true, GBuffer(FaceAddress),
            atomic: true, plain: false));
        _host.Calls.Clear();
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void ASampleOfAnOwnPixelStoredImageEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Sampled, read: true, written: false, GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AnOwnPixelLoadThroughAnotherLayoutEndsThePass()
    {
        // The same bytes seen 960 texels wide: the loading fragment's texel is another fragment's store.
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress, width: 960)));

        AssertReleasedBeforeTheDraw();
    }

    // A store that is not own-pixel and does not read keeps the pass open itself; it must still not hide inside the
    // own-pixel span of the same bytes, or the next own-pixel load would pass over it.
    [Fact]
    public void AWriteOnlyStoreThatIsNotOwnPixelAfterOwnPixelOnesStillEndsThePassForAnOwnPixelLoad()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: false, written: true, GBuffer(FaceAddress)));
        AssertPassKeptOpen();
        _host.Calls.Clear();
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AnOwnPixelLoadOfAnotherMipLevelEndsThePass()
    {
        // Level 1 of the same bytes: the loading fragment's texel was stored by the fragment at twice its position.
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress, levels: 2));
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress, baseLevel: 1, levels: 2)));

        AssertReleasedBeforeTheDraw();
    }

    // Raster order groups order only fragments that target the same render-target array index: in a layered pass two
    // draws on different layers may both read-modify-write one texel, unordered.
    [Fact]
    public void AnOwnPixelLoadInALayeredPassEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        _host.RenderPassLayers = 6;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    // Buffer stores past the range cap name no bytes, which may be an image's: every image read then overlaps.
    [Fact]
    public void AnImageReadAfterBufferStoresPastTheRangeCapEndsThePass()
    {
        for (var draw = 0; draw <= 64; draw++)
        {
            DrawWith(Stage(Program(ShaderStageKind.Pixel, buffers: [new BufferResourceInfo(false, true, false, false, false, 4)]),
                buffers: [BufferDescriptor(OtherAddress + (ulong)draw * 0x10000, 4, 16)]));
        }

        Assert.DoesNotContain(_host.Calls, call => call == "end_rendering" || call == FragmentBarrier);
        _host.Calls.Clear();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress + 64 * 0x10000)));

        AssertReleasedBeforeTheDraw();
    }
}
