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
public sealed class RenderExecutorFragmentImageReadTests : IDisposable
{
    private const ulong FaceAddress = 0x1_7000_0000;
    private const ulong OtherAddress = 0x1_7800_0000;
    private const string FragmentBarrier = $"write_barrier {nameof(GpuPipelineStage.FragmentShaderBit)}";
    private const string Draw = "draw_indexed 3 1 0 0 0";

    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public RenderExecutorFragmentImageReadTests()
    {
        _host.OrdersVertexWritesInsidePass = true;
        _host.DefersFragmentWritePassEnd = true;
        _executor = new RenderExecutor(_host, _pipelines);
    }

    public void Dispose() => _fatal.Dispose();

    private static uint[] Face(ulong address) =>
        RegisterWords.Texture(address, GuestPixelFormat.Bits8_8_8_8UNorm, 256, 256, tile: GuestTileMode.RenderTarget);

    // A pixel program whose one image is the given class and use, with its descriptor.
    private static ShaderStageResources PixelStage(ImageResourceClass kind, bool read, bool written, uint[] descriptor, bool withShape = true) =>
        ImageStage(ShaderStageKind.Pixel, kind, read, written, descriptor, withShape);

    private static ShaderStageResources ImageStage(
        ShaderStageKind stage, ImageResourceClass kind, bool read, bool written, uint[] descriptor, bool withShape = true, bool atomic = false)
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
        };
        var program = new ShaderProgramInfo
        {
            Stage = stage,
            Hash = 0xFACE,
            ParameterExportMask = 1,
            Images = [new ImageResourceInfo(kind, written)],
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
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: false, written: true, Face(FaceAddress), atomic: true));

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
}
