// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ImageResourceClass = SharpEmu.Libs.Gpu.Rendering.ImageResourceClass;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// A guest cache flush behind own-pixel image stores leaves the render pass open (RenderRecorder.HeldReleases): the host
// orders later own-pixel accesses of those images per pixel, and any other meeting ends the pass before the draw.
public sealed partial class RenderExecutorFragmentImageReadTests
{
    private const ulong ThirdAddress = 0x1_7C00_0000;

    // The guest flush after a draw, as the interpreter asks for it.
    private void Flush() => _executor.ReleaseShaderWrites();

    // A deferred decal, then the guest's flush, which must leave the pass open.
    private void StoreOwnPixelAndFlush()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        DrawWith(Decal(GBuffer(FaceAddress)));
        Flush();
        Assert.Equal(0, Releases);
        Assert.DoesNotContain("end_rendering", _host.Calls);
        _host.Calls.Clear();
        RenderRecorder.TakeHeldReleases();
    }

    // A draw after a held flush that has to end the pass first, for the given reason.
    private void AssertEndsTheHeldPass(ShaderStageResources pixel, RenderRecorder.HoldRefusal reason, ShaderStageResources? vertex = null)
    {
        StoreOwnPixelAndFlush();
        DrawWith(pixel, vertex);

        AssertReleasedBeforeTheDraw();
        Assert.Equal(1, RenderRecorder.TakeHeldReleases().Ended[(int)reason]);
    }

    private static ShaderStageResources DecalWith(
        BufferResourceInfo[] buffers, uint[][] bufferWords, bool deviceReads = false, uint[]? heapArrays = null, BindingLayout? bindings = null)
    {
        var decal = Decal(GBuffer(FaceAddress));
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Pixel,
            Hash = 0xDECA,
            ParameterExportMask = 1,
            Images = decal.Program!.Images,
            Resources = decal.Program.Resources,
            Buffers = buffers,
            UsesDeviceAddresses = deviceReads,
            HeapImageArrays = heapArrays,
            Bindings = bindings,
        };
        return new ShaderStageResources(program, new ResourceSnapshot { Images = decal.Resources.Images, Buffers = bufferWords });
    }

    private static readonly BufferResourceInfo ReadBuffer = new(true, false, false, false, false, 4);
    private static readonly BufferResourceInfo WrittenBuffer = new(false, true, false, false, false, 4);

    [Fact]
    public void AFlushAfterEachOwnPixelDecalEndsNoPass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        RenderRecorder.TakeHeldReleases();
        for (var decal = 0; decal < 70; decal++)
        {
            DrawWith(Decal(GBuffer(FaceAddress)));
            Flush();
        }

        Assert.Equal(0, Releases);
        Assert.DoesNotContain("end_rendering", _host.Calls);
        Assert.False(_executor.TryHoldRelease() is false, "The last flush is still held.");
        var (held, refused, ended) = RenderRecorder.TakeHeldReleases();
        Assert.Equal(71, held);
        Assert.All(refused, count => Assert.Equal(0, count));
        Assert.All(ended, count => Assert.Equal(0, count));
    }

    [Fact]
    public void AnOwnPixelLoadAndOrdinaryDrawsAfterAHeldFlushKeepThePassOpen()
    {
        StoreOwnPixelAndFlush();
        DrawWith(OwnPixelLoad(GBuffer(FaceAddress)));
        AssertPassKeptOpen();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(OtherAddress)));
        AssertPassKeptOpen();
        DrawWith(DecalWith([ReadBuffer], [BufferDescriptor(OtherAddress, 4, 16)]));
        AssertPassKeptOpen();
    }

    [Fact]
    public void AFlushWithTheSwitchOffEndsThePass()
    {
        var initial = LiveSwitches.HoldOwnPixelReleases.Value;
        try
        {
            LiveSwitches.HoldOwnPixelReleases.SetNow(0);
            _host.OrdersOwnPixelImageAccesses = true;
            StoreOwnPixel(GBuffer(FaceAddress));
            Flush();
            Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
        }
        finally
        {
            LiveSwitches.HoldOwnPixelReleases.SetNow(initial);
        }
    }

    [Fact]
    public void AFlushOnAHostThatDoesNotOrderOwnPixelAccessesEndsThePass()
    {
        RenderRecorder.TakeHeldReleases();
        StoreOwnPixel(GBuffer(FaceAddress));
        Assert.False(_executor.TryHoldRelease());
        Flush();

        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
        Assert.Equal(1, RenderRecorder.TakeHeldReleases().Refused[(int)RenderRecorder.HoldRefusal.NotOwnPixel]);
    }

    [Fact]
    public void AFlushInALayeredPassEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        _host.RenderPassLayers = 6;
        StoreOwnPixel(GBuffer(FaceAddress));
        Flush();

        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
    }

    [Fact]
    public void AFlushAfterAStoreThatIsNotOwnPixelEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        StoreOwnPixel(GBuffer(FaceAddress));
        DrawWith(Decal(GBuffer(FaceAddress), ownPixel: false));
        _host.Calls.Clear();
        Flush();

        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
    }

    [Fact]
    public void AFlushBehindABufferStoreOfTheSameDrawEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        DrawWith(DecalWith([WrittenBuffer], [BufferDescriptor(OtherAddress, 4, 16)]));
        _host.Calls.Clear();
        Flush();

        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
    }

    // The draw before the flush read the bytes through a buffer: a store behind the flush must not reach them first.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFlushAfterADrawThatReadTheStoredBytesThroughABufferEndsThePass(bool inTheStoringDraw)
    {
        _host.OrdersOwnPixelImageAccesses = true;
        var reader = DecalWith([ReadBuffer], [BufferDescriptor(FaceAddress, 4, 16)]);
        if (!inTheStoringDraw)
        {
            DrawWith(Decal(GBuffer(FaceAddress)));
        }

        DrawWith(reader);
        Assert.DoesNotContain("end_rendering", _host.Calls);
        _host.Calls.Clear();
        Flush();

        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
    }

    [Fact]
    public void AFlushWithUnorderedVertexStoresInThePassEndsThePass()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        DrawWith(Decal(GBuffer(FaceAddress)), ImageStage(ShaderStageKind.Vertex, ImageResourceClass.Storage, read: false, written: true, Face(OtherAddress)));
        _host.Calls.Clear();
        Flush();

        Assert.Contains("end_rendering", _host.Calls);
    }

    [Fact]
    public void ASampleOfTheStoredImageAfterAHeldFlushEndsThePassFirst()
    {
        StoreOwnPixelAndFlush();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AnotherLayoutOfTheStoredImageAfterAHeldFlushEndsThePassFirst()
    {
        StoreOwnPixelAndFlush();
        DrawWith(ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: false, written: true, GBuffer(FaceAddress, width: 960), ownPixel: true));

        AssertReleasedBeforeTheDraw();
    }

    [Fact]
    public void AStoreToAnotherImageAfterAHeldFlushEndsThePassFirst()
    {
        AssertEndsTheHeldPass(Decal(GBuffer(ThirdAddress)), RenderRecorder.HoldRefusal.OtherImage);

        // Its own stores start a new set, which the next flush holds again.
        Assert.True(_executor.TryHoldRelease());
    }

    [Fact]
    public void AStoreThatIsNotOwnPixelAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(
            ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: false, written: true, GBuffer(FaceAddress)),
            RenderRecorder.HoldRefusal.NotOwnPixel);

    [Fact]
    public void ABufferOverTheStoredBytesAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(DecalWith([ReadBuffer], [BufferDescriptor(FaceAddress + 0x100, 4, 16)]), RenderRecorder.HoldRefusal.Buffer);

    [Fact]
    public void AVertexStageBufferOverTheStoredBytesAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(
            Stage(Program(ShaderStageKind.Pixel)), RenderRecorder.HoldRefusal.Buffer,
            Stage(Program(ShaderStageKind.Vertex, buffers: [ReadBuffer]), buffers: [BufferDescriptor(FaceAddress, 4, 16)]));

    [Fact]
    public void ABufferStoreAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(DecalWith([WrittenBuffer], [BufferDescriptor(OtherAddress, 4, 16)]), RenderRecorder.HoldRefusal.BufferStore);

    [Fact]
    public void AVertexStoreAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(
            Stage(Program(ShaderStageKind.Pixel)), RenderRecorder.HoldRefusal.VertexStore,
            Stage(Program(ShaderStageKind.Vertex, buffers: [WrittenBuffer]), buffers: [BufferDescriptor(OtherAddress, 4, 16)]));

    [Fact]
    public void ADeviceAddressReadAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(DecalWith([], [], deviceReads: true), RenderRecorder.HoldRefusal.DeviceAddress);

    [Fact]
    public void ABindlessHeapReadAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(DecalWith([], [], heapArrays: [1]), RenderRecorder.HoldRefusal.Heap);

    // Its image descriptor is all zero, which reads as no texture.
    [Fact]
    public void AnImageTableReadAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(DecalWith([], [], bindings: new BindingLayout { BindlessImageTableCount = 1 }), RenderRecorder.HoldRefusal.Heap);

    [Fact]
    public void AHeapReadNamedByTheLayoutAloneAfterAHeldFlushEndsThePassFirst() =>
        AssertEndsTheHeldPass(DecalWith([], [], bindings: new BindingLayout { UsesBindlessHeap = true }), RenderRecorder.HoldRefusal.Heap);

    [Fact]
    public void VerticesOverTheStoredBytesAfterAHeldFlushEndThePassFirst()
    {
        StoreOwnPixelAndFlush();
        _pipelines.Graphics = Programs(vertexBuffers: [new VertexInputBuffer(FaceAddress, 16, 64)]);
        _executor.DrawIndexed(1, Banks(), Indexed(3));

        AssertReleasedBeforeTheDraw();
        Assert.Equal(1, RenderRecorder.TakeHeldReleases().Ended[(int)RenderRecorder.HoldRefusal.VertexData]);
    }

    [Fact]
    public void AnAttachmentOverTheStoredBytesIsNotHeld()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        RenderRecorder.TakeHeldReleases();
        StoreOwnPixel(RegisterWords.Texture(ColorBase, GuestPixelFormat.Bits32UInt, 64, 64, tile: GuestTileMode.RenderTarget));
        Flush();

        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
        Assert.Equal(1, RenderRecorder.TakeHeldReleases().Refused[(int)RenderRecorder.HoldRefusal.Attachment]);
    }

    // The first store is ordered against what the draws before it read only as far as the guest ordered it; every later
    // store of the chain was behind the flush that ended the pass.
    [Fact]
    public void AFlushInAPassThatDrewBeforeTheFirstStoreEndsItAndTheNextPassIsHeld()
    {
        _host.OrdersOwnPixelImageAccesses = true;
        RenderRecorder.TakeHeldReleases();
        DrawWith(PixelStage(ImageResourceClass.Sampled, read: true, written: false, Face(FaceAddress)));
        DrawWith(Decal(GBuffer(FaceAddress)));
        Assert.DoesNotContain("end_rendering", _host.Calls);
        Flush();
        Assert.Equal(1, Releases);
        Assert.Equal(1, RenderRecorder.TakeHeldReleases().Refused[(int)RenderRecorder.HoldRefusal.EarlierDraws]);

        _host.Calls.Clear();
        DrawWith(Decal(GBuffer(FaceAddress)));
        Flush();
        DrawWith(Decal(GBuffer(FaceAddress)));
        Flush();
        Assert.DoesNotContain("end_rendering", _host.Calls);
        Assert.Equal(2, RenderRecorder.TakeHeldReleases().Held);
    }

    [Fact]
    public void ADispatchAfterAHeldFlushEndsThePassFirst()
    {
        StoreOwnPixelAndFlush();
        _pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute)));
        _executor.Dispatch(2, Banks(), 1, 1, 1, 0x41);

        var end = _host.Calls.IndexOf("end_rendering");
        Assert.True(end >= 0, string.Join(" | ", _host.Calls));
        Assert.Equal(FragmentBarrier, _host.Calls[end + 1]);
        Assert.True(_host.Calls.FindIndex(static call => call.StartsWith("dispatch", StringComparison.Ordinal)) > end, string.Join(" | ", _host.Calls));
        Assert.False(_executor.TryHoldRelease());
    }

    [Fact]
    public void AFlushAfterTheHostEndedThePassHoldsNothing()
    {
        StoreOwnPixelAndFlush();
        _host.EndRendering();
        _host.Calls.Clear();
        Flush();

        Assert.Empty(_host.Calls);
        Assert.False(_executor.TryHoldRelease());
    }

    // An executor in front of a sink knows of no pass. It answered "nothing to order" once, and every guest flush of the
    // Metal backend was lost; the owner of the sink asks the recorder behind it.
    [Fact]
    public void AnExecutorInFrontOfASinkDoesNotAnswerForTheOpenPass()
    {
        var executor = new RenderExecutor(_host, _pipelines, new DroppingSink());

        Assert.Throws<InvalidOperationException>(executor.ReleaseShaderWrites);
        Assert.Throws<InvalidOperationException>(() => executor.TryHoldRelease());
        Assert.Throws<InvalidOperationException>(() => executor.HasUnorderedStoresInOpenPass);
    }

    private sealed class DroppingSink : IResolvedCommandSink
    {
        public long NextSequence() => 0;

        public void Record(ResolvedDraw record)
        {
        }

        public void Record(ResolvedDispatch record)
        {
        }
    }
}
