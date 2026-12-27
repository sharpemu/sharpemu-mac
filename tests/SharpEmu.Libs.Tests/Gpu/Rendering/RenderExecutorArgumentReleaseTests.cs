// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ImageResourceClass = SharpEmu.Libs.Gpu.Rendering.ImageResourceClass;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// An indirect draw behind a deferred image store ends the render pass only when its record may lie in bytes the store
// wrote (RenderRecorder.FragmentWritesMayCover).
public sealed partial class RenderExecutorFragmentImageReadTests
{
    private const ulong ArgumentRecord = RecordingRenderHost.MemoryBase + 0x60_0000;
    private const string IndirectDraw = "draw_indexed_indirect";

    // A 256x256 image of 32-bit texels whose bytes hold the record.
    private static readonly uint[] OverTheRecord = Face(ArgumentRecord);

    private static ShaderStageResources ImageStore(uint[] descriptor, bool atomic = false, bool deviceStores = false, bool withShape = true) =>
        ImageStage(ShaderStageKind.Pixel, ImageResourceClass.Storage, read: atomic, written: true, descriptor, withShape, atomic, plain: !atomic,
            deviceStores: deviceStores);

    // The storing draws, which leave the pass open, then an indirect draw that stores nothing.
    private void DrawIndirectBehind(params ShaderStageResources[] stores)
    {
        foreach (var store in stores)
        {
            DrawWith(store);
        }

        Assert.DoesNotContain(_host.Calls, call => call == "end_rendering" || call == FragmentBarrier);
        _host.Calls.Clear();
        _pipelines.Graphics = Programs(vertexStage: Stage(Program(ShaderStageKind.Vertex)), pixelStage: Stage(Program(ShaderStageKind.Pixel)));
        _executor.DrawIndexed(7, Banks(), Indexed(40, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = ArgumentRecord });
    }

    private void AssertPassKeptOpenForTheIndirectDraw()
    {
        Assert.Contains(_host.Calls, static call => call.StartsWith(IndirectDraw, StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, static call => call == "end_rendering" || call == FragmentBarrier);
    }

    private void AssertReleasedBeforeTheIndirectDraw()
    {
        var end = _host.Calls.IndexOf("end_rendering");
        Assert.True(end >= 0, string.Join(" | ", _host.Calls));
        Assert.Equal(FragmentBarrier, _host.Calls[end + 1]);
        Assert.True(_host.Calls.FindIndex(static call => call.StartsWith(IndirectDraw, StringComparison.Ordinal)) > end, string.Join(" | ", _host.Calls));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndirectDrawWhoseRecordLiesBesideTheStoredImageKeepsThePassOpen(bool atomic)
    {
        DrawIndirectBehind(ImageStore(Face(FaceAddress), atomic));
        AssertPassKeptOpenForTheIndirectDraw();

        // The stores still pend: the guest's flush ends the pass.
        _host.Calls.Clear();
        Flush();
        Assert.Equal(["end_rendering", FragmentBarrier], _host.Calls);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIndirectDrawWhoseRecordMayLieInTheStoredImageEndsThePassFirst(bool atomic)
    {
        DrawIndirectBehind(ImageStore(OverTheRecord, atomic));
        AssertReleasedBeforeTheIndirectDraw();
    }

    // Every store of the pass counts, not the last draw's.
    [Fact]
    public void AnEarlierDrawsStoreOverTheRecordEndsThePassFirst()
    {
        DrawIndirectBehind(ImageStore(OverTheRecord), ImageStore(Face(OtherAddress)));
        AssertReleasedBeforeTheIndirectDraw();
    }

    [Fact]
    public void AStoredImageWithUnknownBytesEndsThePassBeforeAnIndirectDraw()
    {
        DrawIndirectBehind(ImageStore(Face(FaceAddress), withShape: false));
        AssertReleasedBeforeTheIndirectDraw();
    }

    [Fact]
    public void AnAtomicallyUpdatedImageWithUnknownBytesEndsThePassBeforeAnIndirectDraw()
    {
        // Its descriptor is missing, its shape is known: only the atomic update is unresolved.
        var update = ImageStore(Face(FaceAddress), atomic: true);
        DrawIndirectBehind(new ShaderStageResources(update.Program, new ResourceSnapshot { Images = [] }));
        AssertReleasedBeforeTheIndirectDraw();
    }

    [Fact]
    public void AStoreThroughADeviceAddressBesideAnImageStoreEndsThePassBeforeAnIndirectDraw()
    {
        DrawIndirectBehind(ImageStore(Face(FaceAddress), deviceStores: true));
        AssertReleasedBeforeTheIndirectDraw();
    }

    // The descriptor of a table slot is null: it must not read as an image that stores nowhere.
    [Fact]
    public void AStoreThroughAnImageTableEndsThePassBeforeAnIndirectDraw()
    {
        var store = ImageStore(new uint[8]);
        store.Program!.Resources!.Info.Images[0].BindlessSlot = 0;
        DrawIndirectBehind(store);
        AssertReleasedBeforeTheIndirectDraw();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheBuffersACalledProgramStoresToEndThePassBeforeAnIndirectDraw(bool written)
    {
        DrawIndirectBehind(ImageStore(Face(FaceAddress)) with { CallRecordRanges = [new DeviceAddressRange(0, OtherAddress, 64, true, written)] });
        if (written)
        {
            AssertReleasedBeforeTheIndirectDraw();
        }
        else
        {
            AssertPassKeptOpenForTheIndirectDraw();
        }
    }

    [Theory]
    [InlineData(ArgumentRecord, true)]
    [InlineData(OtherAddress, false)]
    public void ABufferStoreOfAnImageStoringDrawIsComparedToo(ulong buffer, bool ends)
    {
        DrawIndirectBehind(DecalWith([WrittenBuffer], [BufferDescriptor(buffer, 4, 16)]));
        if (ends)
        {
            AssertReleasedBeforeTheIndirectDraw();
        }
        else
        {
            AssertPassKeptOpenForTheIndirectDraw();
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithoutTheRangesEveryImageStoreEndsThePassBeforeAnIndirectDraw(bool imageReadsNoted)
    {
        var initial = LiveSwitches.ArgumentsBesideImageStores.Value;
        try
        {
            RenderRecorder.ReleaseForImageReads = imageReadsNoted;
            LiveSwitches.ArgumentsBesideImageStores.SetNow(imageReadsNoted ? 0 : 1);
            DrawIndirectBehind(ImageStore(Face(FaceAddress)));
            AssertReleasedBeforeTheIndirectDraw();
        }
        finally
        {
            LiveSwitches.ArgumentsBesideImageStores.SetNow(initial);
        }
    }

    // One recorded draw reads every record of a run: the image holds the third alone.
    [Theory]
    [InlineData(ArgumentRecord - 0x10000 - 0x40000, 0x10000u, false)]
    [InlineData(ArgumentRecord + 0x10000, 0x10000u, true)]
    [InlineData(ArgumentRecord + 0x10000, 0x8000u, false)]
    public void ARunOfIndirectDrawsIsComparedUpToItsLastRecord(ulong stored, uint lastRecord, bool ends)
    {
        _host.ShareIndexedBindings = true;
        DrawWith(ImageStore(Face(stored)));
        _host.Calls.Clear();
        _pipelines.Graphics = Programs();
        var arguments = Indexed(40, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = ArgumentRecord };
        _executor.DrawIndexedCore(7, Banks(), in arguments, offsets: [0u, 20u, lastRecord]);

        Assert.Equal(3, _host.Calls.Count(static call => call.StartsWith(IndirectDraw, StringComparison.Ordinal)));
        if (ends)
        {
            AssertReleasedBeforeTheIndirectDraw();
        }
        else
        {
            AssertPassKeptOpenForTheIndirectDraw();
        }
    }
}
