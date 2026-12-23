// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// A dispatch whose program stores one value in every texel (ImageFillDetector) is offered to the host as a clear of the
// texels its threads cover, and runs as written when the host, or the dispatch itself, does not fit.
[Collection(SchedulingStateCollection.Name)]
public sealed class RenderExecutorImageFillTests : IDisposable
{
    private const ulong Constants = RecordingRenderHost.MemoryBase + 0x72_0000;

    private readonly RecordingRenderHost _host = new() { ImageFillAccepted = true };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public RenderExecutorImageFillTests() => _executor = new RenderExecutor(_host, _pipelines);

    public void Dispose() => _fatal.Dispose();

    private static readonly ImageResourceInfo Stored = new(ImageResourceClass.Storage, Written: true);

    // The program of ImageFillDetectorTests.ArrayFromConstantBuffer, as detected.
    private static ImageFill ArrayFill(uint shift = 3) => new(
        [new ImageFillAxis(12, shift, 0), new ImageFillAxis(13, shift, 1), new ImageFillAxis(14, 0, null)],
        [.. Enumerable.Range(0, 4).Select(static dword =>
            new ImageFillComponent(0, new FillWord(FillWordSource.BufferResource, 8, 0, dword * 4)))]);

    private void Configure(ImageFill fill, uint threadsX = 8, uint threadsY = 8, uint threadsZ = 1, int workgroupRegister = 12,
        bool groupIdZ = true, int threadIdCount = 2, uint constantRecords = 1, ulong constants = Constants, params ImageResourceInfo[] images)
    {
        _host.WriteGuest(Constants, [.. new[] { 1f, 0.5f, 0.25f, 0f }.SelectMany(BitConverter.GetBytes)]);
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Hash = 0xF444, ImageFill = fill, UserDataCount = 12,
            Images = images.Length != 0 ? images : [Stored],
        };
        uint[] userData = [.. new uint[8], .. BufferDescriptor(constants, 16, constantRecords, format: 0)];
        _pipelines.Compute = new ComputeProgram
        {
            Program = new ShaderProgram(0x33),
            Input = new ComputeInputInfo
            {
                ThreadsX = threadsX, ThreadsY = threadsY, ThreadsZ = threadsZ, GroupIdX = true, GroupIdY = true, GroupIdZ = groupIdZ,
                ThreadIdCount = threadIdCount, WaveSize = 64, WorkgroupRegister = workgroupRegister,
                Stage = new ShaderStageResources(program, new ResourceSnapshot { Images = [.. program.Images.Select(static _ => new uint[8])], UserData = userData }),
            },
        };
    }

    private void AssertRanAsWritten()
    {
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("image_fill", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("dispatch", StringComparison.Ordinal));
    }

    [Fact]
    public void AFillTheHostTakesRecordsNoDispatch()
    {
        Configure(ArrayFill());
        _executor.Dispatch(1, Banks(), 16, 4, 2, 0x41);

        Assert.Contains("image_fill 128x32x2 3F800000,3F000000,3E800000,00000000", _host.Calls);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("dispatch", StringComparison.Ordinal));
        Assert.Contains("reset_bindings", _host.Calls);
    }

    [Fact]
    public void AFillTheHostRefusesRunsAsWritten()
    {
        _host.ImageFillAccepted = false;
        Configure(ArrayFill());
        _executor.Dispatch(1, Banks(), 16, 4, 1, 0x41);

        Assert.Contains("image_fill 128x32x1 3F800000,3F000000,3E800000,00000000", _host.Calls);
        Assert.Contains("dispatch 16 4 1", _host.Calls);
    }

    [Fact]
    public void ThreadDimensionsCoverExactlyTheDispatchedThreads()
    {
        Configure(ArrayFill());
        _executor.Dispatch(1, Banks(), 100, 30, 1, 0x61);

        Assert.Contains("image_fill 100x30x1 3F800000,3F000000,3E800000,00000000", _host.Calls);
    }

    // As the hardware's load of a dword past the end of its buffer.
    [Fact]
    public void AConstantPastItsBufferIsZero()
    {
        Configure(ArrayFill(), constantRecords: 0);
        _executor.Dispatch(1, Banks(), 4, 4, 1, 0x41);

        Assert.Contains("image_fill 32x32x1 00000000,00000000,00000000,00000000", _host.Calls);
    }

    [Fact]
    public void ATextureWithoutLayersIsOneLayerHoweverManyGroupsStoreIt()
    {
        Configure(new ImageFill(ArrayFill().Axes[..2], ArrayFill().Components));
        _executor.Dispatch(1, Banks(), 4, 4, 3, 0x41);

        Assert.Contains("image_fill 32x32x1 3F800000,3F000000,3E800000,00000000", _host.Calls);
    }

    [Theory]
    [InlineData("groups of another size")]
    [InlineData("group ids in other registers")]
    [InlineData("a layer id the dispatch does not give")]
    [InlineData("threads in depth")]
    [InlineData("a thread id the dispatch does not give")]
    [InlineData("constants that cannot be read")]
    [InlineData("an image it also reads")]
    [InlineData("two images")]
    public void ADispatchTheProgramDoesNotCountInRunsAsWritten(string difference)
    {
        switch (difference)
        {
            case "groups of another size": Configure(ArrayFill(), threadsX: 16); break;
            case "group ids in other registers": Configure(ArrayFill(), workgroupRegister: 11); break;
            case "a layer id the dispatch does not give": Configure(ArrayFill(), groupIdZ: false); break;
            case "threads in depth": Configure(ArrayFill(), threadsZ: 2); break;
            case "a thread id the dispatch does not give": Configure(ArrayFill(), threadIdCount: 1); break;
            case "constants that cannot be read": Configure(ArrayFill(), constants: 0x7F_0000_0000); break;
            case "an image it also reads": Configure(ArrayFill(), images: [new ImageResourceInfo(ImageResourceClass.Sampled, Written: false)]); break;
            default: Configure(ArrayFill(), images: [Stored, Stored]); break;
        }

        _executor.Dispatch(1, Banks(), 4, 4, 1, 0x41);
        AssertRanAsWritten();
    }

    // The third component is one the GPU has yet to write: nothing waits for it.
    [Fact]
    public void AComponentTheGpuHasYetToWriteRunsAsWritten()
    {
        _host.NotLandedYet = static address => address == Constants + 8;
        Configure(ArrayFill());
        _executor.Dispatch(1, Banks(), 4, 4, 1, 0x41);
        AssertRanAsWritten();
        Assert.Equal(2, _host.GuestReads);
    }

    [Fact]
    public void AHostThatTakesNoFillsHasNothingReadForThem()
    {
        _host.TakesImageFills = false;
        Configure(ArrayFill());
        _executor.Dispatch(1, Banks(), 4, 4, 1, 0x41);
        AssertRanAsWritten();
        Assert.Equal(0, _host.GuestReads);
    }

    // Past its user data a program's registers hold the group ids: a component moved from one is another value in each group.
    [Fact]
    public void AComponentThatIsAGroupIdRunsAsWritten()
    {
        var fill = ArrayFill();
        fill.Components[1] = new ImageFillComponent(0, new FillWord(FillWordSource.UserData, 13, 0, 0));
        Configure(fill);
        _executor.Dispatch(1, Banks(), 4, 4, 1, 0x41);
        AssertRanAsWritten();
    }
}
