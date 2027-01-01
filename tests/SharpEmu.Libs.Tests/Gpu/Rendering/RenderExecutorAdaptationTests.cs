// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// The draw paths kept beside the executor: solid clears, metadata-only quads, requested clears, retained draws.
[Collection(SchedulingStateCollection.Name)]
public sealed class RenderExecutorAdaptationTests : IDisposable
{
    private const uint FastClearBit = 1u << 13;
    private const uint DccEnabledBit = 1u << 28;
    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public RenderExecutorAdaptationTests() => _executor = new RenderExecutor(_host, _pipelines);

    public void Dispose() => _fatal.Dispose();

    private static BlendRegisters PremultipliedFill() => new() { Enable = true, ColorSourceFactor = 1, ColorDestinationFactor = 5, ColorFunction = 0 };

    private void WriteQuad(float left, float top, float right, float bottom)
    {
        var bytes = new byte[4 * 12];
        Span<(float X, float Y)> corners = [(left, top), (right, top), (left, bottom), (right, bottom)];
        for (var index = 0; index < 4; index++)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(index * 12), corners[index].X);
            BitConverter.TryWriteBytes(bytes.AsSpan((index * 12) + 4), corners[index].Y);
        }

        _host.WriteGuest(VertexBase, bytes);
    }

    [Fact]
    public void UnavailablePrograms_SkipTheDrawAfterTheTargetsAreBound()
    {
        _pipelines.Graphics = new GraphicsPrograms { Available = false };
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.Contains("bind_target 1", _host.Calls);
        Assert.Contains("reset_bindings", _host.Calls);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("begin_rendering", StringComparison.Ordinal));
        Assert.Empty(_pipelines.PipelineRequests);
    }

    [Fact]
    public void SolidClearPrograms_ClearTheBoundTargetsInsteadOfDrawing()
    {
        _pipelines.Graphics = Programs(solidClear: new SolidColorClear(0.25f, 0.5f, 0.75f, 1f));
        var banks = Banks();
        banks.Context.ColorTargets[1] = RegisterWords.Color(SecondColorBase, 64, 64);
        banks.Context.RenderTargetMask = 0xFF;
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.Contains("clear_targets 0,1 0.25,0.5,0.75,1", _host.Calls);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("acquire_color", StringComparison.Ordinal));
        Assert.Contains("reset_bindings", _host.Calls);
    }

    [Fact]
    public void SolidClearPrograms_WithoutColorTargets_DrawNormally()
    {
        _pipelines.Graphics = Programs(solidClear: new SolidColorClear(0f, 0f, 0f, 1f));
        var banks = Banks(withDepth: true);
        banks.Context.RenderTargetMask = 0;
        banks.Context.ColorTargets[0] = default;
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("clear_targets", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void FastClearEnabled_DoesNotRequestAClearForEitherTargetAcrossDraws()
    {
        var banks = Banks();
        var first = banks.Context.ColorTargets[0];
        banks.Context.ColorTargets[0] = first with { Info = first.Info | FastClearBit };
        banks.Context.ColorTargets[1] = RegisterWords.Color(SecondColorBase, 64, 64);
        banks.Context.RenderTargetMask = 0xFF;
        _executor.DrawAuto(1, banks, Auto(3));
        _host.EndRendering();
        _executor.DrawAuto(2, banks, Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("request_clear", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("clear_targets", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
        Assert.Equal(2, _host.BegunRenderings.Count);
        Assert.All(_host.BegunRenderings, rendering =>
        {
            Assert.False(rendering.ColorAttachments[0].IsClear);
            Assert.False(rendering.ColorAttachments[1].IsClear);
        });
    }

    [Fact]
    public void TargetWithoutTheFastClearBit_RequestsNoClear()
    {
        _executor.DrawAuto(1, Banks(), Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("request_clear", StringComparison.Ordinal));
    }

    private RegisterBanks MetadataQuadBanks()
    {
        var banks = Banks(PrimitiveTriangleStrip);
        var words = banks.Context.ColorTargets[0];
        banks.Context.ColorTargets[0] = words with { Info = words.Info | DccEnabledBit };
        banks.Context.BlendControls[0] = PremultipliedFill();
        _pipelines.Graphics = Programs(positionStream: new VertexPositionStream(VertexBase, 12, 0));
        WriteQuad(-1f, -1f, 1f, 1f);
        return banks;
    }

    [Fact]
    public void MetadataClearQuad_IsDroppedWithoutRecording()
    {
        var banks = MetadataQuadBanks();
        _executor.DrawAuto(1, banks, Auto(4));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("prepare_bindings", StringComparison.Ordinal));
        Assert.Contains("reset_bindings", _host.Calls);
        Assert.Equal(4, _host.GuestReads);
    }

    [Fact]
    public void MetadataClearQuad_ThatDoesNotCoverClipSpace_Draws()
    {
        var banks = MetadataQuadBanks();
        WriteQuad(-1f, -1f, 0.5f, 1f);
        _executor.DrawAuto(1, banks, Auto(4));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 4", StringComparison.Ordinal));
    }

    [Fact]
    public void MetadataClearQuad_WithANonZeroClearWord_Draws()
    {
        var banks = MetadataQuadBanks();
        banks.Context.ColorTargets[0] = banks.Context.ColorTargets[0] with { ClearWord1 = 1 };
        _executor.DrawAuto(1, banks, Auto(4));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 4", StringComparison.Ordinal));
    }

    [Fact]
    public void MetadataClearQuad_WithAnOrdinaryBlend_Draws()
    {
        var banks = MetadataQuadBanks();
        banks.Context.BlendControls[0] = new BlendRegisters { Enable = true, ColorSourceFactor = 4, ColorDestinationFactor = 5 };
        _executor.DrawAuto(1, banks, Auto(4));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 4", StringComparison.Ordinal));
    }

    [Fact]
    public void MetadataClearQuad_WithAnImageInThePixelProgram_Draws()
    {
        var banks = MetadataQuadBanks();
        _pipelines.Graphics = Programs(
            pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)])),
            positionStream: new VertexPositionStream(VertexBase, 12, 0));
        _executor.DrawAuto(1, banks, Auto(4));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 4", StringComparison.Ordinal));
    }

    private const ulong IndirectArguments = RecordingRenderHost.MemoryBase + 0x60_0000;

    private DrawAutoArguments IndirectAuto(uint count)
    {
        var bytes = new byte[16];
        BitConverter.TryWriteBytes(bytes.AsSpan(0), count);
        BitConverter.TryWriteBytes(bytes.AsSpan(4), 1u);
        _host.WriteGuest(IndirectArguments, bytes);
        return Auto(0, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = IndirectArguments };
    }

    // An indirect strip whose state may make it a metadata clear quad reads its count and positions on the CPU and is
    // dropped as a direct one is.
    [Fact]
    public void IndirectMetadataClearQuad_ReadsItsCountOnTheCpuAndIsDropped()
    {
        var banks = MetadataQuadBanks();
        _executor.DrawAuto(1, banks, IndirectAuto(4));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        Assert.Equal(1 + 4, _host.GuestReads);
    }

    // The same state with another count draws what it read, and a strip whose state cannot be a metadata clear quad (here
    // an ordinary blend, or no DCC) lets the GPU read its arguments.
    [Theory]
    [InlineData(6u, false, true, "draw 6")]
    [InlineData(4u, true, true, "draw_indirect")]
    [InlineData(4u, false, false, "draw_indirect")]
    public void IndirectStrip_ReadsItsCountOnlyWhenItMayBeAMetadataClearQuad(uint count, bool ordinaryBlend, bool dcc, string expected)
    {
        var banks = MetadataQuadBanks();
        if (ordinaryBlend)
        {
            banks.Context.BlendControls[0] = new BlendRegisters { Enable = true, ColorSourceFactor = 4, ColorDestinationFactor = 5 };
        }

        if (!dcc)
        {
            var words = banks.Context.ColorTargets[0];
            banks.Context.ColorTargets[0] = words with { Info = words.Info & ~DccEnabledBit };
        }

        _executor.DrawAuto(1, banks, IndirectAuto(count));

        Assert.Contains(_host.Calls, call => call.StartsWith(expected, StringComparison.Ordinal));
        Assert.Equal(expected == "draw_indirect" ? 0 : 1, _host.GuestReads);
    }

    private RegisterBanks TargetlessBanks()
    {
        var banks = Banks();
        banks.Context.RenderTargetMask = 0;
        banks.Context.ColorTargets[0] = default;
        banks.Context.ShaderInterface.DepthShaderControl = new DepthShaderControlRegisters { KillEnable = true };
        return banks;
    }

    [Fact]
    public void TargetlessDrawWithImages_IsRetainedWhenTheHostKeepsIt()
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)])));
        _executor.DrawIndexed(9, TargetlessBanks(), Indexed(6));

        Assert.Contains("retain_targetless 9", _host.Calls);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        var (_, _, arguments) = Assert.Single(_host.RetainedDraws);
        Assert.True(arguments.Indexed);
        Assert.Equal(6u, arguments.Indexed_.IndexCount);
    }

    [Fact]
    public void TargetlessDrawWithImages_DrawsWhenTheHostDeclines()
    {
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)])));
        _executor.DrawAuto(1, TargetlessBanks(), Auto(3));

        Assert.Contains("retain_targetless 1", _host.Calls);
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void TargetlessDrawThatWritesAStorageImage_IsNeverRetained()
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Storage, true)])));
        _executor.DrawAuto(1, TargetlessBanks(), Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    private RegisterBanks PixelStoreBanks()
    {
        var banks = Banks();
        banks.Context.RenderTargetMask = 0;
        banks.Context.ColorTargets[0] = default;
        banks.Context.ShaderInterface.DepthShaderControl = default;
        banks.Context.ScreenViewport.ScreenScissorLeft = 4;
        banks.Context.ScreenViewport.ScreenScissorTop = 2;
        banks.Context.ScreenViewport.ScreenScissorRight = 36;
        banks.Context.ScreenViewport.ScreenScissorBottom = 18;
        return banks;
    }

    [Fact]
    public void PixelProgramStoringToAnImage_DrawsWithoutAttachmentsOverTheScissor()
    {
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Storage, true)])));
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
        var rendering = Assert.Single(_host.BegunRenderings);
        Assert.Equal(0u, rendering.ColorAttachmentCount);
        Assert.True(rendering.RasterizesWithoutAttachments);
        Assert.Equal(36u, rendering.Width);
        Assert.Equal(18u, rendering.Height);
    }

    // The DB counts the samples of a draw without a target, and a query around it reads them (DB_COUNT_CONTROL.ZPASS_ENABLE
    // set, ZPASS_INCREMENT_DISABLE clear): the draw rasterizes over its scissor, at the samples of PA_SC_AA_CONFIG.
    [Theory]
    [InlineData(true, 0x100u, true)]
    [InlineData(true, 0x101u, false)]
    [InlineData(true, 0u, false)]
    [InlineData(false, 0x100u, false)]
    public void DrawWithoutATarget_RasterizesOnlyForTheQueryThatCountsIt(bool inQuery, uint countControl, bool drawn)
    {
        var banks = PixelStoreBanks();
        banks.Shader.Pixel.Address = 0;
        banks.Context.DepthCountControl = countControl;
        banks.Context.AntialiasingConfig.SampleCountLog2 = 2;
        _executor.DrawAuto(1, banks, Auto(3) with { InOcclusionQuery = inQuery });

        Assert.Equal(drawn, _host.Calls.Any(call => call.StartsWith("draw 3", StringComparison.Ordinal)));
        if (!drawn)
        {
            return;
        }

        var rendering = Assert.Single(_host.BegunRenderings);
        Assert.True(rendering.RasterizesWithoutAttachments);
        Assert.Equal((36u, 18u, 4u), (rendering.Width, rendering.Height, rendering.Samples));
    }

    [Fact]
    public void TargetlessDrawInsideAQuery_IsNeverRetained()
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)])));
        var banks = TargetlessBanks();
        banks.Context.DepthCountControl = 1u << 8;
        _executor.DrawAuto(1, banks, Auto(3) with { InOcclusionQuery = true });

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void PixelProgramWritingABuffer_DrawsAndIsNeverRetained()
    {
        _host.RetainTargetlessDraws = true;
        var written = new BufferResourceInfo(false, true, false, false, false, 4, 0);
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, buffers: [written], images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)]), buffers: [BufferDescriptor(VertexBase, 4, 16)]));
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void PixelStoreDrawWithoutAPixelShader_DrawsNothing()
    {
        var banks = PixelStoreBanks();
        banks.Shader.Pixel.Address = 0;
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Storage, true)])));
        _executor.DrawAuto(1, banks, Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
    }

    [Fact]
    public void PixelProgramWithoutStores_AndNoTarget_DrawsNothingAndIsNotRetained()
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel)));
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
    }

    // The registers of a targetless draw are not the bound pixel program's own: a program that cannot store is never
    // compiled with them.
    [Fact]
    public void PixelProgramWithoutStoreInstructions_AndNoTarget_IsNotCompiled()
    {
        _pipelines.PixelMayStore = false;
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));
        _executor.DrawAuto(2, PixelStoreBanks(), Auto(3));

        Assert.DoesNotContain(_pipelines.Calls, call => call.Contains("pixelActive=True", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
        Assert.Equal(1, _pipelines.PixelStoreQuestions);
    }

    // A title that streams its shaders puts another program at the address of one it unloaded.
    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 0)]
    public void AStoreProgramAtTheAddressOfOneWithoutStores_AndNoTarget_Draws(long contentEpoch, long registrations)
    {
        _pipelines.PixelMayStore = false;
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));

        _pipelines.PixelMayStore = true;
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Storage, true)])));
        _pipelines.ProgramState = new ProgramStateStamp(contentEpoch, 0, 0, registrations);
        _executor.DrawAuto(2, PixelStoreBanks(), Auto(3));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    // The buffer a draw stores to can be empty at the program's first draw and bound at the next.
    [Fact]
    public void AStoreProgramWhoseBufferWasEmptyAtItsFirstDraw_AndNoTarget_DrawsOnceItIsBound()
    {
        var written = new BufferResourceInfo(false, true, false, false, false, 4, 0);
        GraphicsPrograms WithBuffer(ulong address, uint records) =>
            Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, buffers: [written]), buffers: [BufferDescriptor(address, 4, records)]));

        _pipelines.Graphics = WithBuffer(0, 0);
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));

        _pipelines.Graphics = WithBuffer(VertexBase, 16);
        _executor.DrawAuto(2, PixelStoreBanks(), Auto(3));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void AStoreProgramThatWasNotAvailableAtItsFirstDraw_AndNoTarget_DrawsOnceItIs()
    {
        _pipelines.Graphics = new GraphicsPrograms(Programs().VertexInput, new PixelInputInfo()) { Available = false };
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));

        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Storage, true)])));
        _executor.DrawAuto(2, PixelStoreBanks(), Auto(3));

        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void PixelProgramSamplingOnly_AndNoTarget_DrawsNothing()
    {
        _pipelines.Graphics = Programs(pixelStage: Stage(Program(ShaderStageKind.Pixel, images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)])));
        _executor.DrawAuto(1, PixelStoreBanks(), Auto(3));

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void TargetlessDrawWithImagesAndBufferWrites_IsNeverRetained(bool vertexWrites, bool atomic)
    {
        _host.RetainTargetlessDraws = true;
        var written = new BufferResourceInfo(false, true, atomic, false, false, 4);
        var vertex = Stage(Program(ShaderStageKind.Vertex,
            buffers: vertexWrites ? [written] : []),
            buffers: vertexWrites ? [BufferDescriptor(VertexBase, 4, 16)] : []);
        var pixel = Stage(Program(ShaderStageKind.Pixel,
            images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)],
            buffers: vertexWrites ? [] : [written]),
            buffers: vertexWrites ? [] : [BufferDescriptor(VertexBase, 4, 16)]);
        _pipelines.Graphics = Programs(vertexStage: vertex, pixelStage: pixel);

        _executor.DrawAuto(1, TargetlessBanks(), Auto(3));

        Assert.Empty(_host.RetainedDraws);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("write_barrier ", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TargetlessDrawWithImagesAndDeviceAddressWrites_IsNeverRetained(bool vertexWritesDeviceAddresses)
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(
            vertexStage: Stage(Program(ShaderStageKind.Vertex,
                usesDeviceAddresses: vertexWritesDeviceAddresses, writesDeviceAddresses: vertexWritesDeviceAddresses)),
            pixelStage: Stage(Program(ShaderStageKind.Pixel,
                images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)],
                usesDeviceAddresses: !vertexWritesDeviceAddresses, writesDeviceAddresses: !vertexWritesDeviceAddresses)));

        _executor.DrawAuto(1, TargetlessBanks(), Auto(3));

        Assert.Empty(_host.RetainedDraws);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    // Reading through the device-address page table writes nothing, so the draw can wait.
    [Fact]
    public void TargetlessDrawWithImagesThatOnlyReadsDeviceAddresses_IsRetained()
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(
            vertexStage: Stage(Program(ShaderStageKind.Vertex, usesDeviceAddresses: true)),
            pixelStage: Stage(Program(ShaderStageKind.Pixel,
                images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)],
                usesDeviceAddresses: true)));

        _executor.DrawIndexed(9, TargetlessBanks(), Indexed(6));

        Assert.Contains("retain_targetless 9", _host.Calls);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("draw", StringComparison.Ordinal));
    }

    [Fact]
    public void TargetlessDrawWithImagesAndVertexImageWrites_IsNeverRetained()
    {
        _host.RetainTargetlessDraws = true;
        _pipelines.Graphics = Programs(
            vertexStage: Stage(Program(ShaderStageKind.Vertex,
                images: [new ImageResourceInfo(ImageResourceClass.Storage, true)])),
            pixelStage: Stage(Program(ShaderStageKind.Pixel,
                images: [new ImageResourceInfo(ImageResourceClass.Sampled, false)])));

        _executor.DrawAuto(1, TargetlessBanks(), Auto(3));

        Assert.Empty(_host.RetainedDraws);
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("retain_targetless", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw 3", StringComparison.Ordinal));
    }

    [Fact]
    public void ConsumedComputeProgram_RecordsNothing()
    {
        _pipelines.Compute = new ComputeProgram { Consumed = true };
        _executor.Dispatch(1, Banks(), 4, 1, 1, 0x1);

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("dispatch", StringComparison.Ordinal));
        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("prepare_bindings", StringComparison.Ordinal));
    }

    [Fact]
    public void UnavailableComputeProgram_SkipsTheDispatch()
    {
        _pipelines.Compute = new ComputeProgram { Available = false };
        _executor.Dispatch(1, Banks(), 4, 1, 1, 0x1);

        Assert.DoesNotContain(_host.Calls, call => call.StartsWith("dispatch", StringComparison.Ordinal));
        Assert.DoesNotContain(_pipelines.Calls, call => call.StartsWith("create_compute", StringComparison.Ordinal));
    }
}
