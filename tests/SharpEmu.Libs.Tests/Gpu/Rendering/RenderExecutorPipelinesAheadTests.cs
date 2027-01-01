// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// The pipeline RenderExecutor.StartPipelineAhead starts for a queued draw is the one the draw then asks for, and looking
// at it changes nothing for the draw.
[Collection(SchedulingStateCollection.Name)]
public sealed class RenderExecutorPipelinesAheadTests : IDisposable
{
    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();

    public RenderExecutorPipelinesAheadTests() => _executor = new RenderExecutor(_host, _pipelines);

    public void Dispose() => _fatal.Dispose();

    private static RegisterBanks With(RegisterBanks banks, Action<ContextRegisters, UserConfigRegisters> change)
    {
        change(banks.Context, banks.UserConfig);
        return banks;
    }

    public static TheoryData<string> Shapes => ["colour", "two targets", "depth", "depth and stencil", "stencil only", "depth only", "no pixel", "samples",
        "half float", "strip", "rectangles", "strip restart", "fan", "blend off", "one-sample colour through temporaries",
        "one-sample colour mixed by the device", "one-sample colour over a stand-in",
        "one-sample colour that is the same at one sample", "two-sample id beside one-sample colour"];

    private static RegisterBanks OneSampleColour() =>
        With(Banks(), (context, _) => context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, samplesLog2: 1));

    // A checkerboard G-buffer: slot 7 takes the object id with the depth target's two samples, slot 0 one-sample color.
    private static RegisterBanks IdTarget() => With(OneSampleColour(), (context, _) =>
    {
        context.ColorTargets[7] = RegisterWords.Color(RecordingRenderHost.MemoryBase + 0x40_0000, 64, 64, GuestTileMode.RenderTarget,
            samplesLog2: 1, fragmentsLog2: 1, layout: ChannelLayout.Bits32, type: ChannelType.UInt);
        context.RenderTargetMask = 0xF000_000F;
        context.ShaderInterface.TargetOutputModes[0] = 4;
        context.ShaderInterface.DrawPayloadControl = 1;
    });

    // What the draw itself refuses starts nothing: the draw reports it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TargetsTheDrawRefusesStartNothing(bool moreColourSamplesThanDepth)
    {
        var banks = IdTarget();
        _pipelines.Graphics = Programs(pixelStage: Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, PixelColorExportMasks = 0xF }));
        _host.SupportsMixedColorSamples = moreColourSamplesThanDepth;
        if (moreColourSamplesThanDepth)
        {
            banks.Context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64);
        }

        Assert.Equal(PipelineAheadResult.Targets, _executor.StartPipelineAhead(banks, _pipelines.Graphics, indexed: true, indexTypeAndSize: 0, distance: 7));
        Assert.Empty(_pipelines.AheadPipelines);
        Assert.Throws<RenderExecutorFatalException>(() => _executor.DrawIndexed(1, banks, Indexed(6)));
    }

    private RegisterBanks Shape(string shape)
    {
        switch (shape)
        {
            case "colour": return Banks();
            case "two targets":
                return With(Banks(), (context, _) =>
                {
                    context.ColorTargets[1] = RegisterWords.Color(SecondColorBase, 64, 64, layout: ChannelLayout.Bits16_16_16_16, type: ChannelType.Float);
                    context.RenderTargetMask = 0xFF;
                    context.ShaderInterface.ColorShaderMask = 0xFF;
                });
            case "depth": return Banks(withDepth: true);
            case "depth and stencil":
                return With(Banks(), (context, _) => context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, stencilBase: StencilBase));
            case "stencil only":
                return With(Banks(), (context, _) =>
                    context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, stencilBase: StencilBase, depthTest: false, depthWrite: false));
            case "depth only":
                return With(Banks(withDepth: true, withPixel: false), (context, _) =>
                {
                    context.ColorTargets[0] = default;
                    context.RenderTargetMask = 0;
                });
            case "no pixel": return Banks(withDepth: true, withPixel: false);
            case "samples":
                return With(Banks(), (context, _) =>
                {
                    context.ColorTargets[0] = RegisterWords.Color(ColorBase, 64, 64, tile: GuestTileMode.RenderTarget, samplesLog2: 2, fragmentsLog2: 2);
                    context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, samplesLog2: 2);
                });
            case "one-sample colour through temporaries": return OneSampleColour();
            case "one-sample colour mixed by the device":
                _host.SupportsMixedAttachmentSamples = true;
                return OneSampleColour();
            case "one-sample colour over a stand-in":
                _host.SupportsMixedDepthSamples = true;
                return OneSampleColour();
            case "one-sample colour that is the same at one sample":
                _host.StandsInWhereSame = true;
                return With(OneSampleColour(), (context, _) =>
                    context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, samplesLog2: 1, depthWrite: false));
            case "two-sample id beside one-sample colour":
                _host.SupportsMixedColorSamples = true;
                _pipelines.Graphics = Programs(pixelStage: Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, PixelColorExportMasks = 0xF }));
                return IdTarget();
            case "half float":
                return With(Banks(), (context, _) =>
                    context.ColorTargets[0] = RegisterWords.Color(ColorBase, 64, 64, layout: ChannelLayout.Bits16_16_16_16, type: ChannelType.Float));
            case "strip": return Banks(PrimitiveTriangleStrip);
            case "rectangles": return Banks(PrimitiveRectangleList);
            case "strip restart":
                return With(Banks(PrimitiveTriangleStrip), (context, user) =>
                {
                    user.PrimitiveResetControl = 1;
                    context.PrimitiveResetIndex = 0xFFFF;
                });
            case "fan": return Banks(5);
            default:
                _pipelines.Graphics = new GraphicsPrograms
                {
                    Vertex = new ShaderProgram(0x31),
                    Pixel = new ShaderProgram(0x32),
                    VertexInput = _pipelines.Graphics.VertexInput,
                    PixelInput = _pipelines.Graphics.PixelInput,
                    DisableBlending = true,
                };
                return Banks();
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ThePipelineStartedAheadIsTheOneTheDrawAsksFor(string shape)
    {
        var banks = Shape(shape);
        var programs = _pipelines.Graphics;

        Assert.Equal(PipelineAheadResult.Started, _executor.StartPipelineAhead(banks, programs, indexed: true, indexTypeAndSize: 0, distance: 7));
        // Looking at the draw touched no target, binding or image.
        Assert.DoesNotContain(_host.Calls, call => !call.StartsWith("is_metadata", StringComparison.Ordinal));
        Assert.Empty(_pipelines.AskedPipelines);

        _executor.DrawIndexed(1, banks, Indexed(6));
        var asked = Assert.Single(_pipelines.AskedPipelines);
        Assert.Equal([(asked, 7)], _pipelines.AheadPipelines);
    }

    // The worker looks ahead from inside another draw, between that draw's targets and its pipeline: its targets, state
    // and pipeline stay its own.
    [Fact]
    public void LookingAheadFromInsideADrawLeavesThatDrawAsItWas()
    {
        var running = Shape("two targets");
        var queued = Shape("samples");
        // The same draw on an executor nobody looks ahead in.
        var aloneHost = new RecordingRenderHost();
        var alonePipelines = new FakePipelineProvider();
        new RenderExecutor(aloneHost, alonePipelines).DrawIndexed(1, running, Indexed(6));

        var looked = 0;
        _pipelines.BeforeGraphicsResolve = _ =>
        {
            looked++;
            Assert.Equal(PipelineAheadResult.Started, _executor.StartPipelineAhead(queued, _pipelines.Graphics, true, 0, 1));
        };
        _executor.DrawIndexed(1, running, Indexed(6));

        Assert.Equal(1, looked);
        Assert.Single(alonePipelines.AskedPipelines);
        Assert.Equal(alonePipelines.AskedPipelines, _pipelines.AskedPipelines);
        Assert.Contains(aloneHost.Calls, Records);
        Assert.Equal(aloneHost.Calls.Where(Records), _host.Calls.Where(Records));

        static bool Records(string call) => call.StartsWith("draw", StringComparison.Ordinal) ||
            call.StartsWith("bind_target", StringComparison.Ordinal) || call.StartsWith("acquire_", StringComparison.Ordinal);
    }

    // A draw that makes no pipeline of its own, or one this look cannot tell, starts nothing.
    [Theory]
    [InlineData("unavailable", PipelineAheadResult.NoPrograms)]
    [InlineData("solid clear", PipelineAheadResult.Kind)]
    [InlineData("resolve", PipelineAheadResult.Kind)]
    [InlineData("nothing to draw to", PipelineAheadResult.Kind)]
    [InlineData("mixed samples", PipelineAheadResult.Targets)]
    [InlineData("refused registers", PipelineAheadResult.Refused)]
    public void ADrawWithoutAPipelineOfItsOwnStartsNothing(string kind, PipelineAheadResult expected)
    {
        var banks = Banks();
        var programs = _pipelines.Graphics;
        switch (kind)
        {
            case "unavailable": programs = new GraphicsPrograms { Available = false }; break;
            case "solid clear": programs = Programs(solidClear: new SolidColorClear(0, 0, 0, 1)); break;
            case "resolve": banks.Context.ColorControl = banks.Context.ColorControl with { Mode = 3 }; break;
            case "nothing to draw to":
                banks = Banks(withPixel: false);
                banks.Context.ColorTargets[0] = default;
                break;
            case "mixed samples":
                banks.Context.ColorTargets[1] = RegisterWords.Color(SecondColorBase, 64, 64, tile: GuestTileMode.RenderTarget, samplesLog2: 2, fragmentsLog2: 2);
                banks.Context.RenderTargetMask = 0xFF;
                banks.Context.ShaderInterface.ColorShaderMask = 0xFF;
                break;
            default:
                banks.UserConfig.PrimitiveResetControl = 0x80;
                break;
        }

        Assert.Equal(expected, _executor.StartPipelineAhead(banks, programs, indexed: true, indexTypeAndSize: 0, distance: 1));
        Assert.Empty(_pipelines.AheadPipelines);
    }

    // A queued dispatch's pipeline is started by its program, unless it is known already or the host may do the dispatch
    // itself as a fill. Telling so reads no guest memory: a read on the worker can commit work or drain the queue.
    [Theory]
    [InlineData("plain", PipelineAheadResult.Started)]
    [InlineData("indirect", PipelineAheadResult.Started)]
    [InlineData("known", PipelineAheadResult.Compiling)]
    [InlineData("fill", PipelineAheadResult.Kind)]
    [InlineData("loaded fill", PipelineAheadResult.Kind)]
    [InlineData("constant fill kernel", PipelineAheadResult.Kind)]
    [InlineData("bounded fill kernel", PipelineAheadResult.Kind)]
    [InlineData("bounded copy kernel", PipelineAheadResult.Kind)]
    [InlineData("consumed", PipelineAheadResult.Kind)]
    [InlineData("unavailable", PipelineAheadResult.NoPrograms)]
    public void AQueuedDispatchStartsItsPipelineWhenItWillAskForOne(string kind, PipelineAheadResult expected)
    {
        var program = ComputeProgram();
        var filled = new BufferResourceInfo(Read: false, Written: true, Atomic: false, Formatted: true, Scalar: false, MaxByteExtent: 4);
        switch (kind)
        {
            case "known": _pipelines.KnownCompute = PipelineAheadResult.Compiling; break;
            case "fill":
                program = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: [filled], constantStore: 0x1234u),
                    buffers: [BufferDescriptor(ColorBase, 4, 64, format: BufferDescriptorWords.Format32UInt)]));
                break;
            case "loaded fill":
                var value = new BufferResourceInfo(Read: true, Written: false, Atomic: false, Formatted: false, Scalar: true, MaxByteExtent: 4);
                program = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: [value, filled]),
                    buffers: [BufferDescriptor(RecordingRenderHost.MemoryBase, 0, 1), BufferDescriptor(ColorBase, 4, 64, format: BufferDescriptorWords.Format32UInt)]));
                break;
            case "constant fill kernel": program = Kernel(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, ConstantFill = new ConstantFill(0, 0, 4) }); break;
            case "bounded fill kernel": program = Kernel(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, BoundedFill = new BoundedFill(0, default!, null, 0, null, [], false) }); break;
            case "bounded copy kernel": program = Kernel(new ShaderProgramInfo { Stage = ShaderStageKind.Compute, BoundedCopy = new BoundedCopy(0, default!, default!, [], []) }); break;
            case "consumed": program = new ComputeProgram { Program = program.Program, Input = program.Input, Consumed = true }; break;
            case "unavailable": program = new ComputeProgram { Program = program.Program, Input = program.Input, Available = false }; break;
        }

        Assert.Equal(expected, _executor.StartComputePipelineAhead(program, 1, 1, 1, RenderExecutor.DispatchMayOverlapBit,
            kind == "indirect" ? ColorBase : 0, distance: 3));
        Assert.Equal(expected == PipelineAheadResult.Started ? [(program.Program.Id, 3)] : [], _pipelines.AheadComputePipelines);
        Assert.Empty(_host.Calls);
        Assert.Equal(0, _host.GuestReads);

        static ComputeProgram Kernel(ShaderProgramInfo info) => ComputeProgram(Stage(info));
    }
}
