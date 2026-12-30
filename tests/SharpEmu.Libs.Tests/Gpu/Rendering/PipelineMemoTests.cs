// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.HLE.Diagnostics;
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

// PipelineMemoKey must hold everything a pipeline's description is filled from: a draw whose words are an earlier draw's takes
// that draw's pipeline (SHARPEMU_PIPELINE_MEMO), so an input that moved the description and not the words would draw with it.
[Collection(SchedulingStateCollection.Name)]
public sealed class PipelineMemoTests : IDisposable
{
    private const GpuSampleCount AllSamples =
        GpuSampleCount.Count1Bit | GpuSampleCount.Count2Bit | GpuSampleCount.Count4Bit | GpuSampleCount.Count8Bit;

    private static readonly AcceptingFormatSupport Formats = new();
    private static readonly RenderExecutor Resolver = new(new RecordingRenderHost(), new FakePipelineProvider(), strictDrawResources: false);

    private readonly FatalScope _fatal = new();
    private readonly int _memo = LiveSwitches.PipelineMemo.Value;

    public void Dispose()
    {
        LiveSwitches.PipelineMemo.SetNow(_memo);
        _fatal.Dispose();
    }

    private static Exception Fatal(string message) => new RenderExecutorFatalException(message);

    // One draw's inputs, as the recorder has them when it asks for a pipeline.
    private sealed class Inputs
    {
        public required RegisterBanks Banks { get; init; }
        public VertexInputInfo Vertex = RenderExecutorFixtures.Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]).VertexInput;
        public PixelInputInfo? Pixel = PixelInput(false, 9);
        public GpuPrimitiveTopology Topology = GpuPrimitiveTopology.TriangleList;
        public bool Restart;
        public bool DisableBlending;
        public ulong VertexProgram = 0x11;
        public ulong PixelProgram = 0x22;
        public GpuFormat ColorFormat = GpuFormat.R8G8B8A8Unorm;
        public GpuFormat DepthFormat = GpuFormat.D32SfloatS8Uint;
        public uint Samples = 1;

        public (PipelineMemoKey Words, GraphicsPipelineKey Key) Describe()
        {
            var context = Banks.Context;
            var resolutions = new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
            var slots = new uint[RenderingState.ColorAttachmentCapacity];
            var count = Resolver.ResolveColorTargets(context, resolutions, slots);
            var colors = new ColorTargetState[count];
            var rendering = new RenderingState { Samples = Samples, ColorAttachmentCount = (uint)count };
            for (var index = 0; index < count; index++)
            {
                colors[index] = new ColorTargetState(in resolutions[index], slots[index], new(1, (uint)index + 1));
                rendering.ColorAttachments[index] = new RenderingAttachment(default, ColorFormat, 0, 0, 0, 0, false, false, false, false, false);
            }

            var depth = default(DepthAttachmentState);
            if (DepthTargetResolver.Resolve(context, Formats, Fatal) is { } target)
            {
                depth.Target = target;
                rendering.DepthStencilAttachment = new RenderingAttachment(default, DepthFormat, 0, 0, 0, 0, false, true, false, true, false);
            }

            var description = ShaderPipelineCache.BuildGraphicsDescription(colors, in depth, Vertex, Pixel, context, in rendering, Topology,
                Restart, DisableBlending, new ShaderProgram(VertexProgram), new ShaderProgram(PixelProgram), AllSamples);
            return (PipelineMemoKey.Of(colors, in depth, Pixel, context, in rendering, Topology, Restart, DisableBlending, VertexProgram, PixelProgram),
                ShaderPipelineCache.KeyOf(description));
        }
    }

    private static PixelInputInfo PixelInput(bool sampleShading, byte outputMode)
    {
        var modes = new byte[8];
        Array.Fill(modes, outputMode);
        return new PixelInputInfo
        {
            InputCount = 1,
            SampleShading = sampleShading,
            TargetOutputModes = modes,
            Stage = Stage(new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, PixelColorExportMasks = 0xFF }),
        };
    }

    // Two colour targets, blending on, a depth and stencil target with both tests on: what is read only under them is read.
    private static RegisterBanks FullBanks()
    {
        var banks = Banks();
        var context = banks.Context;
        context.ColorTargets[1] = RegisterWords.Color(SecondColorBase, 64, 64);
        context.RenderTargetMask = 0xFF;
        context.ShaderInterface.ColorShaderMask = 0xFF;
        Array.Fill(context.ShaderInterface.TargetOutputModes, (byte)9);
        context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, stencilBase: StencilBase);
        // Stencil, depth and depth bounds tests, depth writes, both faces.
        RegisterWriteTable.WriteContextEntry(banks, ContextRegisterOffset.DbDepthControl, 0x0070_07FF, 0);
        // Both faces write the stencil: with a write mask of zero the operations have no effect and are not resolved.
        RegisterWriteTable.WriteContextEntry(banks, ContextRegisterOffset.DbStencilRefMask, 0x01FF_FF01, 0);
        RegisterWriteTable.WriteContextEntry(banks, ContextRegisterOffset.DbStencilRefMaskBack, 0x01FF_FF01, 0);
        for (var slot = 0; slot < 2; slot++)
        {
            context.BlendControls[slot] = new BlendRegisters { Enable = true, ColorSourceFactor = 4, ColorDestinationFactor = 5 };
        }

        return banks;
    }

    [Theory]
    [InlineData(0xFFFF_FFFFu)]
    [InlineData(0x0000_0000u)]
    [InlineData(0x1234_5678u)]
    [InlineData(0x4321_1235u)]
    [InlineData(0x0000_0001u)]
    [InlineData(0x3F00_0000u)]
    // DB_STENCIL_CONTROL with every operation ADD_CLAMP.
    [InlineData(0x0055_5555u)]
    public void EveryContextRegisterThatLeavesTheWordsAloneLeavesTheDescriptionAlone(uint value)
    {
        var (unchanged, moved) = (0, 0);
        for (var offset = 0u; offset < RegisterBankLayout.ContextRegisterCount; offset++)
        {
            var inputs = new Inputs { Banks = FullBanks() };
            var before = inputs.Describe();
            (PipelineMemoKey Words, GraphicsPipelineKey Key) after;
            try
            {
                RegisterWriteTable.WriteContextEntry(inputs.Banks, offset, value, tableAddress: 0);
                after = inputs.Describe();
            }
            catch (Exception exception) when (exception is RenderExecutorFatalException or SchedulerFatalException or ArgumentException or InvalidOperationException)
            {
                continue;
            }

            if (!before.Words.Same(in after.Words))
            {
                moved++;
                continue;
            }

            unchanged++;
            Assert.True(before.Key.Equals(after.Key), $"Context register 0x{offset:X3} = 0x{value:X8} moved the pipeline's description but not the memo's words.");
        }

        Assert.True(unchanged > 0x300, $"Only {unchanged} registers left the words alone.");
        Assert.True(moved > 0, "No register moved the words.");
    }

    // The full state is what it says: a register that is read only under a test nobody turned on would prove nothing.
    [Fact]
    public void TheFullStateTestsAndWritesTheStencilOnBothFaces()
    {
        var banks = FullBanks();
        RegisterWriteTable.WriteContextEntry(banks, ContextRegisterOffset.DbStencilControl, 0x0055_5555, 0);
        var state = DepthTargetResolver.Resolve(banks.Context, Formats, Fatal)!.Value.State;
        Assert.True(state.StencilTestEnabled && state.DepthBoundsTestEnabled && state.DepthTestEnabled && state.DepthWriteEnabled);
        Assert.NotEqual(StencilOperations.Default, state.FrontOperations);
        Assert.NotEqual(StencilOperations.Default, state.BackOperations);
        var before = new Inputs { Banks = FullBanks() }.Describe();
        var after = new Inputs { Banks = banks }.Describe();
        Assert.False(before.Key.Equals(after.Key));
        Assert.False(before.Words.Same(in after.Words));
    }

    public static TheoryData<string> OtherInputs() => new()
    {
        "vertex program", "pixel program", "no pixel stage", "sample shading", "pixel output modes", "topology", "restart", "blending",
        "color format", "depth format", "samples",
    };

    [Theory]
    [MemberData(nameof(OtherInputs))]
    public void EveryInputBesideTheRegistersMovesTheWords(string input)
    {
        var before = new Inputs { Banks = FullBanks() }.Describe();
        var changed = new Inputs { Banks = FullBanks() };
        switch (input)
        {
            case "vertex program": changed.VertexProgram = 0x12; break;
            case "pixel program": changed.PixelProgram = 0x23; break;
            case "no pixel stage": changed.Pixel = null; break;
            case "sample shading": changed.Pixel = PixelInput(true, 9); break;
            case "pixel output modes": changed.Pixel = PixelInput(false, 4); break;
            case "topology": changed.Topology = GpuPrimitiveTopology.TriangleStrip; break;
            case "restart": changed.Restart = true; break;
            case "blending": changed.DisableBlending = true; break;
            case "color format": changed.ColorFormat = GpuFormat.R16G16B16A16Sfloat; break;
            case "depth format": changed.DepthFormat = GpuFormat.D32Sfloat; break;
            case "samples": changed.Samples = 4; break;
            default: throw new InvalidOperationException(input);
        }

        Assert.False(before.Words.Same(changed.Describe().Words));
    }

    [Fact]
    public void AnotherVertexLayoutIsNotTheRememberedPipeline()
    {
        var words = new Inputs { Banks = FullBanks() }.Describe().Words;
        var memo = new PipelineMemo();
        var known = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]).VertexInput;
        memo.Keep(in words, words.Hash(), known, new PipelineHandle(1, 2, false));

        Assert.True(memo.TryFind(in words, words.Hash(), known, out var handle));
        Assert.Equal(new PipelineHandle(1, 2, false), handle);
        var stride = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 20, 4)]).VertexInput;
        Assert.False(memo.TryFind(in words, words.Hash(), stride, out _));
        Assert.False(memo.TryFind(in words, words.Hash(), Programs().VertexInput, out _));
    }

    // Two materials in turn over a recording host: how many pipelines the recorder asks its provider for.
    private static (FakePipelineProvider Pipelines, RenderExecutor Executor, RegisterBanks Banks) Recorder()
    {
        var host = new RecordingRenderHost { Scope = new DrawScopeToken(1, 1, 1), WideTargetReuse = true };
        var pipelines = new FakePipelineProvider { Graphics = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]) };
        return (pipelines, new RenderExecutor(host, pipelines), Banks());
    }

    private static void DrawAlternating(RenderExecutor executor, RegisterBanks banks, int draws)
    {
        for (var draw = 0; draw < draws; draw++)
        {
            // Blending on (bit 30) with other factors for every second draw.
            RegisterWriteTable.WriteContextEntry(banks, ContextRegisterOffset.CbBlend0Control, draw % 2 == 0 ? 0x4000_0001u : 0x4000_0504u, 0);
            executor.DrawIndexed((ulong)draw + 1, banks, Indexed(3));
        }
    }

    [Theory]
    [InlineData(0, 8)]
    [InlineData(1, 2)]
    [InlineData(2, 8)]
    public void AlternatingMaterialsAskForEachPipelineOnce(int mode, int requests)
    {
        LiveSwitches.PipelineMemo.SetNow(mode);
        var (pipelines, executor, banks) = Recorder();
        DrawAlternating(executor, banks, 8);
        Assert.Equal(requests, pipelines.PipelineRequests.Count);
    }

    // verify: the provider makes another pipeline of the same inputs.
    [Fact]
    public void VerifyNamesTheDrawWhosePipelineIsNotTheRememberedOne()
    {
        LiveSwitches.PipelineMemo.SetNow(2);
        var (pipelines, executor, banks) = Recorder();
        DrawAlternating(executor, banks, 4);
        pipelines.GraphicsHandle = new PipelineHandle(0xA2, 0xB1, false);
        var fatal = Assert.ThrowsAny<Exception>(() => DrawAlternating(executor, banks, 1));
        Assert.Contains("SHARPEMU_PIPELINE_MEMO=verify: the pipeline lookup of a draw differs", fatal.Message);
        Assert.Contains("packet=0x", fatal.Message);
    }

    // The memo's words were taken before another thread first used the LOD counters, the lookup read them after.
    [Fact]
    public void VerifyTellsTheLodLatchSetMeanwhileFromAnotherPipeline()
    {
        var latch = typeof(MipStatistics).GetField("s_titleUsesCounters", BindingFlags.Static | BindingFlags.NonPublic)!;
        var before = latch.GetValue(null);
        try
        {
            latch.SetValue(null, 0);
            LiveSwitches.PipelineMemo.SetNow(2);
            var (pipelines, executor, banks) = Recorder();
            DrawAlternating(executor, banks, 4);
            PipelineMemo.TakeReport();
            pipelines.OnCreateGraphics = () =>
            {
                pipelines.OnCreateGraphics = null;
                var thread = new Thread(() => MipStatistics.NoteTitleUsesCounters());
                thread.Start();
                thread.Join();
                pipelines.GraphicsHandle = new PipelineHandle(0xA2, 0xB1, false);
            };
            DrawAlternating(executor, banks, 1);
            Assert.Contains("verified=0,verify_raced=1)", PipelineMemo.TakeReport());
        }
        finally
        {
            latch.SetValue(null, before);
        }
    }
}
