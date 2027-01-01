// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>What looking at one queued draw's or dispatch's pipeline came to (RenderExecutor.StartPipelineAhead).</summary>
public enum PipelineAheadResult : byte
{
    /// <summary>Its compile was started.</summary>
    Started,
    /// <summary>Its compile was already running, or done and not taken yet.</summary>
    Compiling,
    /// <summary>The pipeline cache has it.</summary>
    Built,
    /// <summary>Its programs are not resolved yet: the draw is looked at again.</summary>
    Unresolved,
    /// <summary>The draw expects to repeat the one before it, so no resolution was queued for it.</summary>
    Repeat,
    /// <summary>Its resolution was abandoned, or found no programs.</summary>
    NoPrograms,
    /// <summary>The draw takes its programs with other inputs than its resolution had.</summary>
    Inputs,
    /// <summary>
    /// Not an ordinary draw (a metadata operation, a copy, a clear, a tessellated draw, nothing to draw), or a dispatch the
    /// host may do itself as a fill, copy or clear.
    /// </summary>
    Kind,
    /// <summary>Its targets do not make a pass this host draws in one piece.</summary>
    Targets,
    /// <summary>It was compiled ahead before and no draw took it, so it is not again.</summary>
    Unwanted,
    /// <summary>Its registers hold something the draw itself will report, or the host starts nothing.</summary>
    Refused,
    Count,
}

// The pipeline of a draw still in the queue, compiled ahead while the GPU worker waits for another compile.
public sealed partial class RenderExecutor
{
    // The state of the draw looked at. Its own: the worker looks ahead from inside another draw, whose record, target
    // layout and scratch arrays must stay as they are.
    private DrawState _aheadState = DrawState.Create();
    private readonly ColorTargetResolution[] _aheadColors = new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
    private readonly uint[] _aheadSlots = new uint[RenderingState.ColorAttachmentCapacity];

    // Stands for the image a target will have: only its validity is asked for.
    private static readonly ResourceSlotIdentifier AheadImage = new(0, 1);

    /// <summary>
    /// Starts the compile of the pipeline a queued draw will ask for, from its registers and its resolved programs alone.
    /// It derives the pipeline key as the draw will (DrawIndexedCore, DrawAutoCore, RenderRecorder.AcquireAttachments) and
    /// changes nothing the draw or the one running now reads. The draw still derives its own key: a wrong answer here
    /// costs an unused compile, never another picture. GPU worker only.
    /// </summary>
    /// <param name="distance">How many queue items after the one running now the draw runs.</param>
    internal PipelineAheadResult StartPipelineAhead(RegisterBanks banks, GraphicsPrograms programs, bool indexed, uint indexTypeAndSize,
        int distance)
    {
        try
        {
            return GpuFatal.Speculatively(() => StartPipelineAheadCore(banks, programs, indexed, indexTypeAndSize, distance));
        }
        catch (Exception)
        {
            // Registers the engine refuses: the draw reports them when it runs, if they are real and it gets that far
            // (ParallelProgramPrefetch.Resolve treats what it does ahead of a draw the same way).
            return PipelineAheadResult.Refused;
        }
    }

    private PipelineAheadResult StartPipelineAheadCore(RegisterBanks banks, GraphicsPrograms programs, bool indexed, uint indexTypeAndSize,
        int distance)
    {
        var context = banks.Context;
        if (!programs.Available)
        {
            return PipelineAheadResult.NoPrograms;
        }

        if (ConsumesColorMetadataOperation(context) || context.ColorControl.Mode == ColorModeResolve ||
            (context.ColorControl.Mode == 0 && CopiesDepthStencil(context, out _, out _)) ||
            !HasValidVertexShader(banks.Shader) || IsEmulatedTessellation(banks, out _, out _) ||
            ShaderPipelineCache.IsMergedTessellationMask(context.ShaderStages) || programs.MeshInput is not null ||
            !ResolveTopology(banks.UserConfig, out var topology))
        {
            return PipelineAheadResult.Kind;
        }

        var primitiveRestart = indexed && ResolvePrimitiveRestart(banks, topology, indexTypeAndSize);
        if (TriangulatesFans(banks.UserConfig))
        {
            topology = GpuPrimitiveTopology.TriangleList;
            primitiveRestart = false;
        }

        ref var state = ref _aheadState;
        state.Begin(startInstanceUserData: -1);
        state.Programs = programs;
        var colorCount = ResolveColorTargets(context, _aheadColors, _aheadSlots);
        for (var index = 0; index < colorCount; index++)
        {
            state.Colors[(int)state.ColorCount++] = new ColorTargetState(in _aheadColors[index], _aheadSlots[index], AheadImage);
        }

        if (DepthTargetResolver.Resolve(context, _host.FormatSupport, HostFatal, _host.SupportsShaderStencilExport) is { } depth)
        {
            state.Depth = new DepthAttachmentState(in depth, AheadImage);
        }

        state.PixelActive = HasActivePixelShader(banks, _host.SupportsShaderStencilExport) || programs.PixelInput.QuadDrop != QuadDrop.None;
        if ((programs.SolidClear is not null && state.ColorCount != 0) ||
            (state.ColorCount == 0 && !state.Depth.HasTarget && !state.PixelActive))
        {
            return PipelineAheadResult.Kind;
        }

        DropUnwrittenColorTargets(context, ref state, state.PixelActive ? programs.PixelInput.StageRef.Program : null);
        if (!TryPredictRendering(context, ref state))
        {
            return PipelineAheadResult.Targets;
        }

        return _pipelines.StartGraphicsPipelineAhead(
            DrawState.BoundColors(ref state),
            in state.Depth,
            programs.VertexInput,
            state.PixelActive ? programs.PixelInput : null,
            context,
            in state.Rendering,
            topology,
            primitiveRestart,
            programs.DisableBlending,
            programs.Vertex,
            programs.Pixel,
            distance);
    }

    /// <summary>
    /// Starts the compile of the pipeline a queued dispatch will ask for, from the program resolved ahead of it. The dispatch
    /// otherwise starts it when the worker reaches it: a host that runs its dispatches where they are queued
    /// (PendingDispatch) makes no ResolvedDispatch ahead that <see cref="StartComputePipeline"/> could start from.
    /// Dispatches the recorder first offers to the host as a fill, copy or clear start nothing, as there. GPU worker only.
    /// </summary>
    internal PipelineAheadResult StartComputePipelineAhead(ComputeProgram program, uint groupsX, uint groupsY, uint groupsZ,
        uint dispatchInitiator, ulong indirectArgumentsAddress, int distance)
    {
        try
        {
            return GpuFatal.Speculatively(() => StartComputePipelineAheadCore(program, groupsX, groupsY, groupsZ, dispatchInitiator,
                indirectArgumentsAddress, distance));
        }
        catch (Exception)
        {
            return PipelineAheadResult.Refused;
        }
    }

    private PipelineAheadResult StartComputePipelineAheadCore(ComputeProgram program, uint groupsX, uint groupsY, uint groupsZ,
        uint dispatchInitiator, ulong indirectArgumentsAddress, int distance)
    {
        if (!program.Available || program.Input.StageRef.Program is null)
        {
            return PipelineAheadResult.NoPrograms;
        }

        if (program.Consumed || program.ImageCopy is not null)
        {
            return PipelineAheadResult.Kind;
        }

        dispatchInitiator &= ~DispatchMayOverlapBit;
        if (GpuThreadCountsFor(dispatchInitiator, indirectArgumentsAddress))
        {
            // Resolved for that where it runs, never ahead (DispatchCore).
            return PipelineAheadResult.Inputs;
        }

        if (_pipelines.KnownComputePipeline(program.Program, distance) is { } known)
        {
            return known;
        }

        var input = program.Input;
        if (indirectArgumentsAddress == 0 && MayRunWithoutPipeline(input, groupsX, groupsY, groupsZ, dispatchInitiator))
        {
            return PipelineAheadResult.Kind;
        }

        return _pipelines.StartComputePipelineAhead(input, program.Program, distance);
    }

    // Whether the host may do a direct dispatch itself as a fill, copy or clear. By the program where telling for certain
    // takes a guest read (DecodeConstantFill, DecodeBoundedFill, DecodeBoundedCopy, TryDecodeLoadedValueFill): a read on the
    // worker can commit work or drain the queue, which the item it is inside of does not expect.
    private bool MayRunWithoutPipeline(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        var program = input.StageRef.Program!;
        return program.ConstantFill is not null || program.BoundedFill is not null || (program.BoundedCopy is not null && BoundedCopyEnabled) ||
               (program.Buffers.Length == 2 && FindLoadedValueFillBuffers(program, out _, out _)) ||
               TryDecodeUserDataFill(input, groupsX, groupsY, groupsZ, dispatchInitiator) is not null ||
               TryDecodeConstantFill(input, groupsX, groupsY, groupsZ) is not null;
    }

    // What of the rendering state RenderRecorder.AcquireAttachments will make reaches the pipeline key: the attachment
    // formats and the sample count. False for targets it refuses or draws another way.
    private bool TryPredictRendering(ContextRegisters context, ref DrawState state)
    {
        ref var rendering = ref state.Rendering;
        rendering = default;
        rendering.ColorAttachmentCount = state.ColorCount;
        for (var index = 0; index < state.ColorCount; index++)
        {
            ref readonly var resolution = ref state.Colors[index].Resolution;
            rendering.ColorAttachments[index] = PredictedAttachment(resolution.AttachmentFormat, hasDepth: false, hasStencil: false);
        }

        var (fewest, most) = MixedSampleRules.ColorSampleRange(DrawState.BoundColors(ref state));
        if (fewest != most && !_host.SupportsMixedColorSamples)
        {
            return false;
        }

        var depthSamples = 0u;
        if (state.Depth.HasTarget)
        {
            var target = state.Depth.Target.Target;
            depthSamples = target.Samples;
            if (DropMixedSampleDepth && most != 0 && most != depthSamples)
            {
                return false;
            }

            var aspects = ViewFormatRules.DepthAspects(target.Format);
            rendering.DepthStencilAttachment = PredictedAttachment(target.Request.View.Format,
                (aspects & GpuImageAspect.DepthBit) != 0, (aspects & GpuImageAspect.StencilBit) != 0);
        }

        if (MixedSampleRules.ScopeSamples(fewest, most, depthSamples, _host.SupportsMixedAttachmentSamples,
                depthSamples != 0 && _host.SupportsMixedDepthSamples(depthSamples, MixedSampleRules.SameAtOneSample(context, in state))) is not { } counts)
        {
            return false;
        }

        rendering.Samples = counts.Samples;
        rendering.ColorSamples = counts.ColorSamples;
        rendering.SubstitutedColorSamples = counts.SubstitutedColorSamples;
        rendering.CoverageSamples = counts.SubstitutedColorSamples != 0 ? MixedSampleRules.CoverageSamples(context, counts.Samples) : 0;
        return true;
    }

    private static RenderingAttachment PredictedAttachment(GpuFormat format, bool hasDepth, bool hasStencil) =>
        new(default, format, 0, 0, 0, 0, IsClear: false, HasDepth: hasDepth, DepthClear: false, HasStencil: hasStencil, StencilClear: false);
}
