// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.Rendering;

// What a draw's program resolution reads besides the stage and context registers: the export
// mapping of every bound color slot, whether the pixel stage runs, whether a depth target is
// bound and whether that target has a depth aspect, and whether the draw is indexed. All
// follow from the register banks and the draw packet alone.
public struct GraphicsProgramInputs : IEquatable<GraphicsProgramInputs>
{
    [System.Runtime.CompilerServices.InlineArray(RenderingState.ColorAttachmentCapacity)]
    public struct ExportMappings
    {
        private ColorComponentMap _element0;
    }

    public ExportMappings Mapping;
    public bool PixelActive;
    public bool DepthBound;
    public bool DepthAspectBound;
    public bool StencilAspectBound;

    // VGT_PRIMITIVE_TYPE is a triangle list (see IShaderPipelineProvider.GetGraphicsPrograms).
    public bool TriangleList;
    public bool Indexed;

    // The vertex user data register that carries the draw's first instance, or -1 (the draw packet's).
    public int StartInstanceUserData;

    // The vertex user data register that carries the draw's base vertex, or -1 (DrawIndexedArguments.BaseVertexUserData).
    public int BaseVertexUserData;

    // An indirect mesh draw launched by the task stage (MeshTaskLaunch); one with Indexed reads its indices there.
    public bool TaskLaunch;

    // How the pixel program reads its sample inputs (upstream's DrawSampleShading: mixed color/depth sample counts and the
    // sample-zero interpolation state); it changes the translated pixel program, so a prefetched resolution must match it.
    public DrawSampleShading SampleShading;

    public static GraphicsProgramInputs Create()
    {
        var inputs = new GraphicsProgramInputs();
        ((Span<ColorComponentMap>)inputs.Mapping).Fill(ColorComponentMap.Identity);
        inputs.StartInstanceUserData = -1;
        inputs.BaseVertexUserData = -1;
        return inputs;
    }

    public readonly bool Equals(GraphicsProgramInputs other) =>
        PixelActive == other.PixelActive && DepthBound == other.DepthBound && DepthAspectBound == other.DepthAspectBound &&
        StencilAspectBound == other.StencilAspectBound && TriangleList == other.TriangleList && Indexed == other.Indexed &&
        StartInstanceUserData == other.StartInstanceUserData && BaseVertexUserData == other.BaseVertexUserData && TaskLaunch == other.TaskLaunch &&
        SampleShading == other.SampleShading && ((ReadOnlySpan<ColorComponentMap>)Mapping).SequenceEqual(other.Mapping);

    public override readonly bool Equals(object? obj) => obj is GraphicsProgramInputs other && Equals(other);

    public override readonly int GetHashCode()
    {
        var hash = new HashCode();
        foreach (var map in (ReadOnlySpan<ColorComponentMap>)Mapping)
        {
            hash.Add(map.Packed);
        }

        hash.Add(PixelActive);
        hash.Add(DepthBound);
        hash.Add(DepthAspectBound);
        hash.Add(StencilAspectBound);
        hash.Add(TriangleList);
        hash.Add(Indexed);
        hash.Add(StartInstanceUserData);
        hash.Add(BaseVertexUserData);
        hash.Add(TaskLaunch);
        hash.Add(SampleShading);
        return hash.ToHashCode();
    }
}

// The host side of resolving programs on a thread other than the render thread. The resolving
// thread records what it assumed of the host's GPU-ownership state; the render thread checks,
// when it takes the result, that the assumptions still hold.
public interface IConcurrentResolveHost
{
    // False keeps a host that can answer reads from another thread resolving on its own thread,
    // so it can be turned on and off at run time.
    bool ResolvesConcurrently => true;

    // Opt-in: the host's speculative-read context may also run on the drawing thread.
    // The queue still permits only one resolution at a time, including that caller.
    bool AllowsCallerResolution => false;

    // On the resolving thread, around one resolution.
    void BeginConcurrentResolve();

    object EndConcurrentResolve();

    // On the render thread.
    bool IsStillCurrent(object assumptions);

    // On the resolving thread, outside a resolution: the words of an indirect draw's record, when no recorded GPU work can
    // still write them (IRenderHost.TryReadFinalDrawCounts asked from this thread). A hint: the draw asks again.
    bool TryReadFinalDrawCounts(ulong address, Span<byte> record) => false;

    // Dispatches resolve while the dispatches just before them run (ParallelProgramPrefetch.SubmitCompute): with it
    // off, a dispatch resolves its program itself, as before; with CrossDispatches off, its resolution still waits
    // for every non-draw item before it, as a draw's does.
    bool PrefetchesDispatches => false;

    bool PrefetchedDispatchesCrossDispatches => false;

    // A draw's resolution may start before the dispatches just before it ran (ParallelProgramPrefetch.SubmitDrawAhead),
    // its take checked with IsStillCurrentAcrossDispatches; only a host whose check covers what those dispatches write.
    bool PrefetchedDrawsCrossDispatches => false;

    // A dispatch the recorder consumed as a kernel fill or copy (DispatchEffectKind.KernelFill, KernelCopy: the host's
    // TryClearImageFromKernelFill, TryClearImageFromImageFill, TryCopyWordsOnHost) changed what a resolution reads only
    // as a recorded GPU write over its destination does, and logged that write where IsStillCurrentAcrossDispatches
    // finds it, or wrote nothing. A dispatch job resolved ahead of such a dispatch is then checked as across any other dispatch, instead
    // of refused for the effect (ParallelProgramPrefetch.ExactEffects). False keeps the blunt refusal.
    bool KernelFillWritesLogged => false;

    // A dispatch the recorder consumed as an image, constant, DCC or metadata clear (DispatchEffectKind.ImageClear,
    // ConstantFill, DccFill, MetadataClear: the host's TryClearImageFromBuffer, TryAbsorbDccFill, TryFillDccMetadata and,
    // for a metadata clear, IRenderHost.NoteConsumedWrites) logged its destination range where
    // IsStillCurrentAcrossDispatches finds it, as a kernel fill does, and changed nothing else a program resolution reads
    // (guest bytes only, through the ownership answers): a job resolved ahead of it is checked instead of refused
    // (ParallelProgramPrefetch.ExactClears). False keeps the blunt refusal.
    bool ImageClearWritesLogged => false;

    // On the render thread, right after IsStillCurrent or IsStillCurrentAcrossDispatches accepted the assumptions: the host
    // decided the take by a shortcut whose verify mode asks the prefetch to resolve the work again and compare
    // (ParallelProgramPrefetch.VerifyTake). False on a host without such a shortcut.
    bool TakeVerifies(object assumptions) => false;

    // On the render thread, for a dispatch's resolution that may have read guest memory before the dispatches ahead of
    // it ran: the answers hold, and none of the GPU writes those dispatches recorded covers what it read.
    bool IsStillCurrentAcrossDispatches(object assumptions) => IsStillCurrent(assumptions);

    // IsStillCurrentAcrossDispatches asked again for a take already checked (a verify path telling a race from a hole
    // after a difference): the same answer, without counting the take a second time in the host's diagnostics.
    bool StillHoldsUncounted(object assumptions) => IsStillCurrentAcrossDispatches(assumptions);

    // On the render thread, right after IsStillCurrentAcrossDispatches refused a dispatch's resolution, with the program it
    // had resolved to: for the host's diagnostics (which programs are resolved twice, and for what).
    void NoteTakeRefused(ulong program)
    {
    }

    // The same for a draw's resolution: only counted, by what refused it.
    void NoteDrawTakeRefused()
    {
    }

    // On the render thread, once a taken resolution's assumptions were checked: the host may reuse
    // them for a later resolution.
    void ReleaseAssumptions(object assumptions)
    {
    }

    // On the resolving thread, after a job resolved: the host may decode from a resolved stage what binding it will
    // need (a binding packet on its ResourceSnapshot), so the render thread only checks and encodes. The stage's
    // program and snapshot are all it may read; it must not throw.
    void PrepareBindingsAhead(in ShaderStageResources stage, bool dispatch)
    {
    }

    // On the render thread, once the draw or dispatch such a stage was resolved for has run: whatever was decoded ahead of it
    // and not bound may be reused. The stage may still be bound later, and is decoded there then.
    void ReleaseBindingsAhead(in ShaderStageResources stage)
    {
    }
}

// What a dispatch did beyond encoding GPU work (IProgramPrefetch.NoteDispatchEffect).
public enum DispatchEffectKind : byte
{
    // A caller that names no kind.
    Unknown,
    // RenderExecutor.Dispatch: the provider ran the kernel itself (a CPU prediction consumed, a masked dword copy).
    Consumed,
    // RenderExecutor.Dispatch: a frontend image copy.
    ImageCopy,
    // RenderExecutor.Dispatch: CPU-predicted writes.
    KnownWrite,
    // RenderRecorder.TryConsume: a metadata clear.
    MetadataClear,
    // RenderRecorder.TryConsume: a constant fill as an image clear or an absorbed DCC fill.
    ConstantFill,
    // RenderRecorder.TryConsume: a bounded uniform fill of DCC metadata (TryFillDccMetadata).
    DccFill,
    // RenderRecorder.TryConsume: a bounded fill or an image fill as a kernel fill (TryClearImageFromKernelFill,
    // TryClearImageFromImageFill).
    KernelFill,
    // RenderRecorder.TryConsume: a bounded copy (TryCopyWordsOnHost).
    KernelCopy,
    // RenderRecorder.TryConsume: a compute image clear.
    ImageClear,
    Count,
}

// Program resolutions computed ahead of their draws. A draw takes one only when it was resolved
// from the same register banks with the same inputs; otherwise it resolves its programs itself.
public interface IProgramPrefetch
{
    // path: what asks, for the count of the refused.
    bool TryTakeGraphics(RegisterBanks banks, in GraphicsProgramInputs inputs, out GraphicsPrograms programs, DrawTakePath path = DrawTakePath.Other);

    // The draw running now needs no programs: its job, if it has one, is given up where the draw runs.
    void DropGraphics(RegisterBanks banks)
    {
    }

    // A dispatch takes the program its job resolved from the same banks and arguments, or resolves it itself.
    bool TryTakeCompute(RegisterBanks banks, uint dispatchInitiator, uint groupsX, uint groupsY, uint groupsZ, bool indirect,
        out ComputeProgram program)
    {
        program = null!;
        return false;
    }

    // The dispatch running now did more than encode GPU work (consumed, an image copy, CPU-predicted writes).
    void NoteDispatchEffect()
    {
    }

    // As NoteDispatchEffect, naming what the dispatch did (ParallelProgramPrefetch counts each kind and refuses some
    // exactly rather than bluntly).
    void NoteDispatchEffect(DispatchEffectKind kind) => NoteDispatchEffect();

    // The dispatch running now resolved this program (the look-ahead verify names the dispatches a draw looked over).
    void NoteDispatchProgram(ComputeProgram program)
    {
    }
}

public sealed partial class RenderExecutor
{
    public IProgramPrefetch? Prefetch { get; set; }

    // The inputs ResolveShaderPrograms derives from the targets TryResolveDrawTargets binds, from the
    // registers alone: the target requests and the pixel and depth activity, without the images.
    // shaderStencilExport: the host's IRenderHost.SupportsShaderStencilExport, as TryResolveDrawTargets passes it, so the
    // depth resolution and the pixel stage's activity match what the draw itself derives. sampleLocationsPerDraw: the host's
    // IRenderHost.TakesSampleLocationsPerDraw, for the same reason.
    public static GraphicsProgramInputs ProgramInputsOf(RegisterBanks banks, IImageFormatSupport formats, Func<string, Exception> fatal, bool indexed = false,
        int startInstanceUserData = -1, bool shaderStencilExport = false, bool sampleLocationsPerDraw = false)
    {
        var inputs = GraphicsProgramInputs.Create();
        var context = banks.Context;
        Span<ColorComponentMap> mapping = inputs.Mapping;
        var firstColorSamples = 0u;
        for (var slot = 0u; slot < ContextRegisters.ColorTargetCount; slot++)
        {
            if (slot != 0 && (context.RenderTargetMaskForSlot(slot) == 0 || context.ColorTargets[slot].BaseAddress == 0))
            {
                continue;
            }

            // Read in place: the resolution is a few hundred bytes, and a pattern match copied all of it again for one field.
            var resolution = ColorTargetResolver.Resolve(context, slot, DrawLayerOffset, ignoreTargetMask: false, out var resolvedSlot);
            if (resolution.HasValue)
            {
                ref readonly var resolved = ref Nullable.GetValueRefOrDefaultRef(in resolution);
                mapping[(int)resolvedSlot] = resolved.ExportMapping;
                if (firstColorSamples == 0) firstColorSamples = resolved.Samples;
            }
        }

        var depth = DepthTargetResolver.Resolve(context, formats, fatal, shaderStencilExport);
        inputs.DepthBound = depth is not null;
        inputs.DepthAspectBound = depth is { } target &&
            (ViewFormatRules.FullAspects(target.Target.Format) & GpuImageAspect.DepthBit) != 0;
        // The aspect the attachment binds (RenderExecutor.AcquireAttachments).
        inputs.StencilAspectBound = depth is { } stencilTarget &&
            (ViewFormatRules.DepthAspects(stencilTarget.Target.Format) & GpuImageAspect.StencilBit) != 0;
        inputs.PixelActive = HasActivePixelShader(banks, shaderStencilExport);
        inputs.TriangleList = AssemblesTriangleList(banks);
        inputs.Indexed = indexed;
        inputs.StartInstanceUserData = startInstanceUserData;
        // As SampleShadingOf derives it from the bound targets: slot 0's color sample count against the depth's.
        inputs.SampleShading = SampleShadingOf(banks, firstColorSamples, depth is { } sampled ? sampled.Target.Samples : 0, sampleLocationsPerDraw);
        return inputs;
    }

    public string DescribeProgramState() => _pipelines.DescribeProgramState();

    public string DescribeGuestRange(ulong address, ulong size) => _host.DescribeGuestRangeForDiagnostics(address, size);

    public ProgramStateStamp ProgramState => _pipelines.ProgramState;

    // The provider's resolver shards (IShaderPipelineProvider.ResolveShardCount) and a job's shard among them.
    public int ResolveShardCount => _pipelines.ResolveShardCount;

    public int ResolveShardOf(RegisterBanks banks, bool compute) => _pipelines.ResolveShardOf(banks, compute);

    // As ProgramInputsOf decides it, for routing a draw before its inputs are derived.
    public static bool PixelStageActive(RegisterBanks banks, bool shaderStencilExport) => HasActivePixelShader(banks, shaderStencilExport);

    // The programs of a draw with these banks and inputs, as ResolveShaderPrograms resolves them.
    public GraphicsPrograms ResolveGraphicsPrograms(RegisterBanks banks, in GraphicsProgramInputs inputs)
    {
        var context = banks.Context;
        if (UsesMeshExecution(banks))
        {
            var userConfig = banks.UserConfig;
            // Indexed strips are expanded to lists. Lists already have the right topology;
            // the pipeline resolver only reads these banks, so they need no private copy.
            if (inputs.Indexed && userConfig.PrimitiveType == (uint)GuestPrimitiveType.TriangleStrip)
            {
                userConfig = userConfig.Copy();
                userConfig.PrimitiveType = (uint)GuestPrimitiveType.TriangleList;
            }

            return _pipelines.GetMeshGraphicsPrograms(
                banks, userConfig, inputs.Mapping, inputs.PixelActive, inputs.DepthBound, inputs.TaskLaunch,
                inputs.TaskLaunch && inputs.Indexed);
        }

        return _pipelines.GetGraphicsPrograms(
            banks,
            inputs.Mapping,
            inputs.PixelActive,
            inputs.DepthBound,
            inputs.DepthAspectBound,
            inputs.StencilAspectBound,
            inputs.TriangleList,
            inputs.StartInstanceUserData,
            inputs.BaseVertexUserData,
            inputs.SampleShading);
    }

    // What the programs of a delta or a take repair are verified against (IShaderPipelineProvider.GetReferenceGraphicsPrograms).
    // Neither is ever made for a mesh draw (TryResolveGraphicsDelta).
    internal GraphicsPrograms ResolveReferencePrograms(RegisterBanks banks, in GraphicsProgramInputs inputs) =>
        _pipelines.GetReferenceGraphicsPrograms(
            banks,
            inputs.Mapping,
            inputs.PixelActive,
            inputs.DepthBound,
            inputs.DepthAspectBound,
            inputs.StencilAspectBound,
            inputs.TriangleList,
            inputs.StartInstanceUserData,
            inputs.BaseVertexUserData,
            inputs.SampleShading);

    // The programs of a draw that differs from the one last describes in its user data words alone (ResolveDelta), or null.
    internal GraphicsPrograms? TryResolveGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, out ResolveDeltaRefusal refusal)
    {
        if (last.Programs!.MeshInput is not null || UsesMeshExecution(banks))
        {
            refusal = ResolveDeltaRefusal.Kind;
            return null;
        }

        return _pipelines.TryResolveGraphicsDelta(banks, last, out refusal);
    }

    internal GraphicsPrograms VerifyGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, GraphicsPrograms delta, in GraphicsProgramInputs inputs)
    {
        var held = inputs;
        return _pipelines.VerifyGraphicsDelta(banks, last, delta, () => ResolveReferencePrograms(banks, in held));
    }

    // A dispatch's program resolved ahead of it (ParallelProgramPrefetch), or null with the reason it cannot stand for it.
    public ComputeProgram? ResolveComputeProgramAhead(RegisterBanks banks, uint dispatchInitiator, uint groupsX, uint groupsY,
        uint groupsZ, bool indirect, out ComputePrefetchRefusal refusal) =>
        _pipelines.ResolveComputeProgramAhead(banks, dispatchInitiator, groupsX, groupsY, groupsZ, indirect, out refusal);

    private static bool AssemblesTriangleList(RegisterBanks banks) =>
        (GuestPrimitiveType)banks.UserConfig.PrimitiveType == GuestPrimitiveType.TriangleList;
}
