// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.Rendering;

// A compiled shader module the pipeline provider hands back; zero means no program.
public readonly record struct ShaderProgram(ulong Id, ulong Module = 0)
{
    public bool IsValid => Id != 0;
}

public readonly record struct PipelineHandle(ulong Pipeline, ulong Layout, bool UsesPushDescriptors);

// A clear the provider recognised in the program pair; the host clears the targets instead of drawing.
public readonly record struct SolidColorClear(float Red, float Green, float Blue, float Alpha);

// The float32x3 position stream of the vertex program, when it has one.
public readonly record struct VertexPositionStream(ulong Address, uint Stride, uint OffsetBytes);

public sealed class GraphicsPrograms
{
    // A natively tessellated draw's configuration and hull program (hosts with SupportsTessellation).
    public TessellationDrawPrograms? Tessellation { get; init; }

    public GraphicsPrograms()
    {
    }

    public GraphicsPrograms(VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        _vertexInput = vertexInput;
        _pixelInput = pixelInput;
    }

    public ShaderProgram Vertex { get; init; }
    public ShaderProgram Pixel { get; init; }
    // A default is made on first read: an initializer made one for every draw only for the
    // resolver to replace it.
    public VertexInputInfo VertexInput { get => _vertexInput ??= new(); init => _vertexInput = value; }
    public MeshDrawConfiguration? MeshInput { get; init; }
    public PixelInputInfo PixelInput { get => _pixelInput ??= new(); init => _pixelInput = value; }
    private VertexInputInfo? _vertexInput;
    private PixelInputInfo? _pixelInput;

    // False when the provider could not build the programs; the executor skips the draw.
    public bool Available { get; init; } = true;

    public SolidColorClear? SolidClear { get; init; }

    public VertexPositionStream? PositionStream { get; init; }

    // Blending is off for a fill the provider recognised as an overwrite.
    public bool DisableBlending { get; init; }

    // The pixel program was compiled without the color targets it never writes,
    // so the executor drops them too and attachments stay aligned with its outputs.
    public bool DropUnwrittenColorTargets { get; init; }
}

// A tessellated draw's programs: the domain and pixel programs it draws with, and the hull kernel
// that runs before it (ShaderPipelineCache.GetTessellationPrograms).
public sealed record TessellationPrograms(GraphicsPrograms Graphics, ComputeProgram Hull);

public sealed record TessellationDrawPrograms(SharpEmu.ShaderCompiler.Gen5TessellationInfo Configuration,
    SharpEmu.ShaderCompiler.Gen5TessellationHullInfo HullConfiguration, ComputeProgram Hull);
// Learns when a known write of one producer is read.
internal interface IKnownWriteDemand
{
    void NoteRead();
}

public sealed class KnownGpuWrite(ulong address, uint[] buffer, int count, bool pooled = false)
{
    private readonly object _gate = new();
    private bool _released;
    private int _read;

    internal IKnownWriteDemand? Demand { get; init; }

    public ulong Address { get; } = address;

    internal void NoteRead()
    {
        if (Demand is { } demand && Interlocked.Exchange(ref _read, 1) == 0)
        {
            demand.NoteRead();
        }
    }

    public int ByteCount => count * sizeof(uint);

    public ReadOnlySpan<uint> Words => buffer.AsSpan(0, count);

    public bool TryCopyWords(int offsetBytes, Span<byte> destination)
    {
        lock (_gate)
        {
            if (_released)
            {
                return false;
            }

            System.Runtime.InteropServices.MemoryMarshal.AsBytes(buffer.AsSpan(0, count)).Slice(offsetBytes, destination.Length).CopyTo(destination);
            return true;
        }
    }

    public void Release()
    {
        lock (_gate)
        {
            if (pooled && !_released)
            {
                _released = true;
                System.Buffers.ArrayPool<uint>.Shared.Return(buffer);
            }
        }
    }
}

public sealed record FrontendImageCopy(ImageRequest Source, ImageRequest Destination, Func<ComputeProgram> Fallback);

// Why a dispatch's program resolved ahead of it (IShaderPipelineProvider.ResolveComputeProgramAhead) cannot stand for
// the dispatch's own resolution: the dispatch then resolves it itself, as it did before.
public enum ComputePrefetchRefusal : byte
{
    None,
    // The provider resolves nothing ahead.
    Unsupported,
    // A frontend may turn the dispatch into an image copy, which only the dispatch decides.
    Frontend,
    // The kernel is evaluable: its writes are predicted, or it is consumed, where the dispatch runs.
    Prediction,
    // No program, or one only the dispatch may consume (a masked copy kernel).
    Unavailable,
}

public sealed class ComputeProgram
{
    public FrontendImageCopy? ImageCopy { get; init; }
    public KnownGpuWrite? KnownWrite { get; init; }

    public ShaderProgram Program { get; init; }
    // Made on first read, like GraphicsPrograms' inputs.
    public ComputeInputInfo Input { get => _input ??= new(); init => _input = value; }
    private ComputeInputInfo? _input;

    // False when the provider could not build the program; the executor skips the dispatch.
    public bool Available { get; init; } = true;

    // True when the provider ran the kernel itself; the executor records nothing.
    public bool Consumed { get; init; }
}

// The shader and pipeline caches behind the executor.
public interface IShaderPipelineProvider
{
    // True when the backend can run an NGG primitive shader as a mesh pipeline. The
    // executor then stops skipping culling primitive-shader draws; see IGuestGpuBackend.
    bool SupportsPrimitiveShaderMeshPipelines => false;

    // The cache-wide state a draw's resolution depends on beyond its registers and guest reads (program cache epoch,
    // learned device loads, header registrations...), for the look-ahead verify's fatal (ParallelProgramPrefetch).
    string DescribeProgramState() => string.Empty;

    // The part of that state that decides which program entry a lookup finds: it moves when an entry is replaced
    // (a re-plan) or refused, when a device data load is learned and when the vertex tables change. A resolution made
    // under another stamp may hold the entry a lookup made now would not find (ParallelProgramPrefetch refuses it).
    ProgramStateStamp ProgramState => default;

    // How many resolver shards the provider's resolution state is split into (ResolveShards): ParallelProgramPrefetch
    // runs one resolving thread per shard. 1 resolves everything under one lock, as before.
    int ResolveShardCount => 1;

    // The shard a draw's (or a dispatch's) resolution runs under: a stable function of the provider's per-shard key.
    int ResolveShardOf(RegisterBanks banks, bool compute) => 0;

    // The programs of a draw whose registers are those last was resolved from but for the user data words, made from last's; or
    // null with why it is resolved as any other (ResolveDelta).
    GraphicsPrograms? TryResolveGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, out ResolveDeltaRefusal refusal)
    {
        refusal = ResolveDeltaRefusal.Unsupported;
        return null;
    }

    // The draw's programs from its registers and guest memory alone: nothing kept from an earlier resolution answers for it. What
    // a draw made from another's programs is verified against. A provider that keeps nothing answers as it always does.
    GraphicsPrograms GetReferenceGraphicsPrograms(RegisterBanks banks, ReadOnlySpan<ColorComponentMap> targetExportMapping, bool pixelActive,
        bool depthBound, bool depthAspectBound, bool stencilAspectBound, bool triangleList, int startInstanceUserData, int baseVertexUserData,
        DrawSampleShading sampleShading) =>
        GetGraphicsPrograms(banks, targetExportMapping, pixelActive, depthBound, depthAspectBound, stencilAspectBound, triangleList,
            startInstanceUserData, baseVertexUserData, sampleShading);

    // SHARPEMU_RESOLVE_DELTA=verify: delta (TryResolveGraphicsDelta) against resolve, the draw's reference resolution
    // (GetReferenceGraphicsPrograms). Returns the programs to hand out; a difference that stands is fatal.
    GraphicsPrograms VerifyGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, GraphicsPrograms delta, Func<GraphicsPrograms> resolve) => delta;

    // Optional capture of rejected stage inputs; it never admits or executes the draw.
    void RecordUnsupportedGraphics(VertexStageRegisters vertex, ContextRegisters context) { }

    // Original packet and primitive-assembly state at the rejection boundary.
    // Legacy diagnostic implementers retain their existing optional callback.
    void RecordUnsupportedGraphics(VertexStageRegisters vertex, ContextRegisters context,
        UserConfigRegisters userConfig, in TargetlessDrawArguments draw,
        DrawIndexedArguments? originalIndirectIndexedDraw = null) =>
        RecordUnsupportedGraphics(vertex, context);

    bool MeshShadersSupported => false;

    void DumpRejectedGraphics(RegisterBanks banks, bool autoDraw) { }

    // Whether the bound pixel program has an instruction that can store to memory, read from its code without translating
    // it. A draw without attachments leaves the last pixel program bound, and that program's input registers may no
    // longer be its own, so it cannot always be compiled there. True where the provider cannot tell.
    bool PixelProgramMayStore(RegisterBanks banks) => true;

    // The programs of a draw. triangleList: VGT_PRIMITIVE_TYPE is a triangle list; only then can a
    // passthrough primitive shader run as a mesh function that hands its pixel program the three
    // vertex values a host without per-vertex pixel inputs cannot give it. startInstanceUserData:
    // the vertex user data register that carries the draw's first instance, or -1.
    GraphicsPrograms GetGraphicsPrograms(
        RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound,
        bool depthAspectBound,
        bool stencilAspectBound,
        bool triangleList,
        int startInstanceUserData);

    GraphicsPrograms GetMeshGraphicsPrograms(
        RegisterBanks banks,
        UserConfigRegisters userConfig,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound) => new() { Available = false };

    // The same with baseVertexUserData: the vertex user data register an indirect draw names for its base vertex,
    // where the program stores gl_BaseVertex (DrawIndexedArguments.BaseVertexUserData), or -1. A provider that does not
    // take it resolves the draw as before the field existed; the interpreter then still passes the base vertex in the
    // draw and writes nothing to that register, so the draw renders as it did without it.
    GraphicsPrograms GetGraphicsPrograms(
        RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound,
        bool depthAspectBound,
        bool stencilAspectBound,
        bool triangleList,
        int startInstanceUserData,
        int baseVertexUserData) =>
        GetGraphicsPrograms(banks, targetExportMapping, pixelActive, depthBound, depthAspectBound, stencilAspectBound, triangleList,
            startInstanceUserData);

    // sampleShading: how the draw's pixel program reads its sample inputs (DrawSampleShading). Providers that do not translate
    // programs ignore it.
    GraphicsPrograms GetGraphicsPrograms(
        RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound,
        bool depthAspectBound,
        bool stencilAspectBound,
        bool triangleList,
        int startInstanceUserData,
        int baseVertexUserData,
        DrawSampleShading sampleShading) =>
        GetGraphicsPrograms(banks, targetExportMapping, pixelActive, depthBound, depthAspectBound, stencilAspectBound, triangleList,
            startInstanceUserData, baseVertexUserData);

    // taskLaunch: an indirect draw launched by the task stage (MeshTaskLaunch). Providers without task launches
    // never see it: the decision is made only while MeshTaskLaunch is active.
    GraphicsPrograms GetMeshGraphicsPrograms(
        RegisterBanks banks,
        UserConfigRegisters userConfig,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound,
        bool taskLaunch,
        bool taskIndexed = false) =>
        GetMeshGraphicsPrograms(banks, userConfig, targetExportMapping, pixelActive, depthBound);

    PipelineHandle CreateGraphicsPipeline(
        ReadOnlySpan<ColorTargetState> colors,
        in DepthAttachmentState depth,
        VertexInputInfo vertexInput,
        PixelInputInfo? pixelInput,
        ContextRegisters context,
        in RenderingState rendering,
        GpuPrimitiveTopology topology,
        bool primitiveRestartEnabled,
        bool disableBlending,
        ShaderProgram vertexProgram,
        ShaderProgram pixelProgram);

    // Starts the compile of the pipeline CreateGraphicsPipeline would make from these, for a draw still queued, and takes
    // nothing: the draw asks for its own pipeline when it runs and finds the compile by its key. distance: how many queue
    // items after the one running now the draw runs. Never waits. A provider that starts nothing refuses.
    PipelineAheadResult StartGraphicsPipelineAhead(
        ReadOnlySpan<ColorTargetState> colors,
        in DepthAttachmentState depth,
        VertexInputInfo vertexInput,
        PixelInputInfo? pixelInput,
        ContextRegisters context,
        in RenderingState rendering,
        GpuPrimitiveTopology topology,
        bool primitiveRestartEnabled,
        bool disableBlending,
        ShaderProgram vertexProgram,
        ShaderProgram pixelProgram,
        int distance) => PipelineAheadResult.Refused;

    // The same for a queued dispatch: what is known of its pipeline (built, compiling, compiled ahead before for nobody),
    // or null when its compile may be started; and the start.
    PipelineAheadResult? KnownComputePipeline(ShaderProgram program, int distance) => PipelineAheadResult.Refused;

    PipelineAheadResult StartComputePipelineAhead(ComputeInputInfo input, ShaderProgram program, int distance) => PipelineAheadResult.Refused;

    // False means the host is still compiling this pipeline and the draw may be left out;
    // asking again returns it once the compile finishes, without starting a second one.
    bool TryCreateGraphicsPipeline(
        ReadOnlySpan<ColorTargetState> colors,
        in DepthAttachmentState depth,
        VertexInputInfo vertexInput,
        PixelInputInfo? pixelInput,
        ContextRegisters context,
        in RenderingState rendering,
        GpuPrimitiveTopology topology,
        bool primitiveRestartEnabled,
        bool disableBlending,
        ShaderProgram vertexProgram,
        ShaderProgram pixelProgram,
        out PipelineHandle handle)
    {
        handle = CreateGraphicsPipeline(colors, in depth, vertexInput, pixelInput, context, in rendering, topology,
            primitiveRestartEnabled, disableBlending, vertexProgram, pixelProgram);
        return true;
    }

    // The pipeline when one is already built for this state, without building or starting anything;
    // false sends the caller to TryCreateGraphicsPipeline or CreateGraphicsPipeline.
    bool TryFindGraphicsPipeline(
        ReadOnlySpan<ColorTargetState> colors,
        in DepthAttachmentState depth,
        VertexInputInfo vertexInput,
        PixelInputInfo? pixelInput,
        ContextRegisters context,
        in RenderingState rendering,
        GpuPrimitiveTopology topology,
        bool primitiveRestartEnabled,
        bool disableBlending,
        ShaderProgram vertexProgram,
        ShaderProgram pixelProgram,
        out PipelineHandle handle)
    {
        handle = default;
        return false;
    }

    // The programs of a tessellated draw run without a tessellator, or null when the provider cannot
    // build them (the executor then skips the draw, as before).
    TessellationPrograms? GetTessellationPrograms(
        RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound,
        bool depthAspectBound,
        bool stencilAspectBound,
        uint controlPoints,
        bool quad) => null;

    // The dispatch dimensions are groups, or threads when the initiator counts threads.
    ComputeProgram GetComputeProgram(
        ComputeStageRegisters compute,
        ShaderInterfaceRegisters shaderInterface,
        uint dispatchInitiator,
        uint dimensionX,
        uint dimensionY,
        uint dimensionZ);

    // The same for a dispatch that may suspend on its pipeline: retry keeps the prepared program
    // for the attempt that runs it, which takes it back while the guest words it read still
    // hold (ComputeProgramRetry). A provider that keeps nothing prepares it every time.
    ComputeProgram GetComputeProgram(
        ComputeStageRegisters compute,
        ShaderInterfaceRegisters shaderInterface,
        uint dispatchInitiator,
        uint dimensionX,
        uint dimensionY,
        uint dimensionZ,
        Pipelines.ComputeProgramRetry retry) =>
        GetComputeProgram(compute, shaderInterface, dispatchInitiator, dimensionX, dimensionY, dimensionZ);

    // The program of a dispatch the stream has not reached, prepared as that dispatch will
    // prepare it but consuming nothing (no adaptation kernel is submitted), so its pipeline can
    // be asked for early. A provider that cannot prepare ahead says it is not available.
    ComputeProgram PrepareComputeProgramAhead(
        ComputeStageRegisters compute,
        uint dispatchInitiator,
        uint dimensionX,
        uint dimensionY,
        uint dimensionZ) => new() { Available = false };

    ComputeProgram GetComputeProgram(RegisterBanks banks, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ) =>
        GetComputeProgram(banks.Shader.Compute, banks.Context.ShaderInterface, dispatchInitiator, dimensionX, dimensionY, dimensionZ);

    // An indirect dispatch reads its dimensions on the GPU, so the provider cannot know its result.
    ComputeProgram GetComputeProgram(RegisterBanks banks, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ, bool indirect) =>
        GetComputeProgram(banks, dispatchInitiator, dimensionX, dimensionY, dimensionZ);

    // Both: a dispatch that may suspend on its pipeline keeps its prepared program in retry.
    ComputeProgram GetComputeProgram(RegisterBanks banks, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ, bool indirect,
        Pipelines.ComputeProgramRetry? retry) =>
        retry is null
            ? GetComputeProgram(banks, dispatchInitiator, dimensionX, dimensionY, dimensionZ, indirect)
            : GetComputeProgram(banks.Shader.Compute, banks.Context.ShaderInterface, dispatchInitiator, dimensionX, dimensionY, dimensionZ, retry);

    // gpuThreadCounts: the thread counts are in GPU memory (the dimensions are zero); the program reads its thread limits
    // from shader data the GPU writes (ComputeInputInfo.IndirectThreadCounts).
    ComputeProgram GetComputeProgram(RegisterBanks banks, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ, bool indirect,
        bool gpuThreadCounts) =>
        GetComputeProgram(banks, dispatchInitiator, dimensionX, dimensionY, dimensionZ, indirect);

    PipelineHandle CreateComputePipeline(ComputeInputInfo input, ShaderProgram program);

    Task? GetComputePipelineCompletion(ShaderProgram program) => null;

    // Whether a session saw this linked program's module compile for minutes (ShaderPrewarmList.IsSlowLinkedCompile).
    bool IsSlowLinkedCompile(ulong hash) => false;

    // Records what this session learned about a linked program's module compile.
    void RecordLinkedCompile(ulong hash, bool slow, long milliseconds)
    {
    }

    // False means the host is still compiling this pipeline; asking again returns it once
    // the compile finishes, without starting a second one.
    bool TryCreateComputePipeline(ComputeInputInfo input, ShaderProgram program, out PipelineHandle handle)
    {
        handle = CreateComputePipeline(input, program);
        return true;
    }

    // A dispatch's program resolved on another thread before the dispatch runs (ParallelProgramPrefetch): what
    // GetComputeProgram(banks, …, indirect) returns for it, with nothing consumed, submitted or predicted. A
    // result the dispatch could not take as its own comes back null, with the reason.
    ComputeProgram? ResolveComputeProgramAhead(RegisterBanks banks, uint dispatchInitiator, uint dimensionX, uint dimensionY,
        uint dimensionZ, bool indirect, out ComputePrefetchRefusal refusal)
    {
        refusal = ComputePrefetchRefusal.Unsupported;
        return null;
    }

    // Starts the pipeline's compile without waiting for it, for a provider that compiles asynchronously.
    void StartComputePipeline(ComputeInputInfo input, ShaderProgram program)
    {
    }

    // As StartComputePipeline, from a thread that resolved the dispatch ahead of the worker (ParallelProgramPrefetch):
    // only queues the compile, and never builds or registers a pipeline on the calling thread. True when a compile was
    // queued or one for the program was already pending; false when the pipeline exists or nothing could start.
    bool TryStartComputePipelineAhead(ComputeInputInfo input, ShaderProgram program) => false;

    // Of the compiles TryStartComputePipelineAhead started: those a dispatch took since the last call, those none took
    // within two minutes, and those still waiting for one.
    (long Used, long Unused, int Pending) TakeAheadCompileCounters() => default;
}

/// <summary>See <see cref="IShaderPipelineProvider.ProgramState"/>.</summary>
public readonly record struct ProgramStateStamp(long ContentEpoch, long DeviceData, long Tables, long Registrations = 0);

// How a draw's pixel program reads its "@ sample" inputs. Mixed: the color attachments hold fewer samples than the draw
// rasterizes, so the program shades once per pixel and reads no sample id. SampleZero: PixelSampleZero's state, the
// interpolation at sample 0's programmed location when the guest declares more coverage samples than the host rasterizes;
// without the location where the host takes it with the draw (IRenderHost.TakesSampleLocationsPerDraw).
// QuadDrop: what the draw's quad mask leaves out of the samples the host rasterizes.
public readonly record struct DrawSampleShading(bool Mixed, ulong SampleZero, QuadDrop QuadDrop = QuadDrop.None);
