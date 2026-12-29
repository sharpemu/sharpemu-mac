// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

// Everything a host pipeline creation reads for one graphics pipeline.
public sealed class GraphicsPipelineDescription
{
    public TessellationPipelineStages? Tessellation { get; init; }
    public required PipelineRenderingState Rendering { get; init; }
    public required PipelineVertexInputState VertexInput { get; init; }
    public required VertexInputInfo VertexInfo { get; init; }
    public required ShaderProgram VertexProgram { get; init; }
    public required ShaderProgramInfo VertexStage { get; init; }
    public PixelInputInfo? PixelInfo { get; init; }
    public ShaderProgram PixelProgram { get; init; }
    public ShaderProgramInfo? PixelStage { get; init; }
    public required PipelineStaticParameters StaticParameters { get; init; }

    // The pixel program's LOD statistics counters are compiled in (the title can read LOD
    // statistics, MipStatistics.TitleUsesCounters, and the host asked for the split in
    // IShaderPipelineHost.PixelPipelinesFollowLodStatistics). Part of the pipeline key.
    public bool LodStatistics { get; init; }

    // Where the pixel program's colour outputs go: four bits per output n (1 + the attachment
    // its [[color(n)]] writes), zero for the identity. A host that keeps a draw inside a pass
    // whose attachments are a superset of its own draws through such a remap. Part of the key.
    public uint ColorRemap { get; init; }
}

public sealed record TessellationPipelineStages(ShaderProgram Control, ShaderProgram Evaluation, uint InputControlPoints);
// Why a dispatch the CPU evaluated still runs on the GPU instead of landing as a store of the stream.
public enum KernelWriteRefusal
{
    None,
    Unsupported,
    Sparse,
    Thread,
    CrossQueue,
    Publication,
    PendingRange,
    PendingWrite,
    Image,
    Metadata,
    Input,
    Count,
}

public sealed class ComputePipelineDescription
{
    public required ComputeInputInfo Input { get; init; }
    public required ShaderProgram Program { get; init; }
    public required ShaderProgramInfo Stage { get; init; }
}

public readonly record struct MeshShaderLimits(
    uint MaxInvocations,
    uint OutputVertexCapacity,
    uint OutputPrimitiveCapacity,
    uint MaxSharedMemoryBytes,
    uint MaxGroupCountX,
    uint MaxGroupCountY,
    uint MaxGroupTotalCount,
    uint MaxWorkGroupSizeX,
    uint MaxOutputMemoryBytes,
    uint MaxPayloadAndOutputMemoryBytes,
    uint OutputPerVertexGranularity,
    uint OutputPerPrimitiveGranularity,
    uint MaxOutputComponents)
{
    public uint MaxClipDistances { get; init; }
    public uint MaxCullDistances { get; init; }
    public uint MaxCombinedClipAndCullDistances { get; init; }
    public uint MaxPayloadAndSharedMemoryBytes { get; init; } = MaxSharedMemoryBytes;

    // More shared memory than this slows the device down; 0 when the amount does not matter.
    public uint FastSharedMemoryBytes { get; init; }
}

// The host objects the shader and pipeline caches need: modules, pipelines, limits and guest readers.
public interface IShaderPipelineHost
{
    SharpEmu.Libs.Gpu.Buffers.IImageFormatSupport? ColorTargetFormatSupport => null;
    uint MaxPushDescriptors { get; }

    StableImageDescriptorLimits ComputeImageDescriptorLimits => default;

    StableImageDescriptorLimits GraphicsImageDescriptorLimits => default;

    bool ComputeWave64Supported { get; }

    // True when a 64-invocation wave64 compute workgroup runs as one 64-lane host subgroup.
    bool ComputeWave64SubgroupNative => false;

    bool ComputeRunsOn32LaneSubgroups(ComputeInputInfo input) => false;
    uint MaxComputeSharedMemoryBytes => ShaderCompileRequest.OfflineComputeSharedMemoryBytes;

    bool MipStatisticsSubgroupReduction => false;

    // The host subgroup of a pixel shader is one guest wave32 and has arithmetic operations.
    bool PixelSubgroupArithmetic => false;
    bool FragmentSubgroupQuad => false;

    // Whether the host reads a linked program's call records at run time, through descriptor set 1.
    bool RuntimeCallRecordsSupported => false;

    // The call marks of programs linked with run-time call records (CallMarks): whether the host binds and reads them, how
    // many mark snapshots it has read, and the snapshot that last held a bit (0 when none did).
    bool CallMarksSupported => false;
    long CallMarkSnapshots => 0;
    long CallMarkedAt(uint bit) => 0;

    // The directory of the linked programs' pipeline caches, where the program cache keeps each runtime-record caller's
    // callees (ShaderCallUnionStore); null keeps none.
    string? LinkedProgramCacheDirectory => null;
    bool TableBlocks => false;

    bool GraphicsSubgroupOperationsEnabled { get; }

    // The device supports shaderSharedInt64Atomics, so LDS 64-bit atomics can be
    // emitted as real 64-bit atomics instead of a non-atomic 32-bit pair.
    bool SharedInt64AtomicsEnabled { get; }

    // The device supports shaderBufferInt64Atomics, so a 64-bit buffer atomic (BUFFER_ATOMIC_*_X2) is
    // one 64-bit atomic instead of a pair of 32-bit ones, which is not atomic as a pair.
    bool BufferInt64AtomicsEnabled => false;

    // The device supports shaderImageInt64Atomics, so an atomic on a 64-bit image texel
    // (a 32_32 UINT image) can be compiled; without it such a program is rejected.
    bool ImageInt64AtomicsEnabled => false;

    // The device supports shaderDeviceClock, so a program can read a running clock.
    bool ShaderDeviceClockEnabled => false;
    bool ShaderSignedZeroInfNanPreserveFloat32Supported => false;

    // The device's shaderRoundingModeRTEFloat32 (ShaderCompileRequest.ShaderRoundingModeRteFloat32Supported).
    bool ShaderRoundingModeRteFloat32Supported => false;

    // The device was created with robustBufferAccess2: a storage buffer access past its descriptor's range reads zero and
    // writes nothing.
    bool RobustBufferAccess2Enabled => false;

    // The device was created with shaderFloat16 and converts f16 exactly under float controls (NativeFloat16Conversions).
    bool NativeFloat16Conversions => false;
    // The device was created with VK_KHR_shader_fma shaderFmaFloat16 (ShaderCompileRequest.SupportsFmaFloat16).
    bool SupportsFmaFloat16 => false;

    // Wave-wide tests compile as ballot compares instead of subgroup votes (ShaderCompileRequest.SubgroupVotesAsBallots).
    bool SubgroupVotesAsBallots => false;
    bool ExecGuardElisionEnabled => true;
    ShaderPrewarmList? ShaderPrewarm => null;
    GraphicsPrewarmList? GraphicsPrewarm => null;
    // The host makes a pixel pipeline with or without the LOD statistics counters, by whether
    // the title can read them yet (MipStatistics.TitleUsesCounters): a pixel pipeline made before
    // is not the one wanted after, so the pipeline cache keys on it. A host whose pipelines
    // never differ answers false and keeps one pipeline.
    bool PixelPipelinesFollowLodStatistics => false;

    bool PerVertexPixelInputsSupported => true;
    // The device writes the stencil reference from a pixel program (VK_EXT_shader_stencil_export).
    bool ShaderStencilExportSupported => false;
    bool ClipDistanceEnabled => false;
    bool ShaderDrawParametersSupported => false;

    // True when the host runs a merged local/hull + domain draw with tessellation stages (upstream's native path,
    // ShaderPipelineCache.ResolveGraphicsProgramsCore); a host that emulates tessellation (Metal) resolves such a
    // draw through GetTessellationPrograms and answers false.
    bool TessellationStagesSupported => true;

    bool MeshShadersSupported => false;

    MeshShaderLimits MeshLimits => default;
    uint MeshSubgroupSize => ComputeWave64Supported ? 64u : 32u;

    RenderHostLimits Limits { get; }

    // The device can blend with a second fragment output (dualSrcBlend).
    bool SupportsDualSourceBlend => false;

    // The depth bounds test is part of the host's pipeline object (min, max and enable). A host
    // that sets it as encoder state, or has no such test, answers false, and the bounds then stay
    // out of the pipeline key instead of splitting one pipeline per bounds a draw happens to use.
    bool DepthBoundsInPipelineState => true;

    // The device has the bindless heap set (descriptor indexing with update-after-bind and partially bound arrays, and
    // null descriptors): an image or sampler read from one heap V# at an index the host cannot evaluate becomes a heap
    // record instead of rejecting the program.
    bool SupportsBindlessHeap => false;

    // The host's translator implements storage image channel maps read from shader data (RuntimeImageSwizzle): the plan
    // then moves a storage image's destination select out of the specialization. False keeps the select in the
    // specialization (the MSL translator refuses a program that reads it from shader data).
    bool RuntimeImageSwizzlesSupported => false;

    // The device has shaderSampledImageArrayNonUniformIndexing enabled, so a program can read an element of a sampled
    // image array at an index that differs between lanes.
    bool NonUniformSampledImageIndexingEnabled => false;

    // The sample counts a pipeline without attachments can rasterize at.
    GpuSampleCount NoAttachmentSampleCounts { get; }

    bool TryResolveColorOutput(uint dataFormat, uint numberType, uint componentSwap, out Gen5PixelOutputKind outputKind, out Gen5ColorComponentMapping componentMapping);

    // Reads one guest dword the CPU may see; a range the GPU wrote is downloaded first.
    bool TryReadGuestWord(ulong address, out uint word);

    // Bracket one resource materialization's TryReadGuestWord calls on the calling thread.
    // Inside, a host may answer a word from guest bytes it read and checked once, when that
    // is the answer a word read would give; outside, every word is read afresh.
    void BeginGuestWordReads() { }

    void EndGuestWordReads() { }

    // Waits for recorded GPU work still writing these bytes, before shader code is hashed
    // and decoded out of guest memory: a title that moves its shader code into place with
    // a DMA copy otherwise has the decoder read whatever the bytes held before the copy.
    void SynchronizeShaderCode(ulong address, ulong size) { }

    // The words TryReadGuestWord is about to read for one level of a materialization program: a host that waits for
    // GPU-written memory per read may bring several of them in at once. The words read are the same.
    void PrepareGuestWordReads(ReadOnlySpan<ulong> addresses)
    {
    }

    // Whether PrepareGuestWordReads does anything: without it no materialization collects the addresses of its words.
    bool PreparesGuestWordReads => false;

    // Reads one guest dword only when no GPU work may still own the range.
    bool TryReadCleanGuestWord(ulong address, out uint word);

    // For an error report: why a clean read of the dword can fail (mapping and GPU ownership).
    string DescribeCleanRead(ulong address) => "";

    // On a thread resolving ahead of the GPU worker: a GPU write recorded since this resolution began covers memory it
    // read, and the worker's take will refuse the resolution (latched). For a verify to tell a resolution whose readers
    // straddle that write from a wrong answer. False on the worker.
    bool ConcurrentReadsSuperseded() => false;

    // Copies guest bytes the CPU already holds, without synchronizing. False when the GPU
    // may own the range (or, for a clean read, when a clean word read would be refused);
    // the resource cache then re-materializes instead of trusting a stale copy.
    bool TryReadResidentGuestBytes(ulong address, Span<byte> destination, bool clean) => false;

    // TryReadResidentGuestBytes for each range, compared with the recorded bytes where they
    // lie instead of copied out. True only when every range passed the same checks and is
    // equal; false when one differs or the host cannot compare in place.
    bool TryCompareResidentGuestBytes(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<int> offsets,
        ReadOnlySpan<byte> recorded) => false;

    // A program evaluation's recorded reads (SharpEmu.ShaderCompiler.Resources.GuestWordsComparer): true only when each
    // range of whole words passes the ownership tests a TryReadGuestWord of its words makes, recorded as those reads record
    // theirs, and holds the recorded bytes where those reads would find them (memory as it lies, or the pending copy that
    // writes the range); false when one differs, is owned otherwise, or the host cannot tell.
    bool TryCompareGuestWords(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> recorded) => false;

    // Whether TryCompareGuestWords can answer true; without it evaluations record no read proofs.
    bool ComparesGuestWords => false;

    // Whether recorded GPU work may still write this dword, answered without waiting. A
    // host that returns a delegate lets a shader whose data-only table words the GPU writes
    // be re-planned to load them on the device (DeviceDataLoads); null keeps them flattened.
    Func<ulong, bool>? DataWritePending => null;

    // As DataWritePending, but true as well for a store nobody evaluated the range of, which may write any address: the host
    // waits for that one too before it reads a word a buffer needs (DeviceBindingPlan). Null learns no buffer words.
    Func<ulong, bool>? BindingWritePending => null;
    bool TryCopyImage(in ImageRequest source, in ImageRequest destination) => false;

    uint[] NormalizeImageDescriptor(IShaderFrontend frontend, ReadOnlySpan<uint> words,
        ShaderStage stage, ulong shaderHash, string source) => frontend.NormalizeImageForResolution(words, stage, shaderHash, source, true);
    // Whether a CPU kernel prediction (ShaderPipelineCache.KernelEvaluation) can reach anything: the host answers
    // TryPeekResidentGuestBytes, TryPostKernelWrite or IRenderHost.NoteKnownGpuContents (and its command stream's
    // NoteKnownWrite). Without it no dispatch is evaluated on the CPU.
    bool ConsumesKernelPredictions => false;

    // A resident read that refuses instead of waiting for pending command-thread work.
    bool TryPeekResidentGuestBytes(ulong address, Span<byte> destination) => false;

    bool CpuWriteNeedsGpuData(ulong address, ulong size) => false;

    // Queues the words as a store at the current stream position when no earlier work may still touch the range.
    KernelWriteRefusal TryPostKernelWrite(ulong address, ReadOnlySpan<uint> words) => KernelWriteRefusal.Unsupported;

    // Creates the host module of one compiled permutation and returns its handle.
    ulong CreateShaderModule(IGuestCompiledShader shader, ShaderStage stage, ulong hash, ulong programId);

    PipelineHandle CreateGraphicsPipeline(GraphicsPipelineDescription description);

    // Creates the graphics pipeline without blocking the command stream on the host shader
    // compiler: false means the compile is still running, and carries on, and the caller
    // leaves the draw out; true hands over the finished pipeline. Asked only for a draw the
    // executor judged safe to leave out (RenderExecutor.MayLeaveOutWhileCompiling); a
    // backend that compiles cheaply keeps the blocking behaviour.
    bool TryCreateGraphicsPipeline(GraphicsPipelineDescription description, out PipelineHandle handle)
    {
        handle = CreateGraphicsPipeline(description);
        return true;
    }

    // The host implements WaitForGraphicsPipeline: a draw that must have its pipeline starts the compile with
    // TryCreateGraphicsPipeline and waits in WaitForGraphicsPipeline outside the pipeline cache's lock. False keeps
    // the compile blocking in CreateGraphicsPipeline under that lock.
    bool WaitsForGraphicsPipelines => false;

    // Blocks until the compile TryCreateGraphicsPipeline left running for this description is done. The caller holds no
    // pipeline cache lock, so programs of later draws resolve meanwhile.
    void WaitForGraphicsPipeline(GraphicsPipelineDescription description)
    {
    }

    // What the host knows of a pipeline a queued draw will ask for: Compiling (or done and waiting to be taken), Unwanted
    // (compiled ahead before, and no draw took it), or null when its compile may be started. The key is the caller's scratch
    // object: it is only compared. distance: how many queue items after the one running now the draw that will ask for it
    // runs; the host keeps a finished compile at least until then.
    PipelineAheadResult? KnownGraphicsPipeline(GraphicsPipelineKey key, int distance) => PipelineAheadResult.Refused;

    // Starts the compile TryCreateGraphicsPipeline would start for this pipeline, for a draw still queued, and takes nothing.
    // Speculative: a failure is reported only by the draw's own request, which compiles again. False when nothing started.
    bool StartGraphicsPipelineAhead(GraphicsPipelineDescription description, int distance) => false;

    // The same two for a queued dispatch's pipeline.
    PipelineAheadResult? KnownComputePipeline(ShaderProgram program, int distance) => PipelineAheadResult.Refused;

    bool StartComputePipelineAhead(ComputePipelineDescription description, int distance) => false;

    // A pixel program was created; the host can start compiling what depends on the program alone.
    void PixelProgramCreated(ShaderProgramInfo program, ulong module)
    {
    }

    // A vertex or mesh program was recorded for the prewarm under prewarmIdentity (ShaderPrewarmList.Identity); the host
    // records the states it compiles the program's pre-rasterization libraries with.
    void VertexProgramRecorded(ulong module, ulong prewarmIdentity)
    {
    }

    PipelineHandle CreateComputePipeline(ComputePipelineDescription description);

    Task? GetComputePipelineCompletion(ShaderProgram program) => null;

    // Creates the compute pipeline without blocking the command stream on the host
    // shader compiler: false means the compile is still running and the caller should ask
    // again, true hands over the finished pipeline. A backend that compiles cheaply keeps
    // the blocking behaviour.
    bool TryCreateComputePipeline(ComputePipelineDescription description, out PipelineHandle handle)
    {
        handle = CreateComputePipeline(description);
        return true;
    }

    // Whether TryCreateComputePipeline returns while the compile runs on another thread.
    bool CompilesComputePipelinesAsynchronously => false;

    // Starts the compile TryCreateComputePipeline would start for this pipeline, without waiting for it and without taking
    // its result, for a dispatch the command stream has just resolved (ShaderPipelineCache.StartComputePipeline, under the
    // cache's gate, on the resolving thread: the command thread, a deferred dispatch worker or the GPU worker). The later
    // TryCreateComputePipeline of the dispatch takes the compile it started. False when the host has no such start: the
    // cache then asks TryCreateComputePipeline itself, which may take and register a finished pipeline on that thread.
    bool TryStartComputePipeline(ComputePipelineDescription description) => false;
}
