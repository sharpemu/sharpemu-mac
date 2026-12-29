// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Rendering;

// A host buffer and the byte offset a guest address maps to inside it.
public readonly record struct BufferBinding(ulong Handle, ulong Offset);

// A dispatch whose groups the GPU computes from guest arguments that count threads (IRenderHost.PrepareThreadDispatch).
public interface IThreadDispatch : IDisposable
{
    void Dispatch();
}

// Registers indirect arguments before resource binding. Rebind acquires the current native view
// after resource preparation and is permitted only before GPU use;
// disposal retains a used allocation through the submission that last consumed it.
public interface IIndirectDispatchArguments : IDisposable
{
    void Rebind();
}

// The packet arguments of a draw the host keeps until the next flip.
public readonly record struct TargetlessDrawArguments(ulong SubmitId, bool Indexed, GpuCommands.DrawIndexedArguments Indexed_, GpuCommands.DrawAutoArguments Auto);

public readonly record struct RenderHostLimits(uint MaxFramebufferWidth, uint MaxFramebufferHeight, uint MaxViewportWidth, uint MaxViewportHeight);

public readonly record struct ColorAttachmentAcquisition(
    ResourceSlotIdentifier Image,
    GpuImageHandle View,
    uint Samples,
    bool MetadataClear,
    GpuClearColor MetadataClearValue)
{
    // Upstream types these as the Vulkan image cache's PackedColorBinding and CachedImage, which live in the Vulkan backend
    // assembly here; they implement the neutral interfaces below. Packed is the proxy binding of a packed color format the
    // backend cannot attach directly (null otherwise); the recorder converts the clear with its Encoding and passes it
    // through to RenderingAttachment.
    internal IPackedColorAttachment? Packed { get; init; }

    // The image the view belongs to.
    internal IAttachmentImage? Backing { get; init; }
}

// A backend's binding of a packed color target through a proxy attachment (upstream's PackedColorBinding): the shared
// recorder reads only the encoding, to convert the clear value into the proxy's channel order.
internal interface IPackedColorAttachment
{
    PackedColorTarget Encoding { get; }
}

// A backend image an attachment view belongs to (upstream's CachedImage): passed through the shared recorder to the
// rendering state for the backend's mixed-sample scope, never read here.
internal interface IAttachmentImage
{
}

public readonly record struct DepthAttachmentAcquisition(GpuImageHandle View, uint Samples, bool MetadataClear, bool StencilMetadataClear = false);

public readonly record struct ScissorRectangle(int Left, int Top, int Right, int Bottom)
{
    public bool IsSet => Left != 0 || Top != 0 || Right != 0 || Bottom != 0;

    public bool IsValid => Right > Left && Bottom > Top;

    public ScissorRectangle Offset(int x, int y) => new(Left + x, Top + y, Right + x, Bottom + y);

    public ScissorRectangle Intersect(in ScissorRectangle other) =>
        new(Math.Max(Left, other.Left), Math.Max(Top, other.Top), Math.Min(Right, other.Right), Math.Min(Bottom, other.Bottom));
}

// The state the host records before every draw.
public readonly record struct DynamicDrawState(
    float ViewportX,
    float ViewportY,
    float ViewportWidth,
    float ViewportHeight,
    float ViewportMinDepth,
    float ViewportMaxDepth,
    ScissorRectangle Scissor,
    float LineWidth,
    float BlendRed,
    float BlendGreen,
    float BlendBlue,
    float BlendAlpha,
    bool DepthTestEnabled,
    bool DepthWriteEnabled,
    GpuCompareOp DepthCompare,
    bool DepthBiasEnabled,
    float DepthBiasConstantFactor,
    float DepthBiasClamp,
    float DepthBiasSlopeFactor,
    bool DepthBoundsTestEnabled,
    float DepthMinBounds,
    float DepthMaxBounds,
    bool StencilTestEnabled,
    StencilMasks FrontStencil,
    StencilMasks BackStencil,
    uint ColorWriteCount,
    byte ColorWriteEnableMask,
    // Set when front- and back-facing triangles take different biases: DepthBiasConstantFactor
    // and DepthBiasSlopeFactor then bias the front faces only, and these two the back faces.
    bool DepthBiasPerFace = false,
    float DepthBiasBackConstantFactor = 0f,
    float DepthBiasBackSlopeFactor = 0f,
    // The bias of points and lines, which take the front offset under POLY_OFFSET_PARA_ENABLE
    // whatever the triangle faces take.
    float DepthBiasPointLineConstantFactor = 0f,
    float DepthBiasPointLineSlopeFactor = 0f,
    uint DepthCountControl = 0,
    // The stencil operations and compares of front- and back-facing triangles (DB_STENCIL_CONTROL, DB_DEPTH_CONTROL).
    StencilOperations FrontStencilOperations = default,
    StencilOperations BackStencilOperations = default,
    // The guest's depth clamp range (Vulkan: VK_EXT_depth_clamp_control); the defaults leave [0, 1].
    float DepthClampMin = 0f,
    float DepthClampMax = 1f,
    // PA_SU_POINT_SIZE and PA_SU_POINT_MINMAX in pixels (full sizes: the registers hold half sizes in 12.4 fixed point).
    // A point whose vertex program exports no size takes Width x Height; an exported size is clamped to [Min, Max].
    float PointWidth = 1f,
    float PointHeight = 1f,
    float PointSizeMin = 0f,
    float PointSizeMax = 8191.875f,
    // GE_CNTL's break at the end of an instance: a mesh workgroup holds vertices of one instance only.
    bool BreakMeshAtInstance = false,
    // Where sample 0 lies in the four pixels of a quad (PixelSampleZero.PackLocations), for a pixel program that reads it as draw
    // state; zero unless the host takes it (IRenderHost.TakesSampleLocationsPerDraw).
    uint SampleZeroLocations = 0);

// The host-side descriptors of one shader stage, prepared before the draw or dispatch records.
public interface IPreparedBindings
{
    ShaderStageResources Stage { get; }
}

// Keeps every prepared binding and the stream ring contents intact until the draw or dispatch is recorded.
public interface IResourcePreparation : IDisposable
{
}

public readonly record struct DrawScopeToken(long Scope, ulong Lookups, long Metadata)
{
    public bool IsActive => Scope != 0;
}

// What moved the image state a DrawScopeToken holds. All: Lookups and Metadata together, also while no scope is active. Own: the
// calling thread's share of it so far. OwnChanges: those of its moves that were more than a lookup settling metadata keys whose
// GPU work had completed, and the clears it applied to images, which need not move anything.
public readonly record struct DrawScopeMoves(ulong All, long Own, long OwnChanges)
{
    public static ulong AllOf(DrawScopeToken token) => token.Lookups + (ulong)token.Metadata;
}

// The vertices of a draw about to be recorded. VertexCount is zero when they are not known here (an indirect draw, or
// indices the host makes itself); IndexAddress is the guest address of an indexed draw's first index, zero for a draw
// of the vertices FirstVertex names. VertexInput holds the streams and buffers its vertex program reads.
public readonly record struct UpcomingDraw(
    uint VertexCount,
    uint FirstVertex,
    VertexInputInfo? VertexInput = null,
    ulong IndexAddress = 0,
    GpuIndexType IndexType = GpuIndexType.Uint16,
    int VertexOffset = 0);

// Everything the executor needs from the renderer, the caches and the pipeline objects.
public interface IRenderHost
{
    bool TryCopyImage(in ImageRequest source, in ImageRequest destination) => false;

    // Diagnostics: who owns or last waited for these guest bytes on the host (ParallelProgramPrefetch census).
    string DescribeGuestRangeForDiagnostics(ulong address, ulong size) => "unavailable";

    int BeginImageSnapshot(IPreparedBindings? pixelBindings) => 0;

    int BeginComputeImageSnapshot(IPreparedBindings bindings) => 0;

    void EndComputeImageSnapshot(int sequence, IPreparedBindings bindings) { }

    void TraceComputeInputs(in ShaderStageResources stage, ulong indirectArguments, uint groupsX, uint groupsY, uint groupsZ) { }

    void EndImageSnapshot(int sequence, ReadOnlySpan<ColorTargetState> targets) { }

    // Records a draw's color-target base for the image-clear trace; see docs/image-clear-tracing.md.
    void TraceDrawTarget(string disposition, ulong address, ulong pixelShaderAddress, ulong vertexShaderAddress) { }

    DrawScopeToken DrawScope => default;

    // Who moved DrawScope, for the verify modes of the kept targets; null from a host that does not tell.
    DrawScopeMoves? DrawScopeMoves => null;

    // The host's DrawScope stays valid across draws whose programs and other context differ, so the
    // recorder may reuse attachments whenever the target registers are unchanged (RenderExecutor.WideTargetReuse).
    bool ReusesTargetsAcrossPrograms => false;

    // A draw given the previous draw's attachments (RenderRecorder.TryRestoreAttachments): the host
    // keeps what its last acquisitions recorded about them, as if this draw had acquired them again.
    void KeepAttachments()
    {
    }

    void KeepDepthAttachment(in DepthAttachmentState depth)
    {
    }

    RenderHostLimits Limits { get; }

    bool SupportsNativeRectangles => false;

    bool SupportsTessellation => false;

    bool SupportsLastProvokingVertex => false;

    // The host draws last-provoking-vertex draws whose pixel program reads a flat or per-vertex input, and point
    // polygon-mode draws, by rewriting their vertex order on the CPU as it records them (Metal: MetalPrimitiveRewrite), so
    // such a draw has to reach it with its counts and its indices known: the executor reads an indirect draw's arguments
    // itself, and an indexed draw's indices when GPU work may still write them, in stream order
    // (RenderExecutor.RoutesForVertexOrderRewrite). Whether the pixel program reads a flat or per-vertex input is decided
    // from the draw's resolved program; an indirect draw routed to the GPU on an earlier draw's answer that no longer holds
    // is started again on the CPU path before any of it is recorded (RenderExecutor.ResolvedDrawRoutesForVertexOrderRewrite).
    bool RewritesVertexOrderOnCpu => false;

    // A draw routed for that rewrite reads [address, address + size) on the CPU: an indirect record (indirect: true), read
    // whatever this returns, or an index range, which the executor copies in stream order only when this returns true.
    // True when recorded GPU work may still write the range, so the read waits for it (on Metal a queue drain). The host
    // counts both (rewrite_cpu_reads, rewrite_cpu_waits on Metal's PERF line). It is the only host question for such an
    // indirect record: NoteIndirectArgumentsReadOnCpu is not also called for it (RenderExecutor.NoteCpuArgumentsRead).
    bool NoteVertexOrderRead(ulong address, ulong size, bool indirect) => true;

    // The device writes the stencil reference from a pixel program (VK_EXT_shader_stencil_export).
    bool SupportsShaderStencilExport => false;

    // A draw may bind color attachments with fewer samples than its depth attachment
    // (VK_NV_framebuffer_mixed_samples or VK_AMD_mixed_attachment_samples).
    bool SupportsMixedAttachmentSamples => false;

    // Called before the attachments of a draw whose one-sample color attachments pair with a multisample depth attachment on a
    // device without SupportsMixedAttachmentSamples: the host draws the scope through multisample temporaries
    // (RenderingState.SubstitutedColorSamples). A host that cannot refuses here, before the draw consumes any state.
    void PrepareMixedSampleFallback() { }

    IImageFormatSupport FormatSupport { get; }

    // True while a command buffer is recording.
    bool IsRecording { get; }

    bool IsRecordingWorker => false;

    void RunPendingOperations();

    void SetDebugInformation(RecordedOperation operation, ulong submitId, uint argument0, uint argument1, uint argument2, uint argument3, ulong argument4);

    bool TryReadGuest(ulong address, Span<byte> destination);

    // TryReadGuest without a wait: false as well when the bytes are ones the GPU has yet to write. For a read that only
    // tells whether a shortcut applies, where waiting for the GPU costs more than the shortcut saves.
    bool TryReadGuestIfLanded(ulong address, Span<byte> destination) => TryReadGuest(address, destination);

    // The part of the range that is mapped from its start; zero when the start is unmapped.
    ulong ClampMappedSize(ulong address, ulong size);

    // Index fetches may be skipped when there is no mapping at the start.
    ulong ClampMappedIndexSize(ulong address, ulong size) => ClampMappedSize(address, size);

    // Whether GPU work may have written the range (or may still write it before the reader runs): false only when its
    // guest bytes are the ones the GPU would read, so the CPU can read them now without waiting for the GPU.
    bool MayHoldGpuWrites(ulong address, ulong size) => true;

    ResourceSlotIdentifier FindImage(ref ImageRequest request, bool exactFormat);
    ResourceSlotIdentifier FindAttachment(ref ImageRequest request, ref GpuExtent2D extent, bool exactFormat);

    void BindRenderTarget(ResourceSlotIdentifier image);

    bool HoldsImage(ResourceSlotIdentifier image) => true;

    void ResetBindings();

    // Finds the image again when it changed, makes the view and resolves a metadata clear.
    ColorAttachmentAcquisition AcquireColorAttachment(in ColorTargetState target);

    // Makes the view and consumes the metadata clear state; the transition follows in a second call.
    DepthAttachmentAcquisition AcquireDepthAttachment(in DepthAttachmentState depth);

    void TransitionDepthAttachment(in DepthAttachmentState depth, GpuImageAspect writeAspects);

    BufferBinding NullBuffer { get; }

    BufferBinding ObtainBuffer(ulong address, ulong size, bool isWritten);

    void PrepareBufferAllocations(ReadOnlySpan<SharpEmu.HLE.GpuMemory.GuestSpan> ranges) =>
        throw new NotSupportedException("The render host does not support tessellation buffer preparation.");

    // The device address of a guest range's cached buffer, for shaders that read it through a physical pointer.
    ulong ObtainBufferDeviceAddress(ulong address, ulong size, bool isWritten) =>
        throw new NotSupportedException("The render host does not expose buffer addresses for tessellation.");

    void TraceVertexBuffer(ulong shaderHash, VertexAttributeResource attribute, VertexInputBuffer input,
        BufferBinding binding, ulong requestedBytes, ulong acquiredBytes) { }

    // Copies host bytes into the stream ring for the current recording.
    BufferBinding UploadTransient(ReadOnlySpan<byte> data, uint alignment);

    // The host runs a tessellated draw as a hull kernel and a patch draw through its own
    // tessellator (RenderExecutor.Tessellation.cs): BindHullLaunch, PrepareTessellationFactors
    // and DrawPatches.
    bool SupportsTessellationEmulation => false;

    // Binds the hull kernel's launch to the dispatch recorded next: the patch count (every instance's
    // patches, instance after instance), the first instance and the patches of one instance
    // (Gen5TessellationLaunch.HullLaunchBufferIndex), and each control point's vertex index in the
    // patch order of one instance (HullVertexBufferIndex).
    void BindHullLaunch(ReadOnlySpan<uint> vertexIds, uint patchCount, uint firstInstance, uint instancePatches) =>
        throw new NotSupportedException("The renderer does not run tessellated draws.");

    // After the hull kernel's dispatch: the host's tessellation factors for the next DrawPatches,
    // from the guest's factor ring at ringAddress (four floats per triangle patch, the edges and
    // the inside; six per quad patch, four edges and two inside), clamped to the guest's
    // VGT_HOS_MIN/MAX_TESS_LEVEL. A patch with an edge factor that is not above zero is culled, as
    // the guest's tessellator culls it.
    void PrepareTessellationFactors(ulong ringAddress, uint patchCount, bool quad, float minFactor, float maxFactor) =>
        throw new NotSupportedException("The renderer does not run tessellated draws.");

    // Draws patchCount patches of each instance with the factors PrepareTessellationFactors made
    // (each instance's own); the bound pipeline's vertex function is the domain program's
    // post-tessellation form, which finds an instance's patches in the off-chip buffer from the
    // patch count and first instance (Gen5TessellationLaunch.DomainLaunchBufferIndex).
    void DrawPatches(uint controlPoints, uint patchCount, uint instanceCount, uint firstInstance) =>
        throw new NotSupportedException("The renderer does not run tessellated draws.");

    ulong UploadMeshVertexIndices(ReadOnlySpan<uint> indices) =>
        throw new NotSupportedException("The renderer does not support indexed mesh inputs.");

    bool TryGetMeshIndexAddress(ulong address, ulong size, out ulong deviceAddress)
    {
        deviceAddress = 0;
        return false;
    }

    bool TryGetMeshIndexGroups(in MeshIndexGroupRequest request, out MeshIndexGroupTable groups)
    {
        groups = default;
        return false;
    }

    // The address of the MeshLocalDataPool buffer, in units of its alignment.
    uint GetMeshLocalDataPool() => throw new NotSupportedException("The renderer has no local data pool for mesh programs.");

    bool SupportsIndirectMeshDraw => false;

    IIndirectMeshDraw PrepareIndirectMeshDraw(in IndirectMeshDrawRequest request) =>
        throw new NotSupportedException("The renderer does not support indirect mesh inputs.");

    void BindVertexBuffers(ReadOnlySpan<BufferBinding> bindings, VertexInputInfo input);

    void BindIndexBuffer(BufferBinding binding, GpuIndexType type);

    // The guest address and byte size the index buffer just bound was read from; address 0
    // when the indices are host data (an upload or an expanded primitive-restart stream) and
    // so name no guest range. A backend that derives per-range data from the indices uses it.
    void NoteIndexSource(ulong guestAddress, ulong size)
    {
    }

    // A draw or dispatch whose program reaches guest memory through the device-address page
    // table is about to be prepared: called before BeginPreparation, so a backend can settle
    // guest memory such a program may reach (and end its command buffer) while that is safe.
    // The stages carry the programs and the device-address ranges evaluated for this draw.
    void BeforeDeviceAddressPreparation(ReadOnlySpan<ShaderStageResources> stages)
    {
    }

    // Whether the host still owes a store into guest memory that a reader recorded now must wait for (a
    // command-processor write the host lands when its submission completes). With none owed this is one field
    // read, and a draw or dispatch skips LandOwedStoresBeforePreparation and the walk of its ranges.
    bool OwesStoresBeforePreparation => false;

    // A draw or dispatch is about to be prepared while OwesStoresBeforePreparation: called before BeginPreparation
    // with its stages and the other guest ranges it reads (vertex, index and indirect-argument buffers, colour and
    // depth targets), so the host lands the stores into them where ending the command buffer is safe. Inside the
    // preparation the draw has taken ring space and bound resources that belong to the open command buffer.
    void LandOwedStoresBeforePreparation(ReadOnlySpan<ShaderStageResources> stages, ReadOnlySpan<(ulong Address, ulong Size)> ranges)
    {
    }

    // A draw or dispatch that waits for its pipeline rather than being left out or suspended is
    // about to be prepared: called before BeginPreparation (and BeforeDeviceAddressPreparation),
    // so a backend can wait for the compiles of its programs where it may still serve work that
    // waits for a packet boundary; inside the preparation it may not. An invalid program is none.
    void AwaitProgramsBeforePreparation(ShaderProgram first, ShaderProgram second)
    {
    }

    // A dispatch waits for its pipeline: blocks until completion, the compile's (IShaderPipelineProvider.
    // GetComputePipelineCompletion), is done. A host may start the compiles of later work meanwhile.
    void WaitForComputePipeline(ShaderProgram program, Task completion) => VideoOut.HostWindowPump.Wait(completion);

    // Opens the preparation scope; a ring wrap inside it is refused, and disposal releases it on every path.
    IResourcePreparation BeginPreparation();

    // Changes whenever a buffer owner is unregistered; buffers bound before a change are bound again (RebindBuffers).
    long BufferOwnerGeneration => 0;

    long CurrentItemSequence => 0;

    // The open pass holds guest fills that land at its end, or before a draw BeginRendering finds may read them.
    bool HoldsPassFills => false;

    void SealDrawReplay()
    {
    }

    bool TryReplayDraw(in PipelineHandle pipeline, in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive) => false;

    // Whether a draw whose vertex or pixel program reads a flattened resource table may seal a replay basis: the host
    // replays such a draw by binding the sealed draw's upload of the table, which is only sound while that upload stands
    // (the engine calls TryReplayDraw only with the same table words). A host that does not keep that rule answers false.
    bool ReplaysTableDraws => false;

    // Draw repeat (DrawRepeat, RenderRecorder.Repeat.cs). The stream items the worker has finished plus the commands other
    // threads ran on it, so two items are adjacent only when it moved by one between them; 0 when the host does not count
    // its items, which refuses every repeat.
    long DrawRepeatItem => 0;

    // After a draw recorded as one plain native draw call: whether the host can draw it again with only another index
    // range or other counts (the draw branch, the face passes), keeping the bindings it was encoded with. False disarms.
    bool ArmDrawRepeat(bool indexed) => false;

    // Once the armed draw's item has ended (its binding reset included): what its bindings stand on.
    void SealDrawRepeat()
    {
    }

    // Whether everything the sealed draw bound still stands (Count) or which part moved; disarms on a refusal.
    DrawRepeat.Refusal CheckDrawRepeat() => DrawRepeat.Refusal.HostOff;

    // Encodes the sealed draw again from this index range with these counts and offsets (CheckDrawRepeat passed: the
    // encoder still holds everything else it was drawn with), and seals it for the item after this one.
    void RepeatDrawIndexed(BufferBinding index, GpuIndexType type, uint indexCount, uint instanceCount, uint firstIndex,
        int vertexOffset, uint firstInstance) => throw Fatal("This host repeats no draw.");

    // The same for a sealed draw without an index buffer. rebound: a delta (DrawDeltaIndexed), whose bindings are sent first and
    // whose caller seals it.
    void DrawSealedNonIndexed(uint vertexCount, uint instanceCount, uint firstVertex, uint firstInstance, bool rebound) =>
        throw Fatal("This host repeats no draw.");

    // Whether a delta without an index buffer may leave its record's counts to the GPU: PrepareIndirectDraw and DrawDeltaIndirect in
    // the open pass, with no BeginRendering between them.
    bool DrawsDeltasIndirect => false;

    // DrawSealedNonIndexed for a delta whose counts the GPU reads from these (guarded, prepared) arguments.
    void DrawDeltaIndirect(BufferBinding arguments) => throw Fatal("This host draws no delta.");

    // SHARPEMU_DRAW_REPEAT=verify: the state the last armed draw was encoded with besides its index buffer, as named
    // values.
    IReadOnlyList<(string Name, object? Value)> DescribeDrawRepeatState() => [];

    // The index buffer the armed draw was last drawn from.
    BufferBinding BoundIndexBuffer => default;

    // SHARPEMU_DRAW_REPEAT=verify: the same range, or two staged copies with the same bytes.
    bool SameBufferBytes(BufferBinding left, BufferBinding right, ulong size) => left == right;

    // Draw delta (DrawDelta, RenderRecorder.DrawDelta.cs): right after CheckDrawRepeat passed, whether the draw may be bound
    // through the replay without a preparation of its own (Count), or what its full path has to do first (CommitDue) or finds
    // moved (HostMoved).
    DrawDelta.Refusal CheckDrawDelta() => DrawDelta.Refusal.HostMoved;

    // Opens the preparation a replay restores into (TryReplayDraw, TryReplayDrawTables), with no commit and none of the work a
    // new draw's preparation begins with: CheckDrawDelta refused where one is due.
    IResourcePreparation BeginDrawDelta() => throw Fatal("This host draws no delta.");

    // Encodes the sealed draw again with what the replay just bound, from this index range with these counts and offsets.
    // ResetBindings and SealDrawRepeat follow.
    void DrawDeltaIndexed(BufferBinding index, GpuIndexType type, uint indexCount, uint instanceCount, uint firstIndex,
        int vertexOffset, uint firstInstance) => throw Fatal("This host draws no delta.");

    // SHARPEMU_DRAW_DELTA=verify: DescribeDrawRepeatState as a draw with these stages leaves it. An entry of a stage bound
    // again (vertexTable, pixelTable) whose value only the binding gives holds DrawRepeat.Rebound.
    IReadOnlyList<(string Name, object? Value)> DescribeDrawDeltaState(in ShaderStageResources vertex, in ShaderStageResources pixel,
        bool pixelActive, bool vertexTable, bool pixelTable) => [];

    // Whether TryReplayDraw, TryReplayDrawTables, the recipes and a delta take a stage that reads guest memory through device
    // addresses and stores nothing through them: its ranges are bound again at every replay, as BindResources binds them.
    bool ReplaysPointerReads => false;

    // SHARPEMU_DRAW_REPLAY_POINTER_READS=verify and the verify of repeats and deltas, inside the open preparation: replays the sealed draw for these stages, keeps
    // what that left bound and named, and puts the preparation back as it was opened. False: the replay refused the draw.
    // CompareDrawReplay, after the full path of the same draw committed its bindings, says what differs (null: nothing).
    // compared: false when a commit between the two left nothing to compare.
    bool ExpectDrawReplay(in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive, bool vertexTable, bool pixelTable) => false;

    string? CompareDrawReplay(out bool compared)
    {
        compared = false;
        return null;
    }

    void SealDispatchReplay()
    {
    }

    // replaceTable: the stage differs from the sealed dispatch only in its flattened resource table, which the replay
    // uploads again and binds by pushing that one descriptor.
    bool TryReplayDispatch(in PipelineHandle pipeline, in ShaderStageResources stage, bool replaceTable) => false;

    // Whether a draw that differs from the sealed one only in the buffers or the flattened table of a stage that runs the program
    // is offered to TryReplayDrawTables. The recording worker's rule: such a stage finds both through a table block.
    bool RebindsReplayedStages(ShaderProgramInfo? program) =>
        IsRecordingWorker && program?.Bindings is { UsesTableBlock: true, UsesPushData: true };

    // Which draw the one after a TryReplayDrawTables is compared with: the replayed one, when the host keeps what that one
    // bound, or still the sealed one, when it keeps that.
    bool KeepsReboundDraw => false;

    // vertexTable, pixelTable: the stages whose buffers or table differ from the sealed draw's.
    bool TryReplayDrawTables(in PipelineHandle pipeline, in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive,
        bool vertexTable, bool pixelTable) => false;

    // Draw recipes (DrawRecipes, RenderRecorder.Recipes.cs): whether the host keeps what it prepared for a sealed draw's
    // programs, images and samplers beyond the draws right after it.
    bool KeepsDrawRecipes => false;

    // Right after SealDrawReplay of a draw the full path recorded: what LoadDrawRecipe needs to bind its images and samplers
    // again, or null (refusal says why).
    object? KeepDrawRecipe(out DrawRecipes.CaptureRefusal refusal)
    {
        refusal = DrawRecipes.CaptureRefusal.Unsealed;
        return null;
    }

    // Confirms the recipe's images and samplers as a full path would find them now and puts it in the place of the sealed
    // draw, for a TryReplayDrawTables of all its stages. The caller binds the vertex buffers after that one. Any other answer
    // than Count bound nothing.
    DrawRecipes.Refusal LoadDrawRecipe(object recipe) => DrawRecipes.Refusal.Rendering;

    // SHARPEMU_DIRECT_DRAWS=verify: works out what the recipe would bind for these stages without leaving it bound, and
    // after the full path of the same draw committed its bindings, what differs (null: nothing). compared: false when a
    // commit between the two left nothing to compare.
    DrawRecipes.Refusal ExpectDrawRecipe(object recipe, in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive) =>
        DrawRecipes.Refusal.Rendering;

    string? CompareDrawRecipe(out bool compared)
    {
        compared = false;
        return null;
    }

    void RebindBuffers(IPreparedBindings prepared)
    {
    }

    IPreparedBindings PrepareBindings(in ShaderStageResources stage);

    void UpdateTessellationData(IPreparedBindings prepared, uint[] data) =>
        throw new NotSupportedException("The render host does not support tessellation runtime data.");

    void PrepareDeviceAddresses();

    // True when a draw or dispatch whose pipeline is still compiling may be left for
    // later: the packet suspends and runs again once the compile finishes, so the
    // command stream serves its other queues meanwhile. A host that cannot do that
    // keeps waiting for the compile in place, because a one-shot dispatch that is
    // skipped never runs, and a later packet may be waiting on what it would write.
    bool SupportsPipelineSuspend => false;

    // The last draw or dispatch could not run: its pipeline is still compiling.
    void NotePipelineNotReady()
    {
    }

    // True when a draw whose pipeline is still compiling may be left out of the frame instead
    // of waiting for the compile (RenderExecutor.MayLeaveOutWhileCompiling decides which).
    bool LeavesOutDrawsWhileCompiling => false;

    // True when such a draw may write depth or stencil too: the host's part below then answers
    // for the depth target as for the colour targets.
    bool LeavesOutDepthWritesWhileCompiling => false;

    // True when one that writes depth or stencil may do so without a colour target too: a shadow map or a depth prepass.
    bool LeavesOutDepthOnlyWhileCompiling => LeavesOutDepthWritesWhileCompiling;

    // True when such a draw may write mip statistics (texture-streaming feedback) too.
    bool LeavesOutMipStatisticsWhileCompiling => false;

    // Why the executor would not leave out the draw it asks about next (diagnostics; a literal).
    void NoteLeaveOutRefused(string reason)
    {
    }

    // The host's part of that decision, for the attachments the draw has just acquired: true
    // only for targets it knows are rebuilt from nothing every frame, so that the frame being
    // recorded is the only one that misses the draw.
    bool MayLeaveOutWhileCompiling(in RenderingState rendering) => false;

    // The same with what the draw does to its targets, for a host that knows more kinds of them. blends: it blends into every
    // colour target, over what other draws put there.
    bool MayLeaveOutWhileCompiling(in RenderingState rendering, in DynamicDrawState draw, bool blends) =>
        MayLeaveOutWhileCompiling(in rendering);

    void BindResources(IPreparedBindings prepared);

    void CommitBindings(GpuBindPoint bindPoint, in PipelineHandle pipeline, ReadOnlySpan<IPreparedBindings> stages);

    void SetDynamicState(in DynamicDrawState state);

    void BeginRendering(in RenderingState state);

    void EndRendering();

    // Ends the pass for a stated reason ("release", "barrier" or "dispatch"), for a host that
    // reports why passes ended; the others just end it.
    void EndRendering(string why) => EndRendering();

    // Ends the pass for a counted reason; a host that does not count them treats it as any other end.
    void EndRendering(ScopeBreak reason) => EndRendering(reason.ToString());

    // Whether a texture bound for the draw being prepared reads the depth attachment's subresources.
    bool SamplesDepthAttachment(in DepthAttachmentState depth) => true;

    /// <summary>
    /// Whether a pass may attach a depth target of this many samples, more than its colour targets have: the
    /// host then draws the pass at the colour's sample count against a stand-in for the depth.
    /// <paramref name="sameAtOneSample"/>: the draw leaves the same picture that way (MixedSampleRules.SameAtOneSample).
    /// </summary>
    bool SupportsMixedDepthSamples(uint depthSamples, bool sameAtOneSample) => false;

    /// <summary>
    /// Whether the color attachments of one draw may differ in sample count (CB_COLORn_ATTRIB.NUM_FRAGMENTS is each
    /// target's own). The host draws at the highest count, through temporaries for the attachments below it
    /// (<see cref="RenderingState.SubstitutedColorSamples"/> is the lowest count) and into the others directly.
    /// </summary>
    bool SupportsMixedColorSamples => false;

    /// <summary>
    /// Whether a pixel program reads the programmed location of sample 0 as state of its draw
    /// (<see cref="DynamicDrawState.SampleZeroLocations"/>, PixelSampleZero.PerDrawFlag). The locations are part of the program
    /// otherwise, which is then another one whenever the guest moves them.
    /// </summary>
    bool TakesSampleLocationsPerDraw => false;

    // The next draw stores to buffers or storage images; called before its BeginRendering.
    void PrepareMemoryWritingDraw() { }

    // The first host draw call the next BeginRendering is for, so a host can choose its
    // render pass's load actions from what that draw covers: its pipeline and the vertices
    // it draws.
    void NoteUpcomingDraw(in PipelineHandle pipeline, in UpcomingDraw draw) { }

    void BindPipeline(GpuBindPoint bindPoint, in PipelineHandle pipeline);

    void Draw(uint vertexCount, uint instanceCount, uint firstVertex, uint firstInstance);

    void DrawIndexed(uint indexCount, uint instanceCount, uint firstIndex, int vertexOffset, uint firstInstance);

    // One indexed draw whose counts the GPU reads from the buffer (VkDrawIndexedIndirectCommand layout).
    bool CanShareIndexedBindings(IPreparedBindings stage, ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth) => false;

    // True when the host guards GPU-read indirect draw/dispatch arguments via a compute clamp pass. Draws read the guest's
    // record as it is otherwise; a dispatch goes through GuardIndirectDispatch either way.
    bool GuardsIndirectArguments => false;

    // Clamps and copies one or more GPU-read indexed indirect draw argument structs into scratch slots before Graphics bindings commit.
    BufferBinding GuardIndirectIndexedDraw(BufferBinding arguments, uint boundIndexRange, ReadOnlySpan<uint> offsets) => arguments;

    // Clamps and copies one GPU-read non-indexed indirect draw argument struct into a scratch slot before Graphics bindings commit.
    BufferBinding GuardIndirectDraw(BufferBinding arguments) => arguments;

    // Guards the records of one draw without leaving the open rendering scope; false when that needs its own guard pass.
    bool TryGuardIndirectDrawInScope(BufferBinding arguments, bool indexed, uint boundIndexRange, ReadOnlySpan<uint> offsets,
        out BufferBinding guarded)
    {
        guarded = default;
        return false;
    }

    bool TryGuardKnownIndirectDraw(ulong address, bool indexed, uint boundIndexRange, ReadOnlySpan<uint> offsets, out BufferBinding guarded)
    {
        guarded = default;
        return false;
    }

    void DrawIndexedIndirect(BufferBinding arguments) =>
        throw new NotSupportedException("The render host does not draw from indirect arguments.");

    // Called before the BeginRendering of a draw whose counts the GPU reads from the buffer
    // (guest address argumentsAddress), so a host that must turn them into a launch of its
    // own (a mesh grid) can encode that work where no pass is open. indexLimit bounds an
    // indexed draw's count, as the bound index range does.
    void PrepareIndirectDraw(in PipelineHandle pipeline, ulong argumentsAddress, BufferBinding arguments, bool indexed, uint indexLimit) { }

    // One non-indexed draw whose counts the GPU reads from the buffer (VkDrawIndirectCommand layout).
    void DrawIndirect(BufferBinding arguments) =>
        throw new NotSupportedException("The render host does not draw from indirect arguments.");

    // True when the host can hand this vertex program an indirect draw with its arguments
    // (argumentsSize bytes at argumentsAddress) still in guest memory. A host that runs the
    // program as a mesh pipeline sizes the launch grid from the counts; unless it builds that
    // grid on the GPU in PrepareIndirectDraw, it answers false and the executor resolves such
    // a draw from guest memory before the pass begins. No draw is dropped either way.
    bool TakesIndirectDrawArguments(ShaderProgram vertexProgram, ulong argumentsAddress, ulong argumentsSize) => true;

    // Reads an indirect draw's record when no recorded GPU work can still write it, so the draw can be issued with its
    // counts (RenderRecorder.TakeFinalRecord). False keeps the draw indirect.
    bool TryReadFinalIndirectRecord(ulong address, Span<byte> record) => false;

    // The same words for a draw that is only asked whether it draws anything (RenderExecutor.TrySkipEmptyAutoDraw). False
    // when GPU work may still write them, or reading them would first have to bring them up to date.
    bool TryReadFinalDrawCounts(ulong address, Span<byte> record) => false;

    // True when a targetless indirect draw that cannot be retained for replay may keep its
    // counts on the GPU; otherwise every targetless indirect draw is resolved first.
    bool TakesTargetlessIndirectDrawArguments => false;

    // Called before the executor reads an indirect draw's arguments on the CPU; a host may count it.
    void NoteIndirectArgumentsReadOnCpu(ulong address, ulong size) { }

    // The same question for a rectangle list. A host that draws each rectangle as one
    // patch sizes the draw from the index count, which an indirect patch draw cannot
    // read in the guest's argument layout, so the executor resolves such a draw first.
    bool TakesIndirectRectangleListArguments => true;

    // True when the host draws a GpuPrimitiveTopology.TriangleFan pipeline as fans. A host
    // without fans answers false: the executor then draws triangle fans, polygons and quad
    // lists as indexed triangle lists it builds from the draw's vertices or indices, which
    // needs their counts, so such an indirect draw is resolved on the CPU first.
    bool DrawsTriangleFans => true;

    // The same for a non-indexed rectangle list with this vertex input; a host may build
    // its patch draw on the GPU in PrepareIndirectDraw.
    bool TakesIndirectAutoRectangleListArguments(VertexInputInfo vertexInput, ulong argumentsAddress, ulong argumentsSize) =>
        TakesIndirectRectangleListArguments;

    // The same for an indexed rectangle list with this vertex input, whose count the bound
    // index range limits to indexLimit (uint.MaxValue when unbounded).
    bool TakesIndirectIndexedRectangleListArguments(
        VertexInputInfo vertexInput, ulong argumentsAddress, ulong argumentsSize, uint indexLimit) =>
        TakesIndirectRectangleListArguments;

    void InsertDrawTraceMarker(string label) { }

    void DrawMeshTasks(uint groupCountX, uint groupCountY, uint groupCountZ) =>
        throw new NotSupportedException("The render host does not support mesh shaders.");

    void Dispatch(uint groupsX, uint groupsY, uint groupsZ);

    // The next Dispatch or DispatchIndirect may run beside the dispatch before it: the
    // stream put no barrier, wait or other ordering between them. Consumed by that dispatch.
    bool NextDispatchMayOverlap { get => false; set { } }

    // A dispatch is about to be resolved and recorded; it was, or was given up. Between the two the host may answer a read of
    // the dispatch's constants before the GPU is done with everything that could write them: ReadsConstantsAhead. It then
    // checks them on the GPU in front of the dispatch, which runs nothing if they were not final - so the dispatch has to be
    // recorded as one, and at once: no host stand-in may take its place.
    void BeginDispatchResolution() { }

    void EndDispatchResolution() { }

    bool ReadsConstantsAhead => false;

    // The textures shaders reach through the bindless heap, by the bytes they lie over, for the check that decides whether a
    // dispatch that reads the heap may overlap. Null from a host that does not say: such a dispatch is then ordered.
    IHeapTextures? HeapTextures => null;

    // Clamps and copies GPU-read indirect dispatch arguments into a scratch slot before Compute bindings commit. The slot
    // holds the counts on the physical axes: physicalAxisOfLogical is the group axis order the program was compiled for.
    // Called for every dispatch whose group counts only the GPU knows, whatever GuardsIndirectArguments says: the record's
    // own counts are not the guest's, so a host that returns no slot (the default) stops the recorder. The next
    // DispatchIndirect takes NextDispatchMayOverlap, not a pass recorded here.
    BufferBinding GuardIndirectDispatch(IIndirectDispatchArguments? arguments, ulong argumentsAddress,
        ReadOnlySpan<int> physicalAxisOfLogical) => default;

    // Before GuardIndirectDispatch, for a host that records one guard for several dispatches.
    void NoteGuardedArguments(IGuardedArguments arguments) { }

    internal BufferBinding GuardIndirectDispatch(IIndirectDispatchArguments? arguments, ulong argumentsAddress,
        ReadOnlySpan<int> physicalAxisOfLogical, DispatchChain chain) => GuardIndirectDispatch(arguments, argumentsAddress, physicalAxisOfLogical);

    // Executes vkCmdDispatchIndirect from pre-guarded scratch arguments.
    void DispatchIndirect(BufferBinding arguments) =>
        throw new NotSupportedException("The render host does not dispatch from indirect arguments.");

    // Before the bindings of a dispatch of a program whose LDS is in device memory (ShaderCompiler.LocalDataShareSpill): the
    // slots it binds, for its groups up to what one binding holds; the dispatch runs in chunks of at most that many groups.
    uint ReserveLocalDataShareSpill(ulong groups);

    // The slots one binding of the device holds (LocalDataShareSpill.Capacity of maxStorageBufferRange): a dispatch of a
    // given group count reserves LocalDataShareSpill.Slots(groups, this), so its chunks are known before it reserves.
    uint LocalDataShareSpillCapacity { get; }

    // One chunk of such a dispatch, at its group base (vkCmdDispatchBase). A chunk after another of the same dispatch uses
    // the same slots, so it first waits for the one before.
    void DispatchLocalDataShareSpillChunk(in ShaderCompiler.LocalDataShareSpill.Chunk chunk, bool afterPrevious);

    // The device's maxComputeWorkGroupCount per physical axis: a chunk's base plus its groups stays within it.
    (uint X, uint Y, uint Z) MaxComputeWorkGroupCount { get; }

    // The most groups, over all three axes, a dispatch may take from a record in guest memory: a larger count is what the GPU
    // or nothing left there, not a dispatch, and runs nothing. A direct dispatch's counts are the guest's own and are not held
    // to it. No limit where MaxComputeWorkGroupCount already holds such a record.
    ulong MaxIndirectWorkGroups => ulong.MaxValue;

    // True when the host's compute programs run the groups of a one-dimensional program that reads
    // only its Y group ID on the X axis (Gen5WorkgroupAxisOrder.ComputeGroups), so the executor
    // permutes that dispatch's group counts to match.
    bool RunsYOnlyGroupsOnX => false;

    // True when a dispatch in thread units may reach the host with its thread counts still in
    // guest memory (TryDispatchThreadsIndirect): its group counts zero and its thread limits
    // (DispatchThreadLimits.FromIndirectArguments) for the GPU to write.
    bool DispatchesThreadsIndirectOnGpu => false;

    // Executes a dispatch from three uint32 thread counts in guest memory: the GPU turns them
    // into the group counts of the bound pipeline, rounding up per axis (localX..Z, the
    // shader's group size, as RenderExecutor.GroupsFromThreads; a zero axis dispatches
    // nothing), placed on the physical axes (axisOrder[logical] = physical), and writes them
    // as the bound program's thread limits. False when the backend cannot.
    // guarded: the host said so (GuardsThreadArguments), and the recorder placed the dispatch like any other
    // (NextDispatchMayOverlap, NoteGuardedArguments); without it the host orders the dispatch after everything before it.
    bool TryDispatchThreadsIndirect(ulong argumentsAddress, uint localX, uint localY, uint localZ, ReadOnlySpan<int> axisOrder,
        bool guarded = false) => false;

    // Whether the host converts these thread counts in a guard pass that other dispatches share, in front of the dispatches it
    // is for. The dispatch then reads nothing of the guest's record itself.
    bool GuardsThreadArguments(ulong argumentsAddress) => false;

    // Registers three uint32 argument words before binding; call Rebind after resource preparation. A backend that
    // returns null takes the dispatch through GuardIndirectDispatch or the direct dispatch fallback. Only the GPU
    // knows these counts (fetched ones go through PrepareFetchedDispatchArguments), so the dispatch may run no group: the
    // resource preparation that follows does not fail on a range that starts in unmapped memory.
    IIndirectDispatchArguments? PrepareIndirectDispatchArguments(ulong argumentsAddress) => null;

    // The three group-count words the command processor fetched for an indirect dispatch whose own shader then overwrote
    // its record (ResolvedDispatch.FetchedArguments): the dispatch runs these counts, not what the record holds when it runs.
    IIndirectDispatchArguments PrepareFetchedDispatchArguments(byte[] words) =>
        throw new NotSupportedException("The render host cannot bind fetched indirect arguments.");

    // True when an indirect dispatch whose guest arguments count threads keeps the counts on the GPU (PrepareThreadDispatch),
    // so the interpreter need not read them back first.
    bool ResolvesIndirectThreadDispatchOnGpu => false;

    // Records the groups (in the pipeline's physical axis order) and the thread limits of such a dispatch from its arguments,
    // after final owner stabilization and before bindings are committed. Dispose the result even if the consumer fails.
    // groupSize and physicalAxis are per logical axis.
    IThreadDispatch PrepareThreadDispatch(IIndirectDispatchArguments arguments, IPreparedBindings bindings, ReadOnlySpan<uint> groupSize,
        ReadOnlySpan<int> physicalAxis) =>
        throw new NotSupportedException("The render host does not compute thread dispatch groups on the GPU.");

    // Orders the buffer writes of the given shader stages before every later access.
    void ShaderWriteBarrier(GpuPipelineStage sourceStages);

    // True when ShaderWriteBarrier orders vertex-stage buffer writes inside the open render
    // pass, so a draw whose vertex shader writes buffers need not end the pass. Fragment-stage
    // writes always end it: a tile-based GPU cannot make them visible mid-pass.
    bool OrdersVertexWritesInsidePass => false;

    // True when a draw whose fragment stage stores to memory may leave the render pass open:
    // the executor then ends the pass and issues the fragment barrier only when a consumer of
    // the stores can appear (a dispatch, an indirect draw, or the guest's own cache flush or
    // acquire), instead of after every such draw.
    bool DefersFragmentWritePassEnd => false;

    // True when the host orders a pixel program's accesses to the images it only loads and stores at its own pixel
    // (ImageResourceInfo.OwnPixel) against earlier fragments of the same pixel in the open pass, as Metal's raster
    // order groups do: such a load needs no pass end after an earlier draw's own-pixel store (RenderRecorder).
    bool OrdersOwnPixelImageAccesses => false;

    // Advances whenever an open render pass ends, whoever ends it. A host that defers fragment
    // write pass ends reports it, so the executor knows whether the pass that stored is still open.
    long RenderPassSerial => 0;

    // Whether a render pass is open and has drawn. A host that does not say counts as one that has.
    bool RenderPassHasDraws => true;

    // The render-target array length of the open render pass (its layer count), or 0 when no pass is open or the host
    // does not say. Raster order groups order only fragments of the same render-target array index, so own-pixel
    // accesses are ordered per pixel only in a pass of one layer (RenderRecorder.FragmentImageReads).
    uint RenderPassLayers => 0;

    void ShaderWriteHazardBarrier();

    void ShaderAccessBarrier();

    // False when the host recorded the barrier at once; true when it waits for the next native
    // command outside a checked dispatch or the next barrier request.
    bool TryDeferShaderAccessBarrier()
    {
        ShaderAccessBarrier();
        return false;
    }

    void BeginCheckedDispatch()
    {
    }

    void EndCheckedDispatch()
    {
    }

    long DeferredBarrierPromotions => 0;

    void NoteKnownGpuContents(ulong address, ReadOnlySpan<uint> words)
    {
    }

    // Clears the bound color targets to one colour in place of the draw.
    void ClearColorTargets(ReadOnlySpan<ColorTargetState> targets, SolidColorClear clear);

    // Keeps a draw without targets for the next flip; false leaves the draw to run as it is.
    bool TryRetainTargetlessDraw(GpuCommands.Registers.RegisterBanks banks, GraphicsPrograms programs, in TargetlessDrawArguments arguments);

    void MarkGpuWritten(ResourceSlotIdentifier image);

    void ResolveImage(ResourceSlotIdentifier source, uint sourceMip, uint sourceLayer, ResourceSlotIdentifier destination, uint destinationMip, uint destinationLayer);

    void CopyDepthStencilImage(ResourceSlotIdentifier source, ResourceSlotIdentifier destination, in SubresourceRange range, in GpuExtent3D extent, GpuImageAspect aspects);

    bool IsMetadata(ulong address);

    // Whether a buffer binding of this size at the address spans the whole metadata surface
    // registered there, as a clear of it does. A small buffer that merely starts where a
    // surface's metadata once lived (transient memory reused for counters) does not.
    bool CoversMetadata(ulong address, ulong size) => IsMetadata(address);

    // The word and the size are those of the fill, when they are known: an HTile fill clears the depth layers whose words it
    // covers, and their stencil too when the word says so. False when the fill is no clear and has to be made.
    bool ClearMetadata(ulong address, uint? word = null, ulong size = 0);

    // A dispatch taken as a metadata clear, which stores nothing now, would have stored to this range: a program resolved
    // ahead of it from any of these bytes no longer stands (IConcurrentResolveHost.ImageClearWritesLogged).
    void NoteConsumedWrites(ulong address, ulong size)
    {
    }

    // A dispatch that runs and stores into the HTILE registered at the address: the HTILE now
    // holds what the program wrote, so the layers of its depth surface under these bytes (all, when the size is 0) no longer
    // load as a clear. Whether a cleared mark was dropped.
    bool NoteHtileWritten(ulong address, ulong size = 0) => false;

    // Every dword of the range takes this word, by a fill that runs: the depth layers whose HTile it covers whole load as
    // cleared at their next bind when the word is a clear code, and no longer do when it is not.
    void NoteHtileFill(ulong address, ulong size, uint word) { }

    /// <summary>Whether the frame being recorded is one a diagnostic dump captures, so the executor can
    /// describe its work (SHARPEMU_METAL_V2_DUMP_TRIGGER).</summary>
    bool TraceFrameActive => false;

    // A dispatch that runs and fills the buffer at the address with HTILE clear codes.
    void NoteHtileCleared(ulong address)
    {
    }

    // A dispatch read and rewrote these bytes in place: a registered HTile they cover is cleared.
    bool ClearRewrittenHtile(ulong address, ulong size);

    bool TryClearImageFromBuffer(ulong address, ulong size, uint packedClear);

    bool TryAbsorbDccFill(ulong address, ulong size, uint fillValue);

    bool TryFillDccMetadata(ulong address, ulong size, uint fillValue);

    bool TryCopyWordsOnHost(ulong destination, ulong source, ulong sourceWords, ulong words);

    // Whether a copy of 1 MiB or more between disjoint ranges (BoundedCopyCandidate.LargeLinearCopy) is offered to
    // TryCopyWordsOnHost too. A host that makes such a copy on the CPU answers false: staging the source and writing the
    // destination costs more than the guest's own dispatch. A host that keeps the copy on the GPU, drops one whose
    // destination already holds its result, or answers reads of the destination from the source answers true.
    bool TakesLargeWordCopies => true;

    // A compute fill of repeating dwords over [address, address + size), the pattern starting at
    // address, that a host may do as an image clear instead; false leaves the dispatch to run.
    bool TryClearImageFromKernelFill(ulong address, ulong size, ReadOnlySpan<uint> pattern) => false;

    // Whether TryClearImageFromImageFill takes any dispatch at all; when not, none is decoded and no value is read for it.
    bool TakesImageFills => false;

    // A dispatch that stores one value over a region of its stage's one image (ImageFillCandidate), which a host may do as
    // a clear of the image that holds those bytes instead; false leaves the dispatch to run.
    bool TryClearImageFromImageFill(in ShaderStageResources stage, in ImageFillCandidate fill) => false;

    // A recognized fill or copy kernel was left to run as a dispatch, and why (a short key).
    void NoteKernelFillFallback(string reason) { }

    bool TryPostWordCopy(ulong destination, ulong source, ulong sourceWords, ulong words) => false;

    void NoteGpuWordCopy(ulong destination, ulong size) { }
    bool MirrorsDeviceCopy(ulong destination, ulong source, ulong size) => false;
    void MirrorDeviceCopy(ulong destination, ulong source, ulong size) { }
    void PrepareMaskedHtileDepthClear(ulong address, ulong size) { }
    void NoteMaskedHtileDepthClear(ulong address, ulong size, float depth, bool stencil = false) { }

    // A dispatch proven to write every byte of the range (a compute fill or copy the host did not take) is about to run: the
    // images entirely inside the range take its bytes, those with GPU writes of their own too.
    void NoteWholeWrite(ulong address, ulong size)
    {
    }

    Exception Fatal(string message);
}
