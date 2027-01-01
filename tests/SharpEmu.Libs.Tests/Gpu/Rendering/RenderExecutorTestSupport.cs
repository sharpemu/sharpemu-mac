// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using Silk.NET.Vulkan;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

internal sealed class RenderExecutorFatalException(string message) : Exception(message);

internal sealed class RecordedBindings(ShaderStageResources stage, int id) : IPreparedBindings
{
    public ShaderStageResources Stage => stage;

    public int Id => id;
}

// Accepts every image format the depth builder asks about.
internal sealed class AcceptingFormatSupport : IImageFormatSupport
{
    public bool TryGetImageFormatProperties(GpuFormat format, GpuImageType type, GpuImageTiling tiling, GpuImageUsage usage, GpuImageCreateFlags flags, out GpuImageFormatProperties properties)
    {
        properties = new GpuImageFormatProperties { SampleCounts = GpuSampleCount.Count1Bit | GpuSampleCount.Count2Bit | GpuSampleCount.Count4Bit | GpuSampleCount.Count8Bit };
        return true;
    }
}

// Records every host call in order and fakes the buffer and image caches.
internal sealed class RecordingRenderHost : IRenderHost
{
    private sealed class Preparation(RecordingRenderHost owner) : IResourcePreparation
    {
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            owner.PreparationDepth--;
            owner.Calls.Add("preparation_end");
        }
    }

    public const ulong MemoryBase = 0x1_0000_0000;
    public const int MemorySize = 0x100_0000;
    public const ulong PageSize = 0x1000;
    public const ulong NullHandle = 1;
    public const ulong TransientHandle = 0x50;

    private sealed class Allocation
    {
        public ulong Handle;
        public ulong Start;
        public ulong End;
        public bool Deleted;
    }

    private readonly List<Allocation> _allocations = new();
    private readonly HashSet<ulong> _dirtyPages = new();
    private readonly Dictionary<ulong, ResourceSlotIdentifier> _images = new();
    private ulong _nextHandle = 0x100;
    private uint _nextImage = 1;
    private int _nextBindings = 1;
    private ulong _transientOffset;

    public FakeCpuMemory GuestMemory { get; } = new(MemoryBase, MemorySize);

    public List<string> Calls { get; } = new();

    public bool SupportsTessellation { get; set; }

    public List<(string Disposition, ulong Address, ulong PixelShader, ulong VertexShader)> DrawTargets { get; } = new();

    public void TraceDrawTarget(string disposition, ulong address, ulong pixelShaderAddress, ulong vertexShaderAddress) =>
        DrawTargets.Add((disposition, address, pixelShaderAddress, vertexShaderAddress));

    public List<RenderingState> BegunRenderings { get; } = new();

    public List<DynamicDrawState> DynamicStates { get; } = new();

    public int GuestReads { get; private set; }

    public bool Recording { get; set; } = true;

    public RenderHostLimits Limits { get; set; } = new(16384, 8192, 16384, 16384);

    public bool SupportsNativeRectangles { get; set; }
    public bool SupportsLastProvokingVertex { get; set; }

    public bool SupportsMixedAttachmentSamples { get; set; }

    public bool SupportsMixedDepthSamples { get; set; }

    bool IRenderHost.SupportsMixedDepthSamples(uint depthSamples, bool sameAtOneSample) => SupportsMixedDepthSamples || (StandsInWhereSame && sameAtOneSample);

    public bool StandsInWhereSame { get; set; }

    public bool SupportsMixedColorSamples { get; set; }

    public bool TakesSampleLocationsPerDraw { get; set; }

    public int MixedSampleFallbackPreparations { get; private set; }

    void IRenderHost.PrepareMixedSampleFallback() => MixedSampleFallbackPreparations++;

    public bool SupportsIndirectMeshDraw { get; set; }

    public IndirectMeshDrawRequest? IndirectMeshRequest { get; private set; }

    public IIndirectMeshDraw PrepareIndirectMeshDraw(in IndirectMeshDrawRequest request)
    {
        Assert.True(PreparationDepth > 0);
        IndirectMeshRequest = request;
        Calls.Add("acquire_indirect_mesh");
        return new IndirectMesh(this);
    }

    private sealed class IndirectMesh(RecordingRenderHost owner) : IIndirectMeshDraw
    {
        public ulong ParametersAddress => 0x9000;
        public void Prepare() => owner.Calls.Add("prepare_indirect_mesh");
        public void Draw() => owner.Calls.Add("draw_indirect_mesh");
        public void Dispose() => owner.Calls.Add("dispose_indirect_mesh");
    }

    public IImageFormatSupport FormatSupport { get; } = new AcceptingFormatSupport();

    public bool IsRecording => Recording;

    public Dictionary<ulong, uint> ImageSamples { get; } = new();

    public Dictionary<ulong, GpuClearColor> ColorMetadataClears { get; } = new();

    public bool DepthMetadataClear { get; set; }
    public bool StencilMetadataClear { get; set; }

    // The view of each depth attachment acquired.
    public List<ImageViewDescription> DepthViews { get; } = [];

    public HashSet<ulong> MetadataAddresses { get; } = new();

    // The registered size of a metadata surface, where a test gives one.
    public Dictionary<ulong, ulong> MetadataSizes { get; } = new();

    public HashSet<ulong> ClearableMetadata { get; } = new();

    // A render host that answers the metadata queries in place of the sets above, so a device test can check the
    // presenter's own rules behind a recording host.
    public IRenderHost? MetadataHost { get; set; }

    public HashSet<ulong> RegisteredDcc { get; } = new();

    // Metadata the host knows and fills itself although its surface is not registered yet.
    public HashSet<ulong> HostFillableDcc { get; } = new();

    public HashSet<ulong> ClearableImages { get; } = new();

    public (uint Level, uint Layer, GpuExtent2D Extent)? ResolvedAttachment { get; set; }

    public Func<ulong, ulong, ulong>? ClampOverride { get; set; }

    public int PreparationDepth { get; private set; }

    public int PreparationsOpened { get; private set; }

    // The next scheduler-touching operation needs a ring wrap; it is refused while a preparation is open.
    public bool PendingRingWrap { get; set; }

    private void TryWrapRing(string operation)
    {
        if (!PendingRingWrap)
        {
            return;
        }

        PendingRingWrap = false;
        if (PreparationDepth != 0)
        {
            Calls.Add($"wrap_refused {operation}");
            return;
        }

        LastTransient = null;
        Calls.Add($"wrap {operation}");
    }

    public IResourcePreparation BeginPreparation()
    {
        PreparationDepth++;
        PreparationsOpened++;
        Calls.Add("preparation_begin");
        return new Preparation(this);
    }

    public BufferBinding NullBuffer => new(NullHandle, 0);

    public uint[]? MeshIndices { get; private set; }

    public ulong UploadMeshVertexIndices(ReadOnlySpan<uint> indices)
    {
        Assert.True(PreparationDepth > 0);
        MeshIndices = indices.ToArray();
        Calls.Add("upload_mesh_indices");
        return 0x8000;
    }

    public void RunPendingOperations() => Calls.Add("pending");

    public void SetDebugInformation(RecordedOperation operation, ulong submitId, uint argument0, uint argument1, uint argument2, uint argument3, ulong argument4) =>
        Calls.Add($"debug {operation} {submitId} {argument0:X} {argument1:X} {argument2:X} {argument3:X} {argument4:X}");

    // Runs before a guest read is answered, with its address: what a test lets happen while the executor reads.
    public Action<ulong>? BeforeGuestRead { get; set; }

    public bool TryReadGuest(ulong address, Span<byte> destination)
    {
        GuestReads++;
        BeforeGuestRead?.Invoke(address);
        return GuestMemory.TryRead(address, destination);
    }

    // Bytes the GPU has yet to write: a read that waits gets them, one that does not is refused.
    public Func<ulong, bool>? NotLandedYet { get; set; }

    public bool TryReadGuestIfLanded(ulong address, Span<byte> destination) =>
        NotLandedYet?.Invoke(address) != true && TryReadGuest(address, destination);

    public ulong ClampMappedSize(ulong address, ulong size) => ClampOverride?.Invoke(address, size) ?? size;

    public ResourceSlotIdentifier FindImage(ref ImageRequest request, bool exactFormat)
    {
        var address = request.Description.Data.Address;
        if (!_images.TryGetValue(address, out var image))
        {
            image = new ResourceSlotIdentifier(_nextImage++, 1);
            _images[address] = image;
        }

        Calls.Add($"find_image {address:X} {request.Role} exact={exactFormat} -> {image.Index}");
        return image;
    }

    public ResourceSlotIdentifier ImageOf(ulong address) => _images[address];

    public void BindRenderTarget(ResourceSlotIdentifier image) => Calls.Add($"bind_target {image.Index}");

    public void ResetBindings() => Calls.Add("reset_bindings");

    public bool SupportsPipelineSuspend { get; set; }

    public void NotePipelineNotReady() => Calls.Add("pipeline_not_ready");

    public bool LeavesOutDrawsWhileCompiling { get; set; }

    public bool LeavesOutDepthWritesWhileCompiling { get; set; }

    public bool LeavesOutMipStatisticsWhileCompiling { get; set; }

    // As a host that says nothing of its own about them, unless a test does.
    public bool? LeavesOutDepthOnly { get; set; }

    public bool LeavesOutDepthOnlyWhileCompiling => LeavesOutDepthOnly ?? LeavesOutDepthWritesWhileCompiling;

    // What the draw asked about does to its targets.
    public (DynamicDrawState Draw, bool Blends)? AskedAboutDraw { get; private set; }

    public bool MayLeaveOutWhileCompiling(in RenderingState rendering, in DynamicDrawState draw, bool blends)
    {
        AskedAboutDraw = (draw, blends);
        return MayLeaveOutWhileCompiling(in rendering);
    }

    // The host's say on the targets: true stands in for targets rebuilt every frame.
    public bool TargetsRebuiltEveryFrame { get; set; } = true;

    public bool MayLeaveOutWhileCompiling(in RenderingState rendering)
    {
        Calls.Add("may_leave_out");
        return TargetsRebuiltEveryFrame;
    }

    public void AwaitProgramsBeforePreparation(ShaderProgram first, ShaderProgram second) => Calls.Add("await_programs");

    // Stands in for a host that owes stores before a preparation (the Metal host's pending completion stores).
    public bool OwesStores { get; set; }

    bool IRenderHost.OwesStoresBeforePreparation => OwesStores;

    // Runs as the owed stores land: work the host does there (a relay command moving the item sequence).
    public Action? OnLandOwedStores { get; set; }

    void IRenderHost.LandOwedStoresBeforePreparation(ReadOnlySpan<ShaderStageResources> stages, ReadOnlySpan<(ulong Address, ulong Size)> ranges)
    {
        Calls.Add("land_owed_stores");
        OnLandOwedStores?.Invoke();
    }
    public DrawScopeToken Scope { get; set; }
    public bool EndScopeOnBindingCommit { get; set; }

    // Runs inside a draw, behind the restore or the acquisition of its targets.
    public Action? OnBindingCommit { get; set; }

    public DrawScopeToken DrawScope => Scope;

    // Runs at the end of a target's lookup, and at the end of a colour target's acquisition.
    public Action? OnFindAttachment { get; set; }
    public Action? OnAcquireColor { get; set; }

    // Off: a host that does not tell who moved its scope.
    public bool TellsScopeMoves { get; set; } = true;

    [ThreadStatic]
    private static (long Moves, long Changes) t_scopeMoves;

    public DrawScopeMoves? DrawScopeMoves =>
        TellsScopeMoves ? new DrawScopeMoves(SharpEmu.Libs.Gpu.Rendering.DrawScopeMoves.AllOf(_movedScope ?? Scope), t_scopeMoves.Moves, t_scopeMoves.Changes) : null;

    private DrawScopeToken? _movedScope;

    // The calling thread moves the image state under the scope, as a lookup or a guest thread's store does.
    public void MoveScope(bool change = true)
    {
        Scope = Scope with { Lookups = Scope.Lookups + 1 };
        t_scopeMoves = (t_scopeMoves.Moves + 1, t_scopeMoves.Changes + (change ? 1 : 0));
    }

    // The calling thread ends the pass: the image state stays, the scope is gone.
    public void EndScope()
    {
        _movedScope = Scope;
        Scope = default;
    }

    public bool WideTargetReuse { get; set; }

    public bool ReusesTargetsAcrossPrograms => WideTargetReuse;

    public void KeepDepthAttachment(in DepthAttachmentState depth) => Calls.Add($"keep_depth {depth.Image.Index}");

    public ResourceSlotIdentifier FindAttachment(ref ImageRequest request, ref GpuExtent2D extent, bool exactFormat)
    {
        var id = FindImage(ref request, exactFormat);
        if (ResolvedAttachment is { } attachment)
        {
            extent = attachment.Extent;
            request.View = request.View with { BaseLevel = attachment.Level, BaseLayer = attachment.Layer };
        }
        OnFindAttachment?.Invoke();
        return id;
    }

    public ColorAttachmentAcquisition AcquireColorAttachment(in ColorTargetState target)
    {
        var address = target.Resolution.BaseAddress;
        TryWrapRing("acquire_color");
        Calls.Add($"acquire_color {target.Slot} {address:X} image={target.Image.Index}");
        var metadataClear = ColorMetadataClears.TryGetValue(address, out var clearValue);
        OnAcquireColor?.Invoke();
        return new ColorAttachmentAcquisition(
            target.Image,
            new GpuImageHandle(0x1000 + target.Image.Index),
            ImageSamples.TryGetValue(address, out var samples) ? samples : target.Resolution.Samples,
            metadataClear,
            clearValue);
    }

    public DepthAttachmentAcquisition AcquireDepthAttachment(in DepthAttachmentState depth)
    {
        var target = depth.Target.Target;
        DepthViews.Add(target.Request.View);
        Calls.Add($"acquire_depth {target.DepthAddress:X} image={depth.Image.Index} clear={depth.Target.State.DepthClearEnabled}");
        return new DepthAttachmentAcquisition(
            new GpuImageHandle(0x2000 + depth.Image.Index),
            ImageSamples.TryGetValue(target.DepthAddress, out var samples) ? samples : target.Samples,
            DepthMetadataClear,
            StencilMetadataClear);
    }

    public void TransitionDepthAttachment(in DepthAttachmentState depth, GpuImageAspect writeAspects) =>
        Calls.Add($"transition_depth {depth.Image.Index} {writeAspects} loadClear={depth.LoadClear}");

    // Marks the pages the guest wrote so the next obtain re-uploads them.
    public void WriteGuest(ulong address, ReadOnlySpan<byte> data)
    {
        Assert.True(GuestMemory.TryWrite(address, data));
        for (var page = address & ~(PageSize - 1); page < address + (ulong)data.Length; page += PageSize)
        {
            _dirtyPages.Add(page);
        }

        Calls.Add($"cpu_write {address:X} {data.Length:X}");
    }

    public BufferBinding ObtainBuffer(ulong address, ulong size, bool isWritten)
    {
        TryWrapRing("obtain");
        var end = address + size;
        var owner = _allocations.Find(a => !a.Deleted && a.Start <= address && end <= a.End);
        if (owner is null)
        {
            var start = address;
            var stop = end;
            foreach (var overlapped in _allocations.Where(a => !a.Deleted && a.Start < end && address < a.End).ToList())
            {
                start = Math.Min(start, overlapped.Start);
                stop = Math.Max(stop, overlapped.End);
            }

            owner = new Allocation { Handle = _nextHandle++, Start = start, End = stop };
            foreach (var overlapped in _allocations.Where(a => !a.Deleted && a.Start < end && address < a.End).ToList())
            {
                Calls.Add($"merge {overlapped.Handle:X}->{owner.Handle:X}");
                overlapped.Deleted = true;
            }

            _allocations.Add(owner);
        }

        for (var page = address & ~(PageSize - 1); page < end; page += PageSize)
        {
            if (_dirtyPages.Remove(page))
            {
                Calls.Add($"upload {owner.Handle:X} {page:X}");
            }
        }

        Calls.Add($"obtain {address:X} {size:X} written={isWritten} -> {owner.Handle:X}:{address - owner.Start:X}");
        return new BufferBinding(owner.Handle, address - owner.Start);
    }

    public BufferBinding UploadTransient(ReadOnlySpan<byte> data, uint alignment)
    {
        var offset = _transientOffset;
        _transientOffset += ((ulong)data.Length + alignment - 1) & ~(alignment - 1ul);
        Calls.Add($"upload_transient {data.Length:X} align={alignment} -> {TransientHandle:X}:{offset:X}");
        LastTransient = data.ToArray();
        return new BufferBinding(TransientHandle, offset);
    }

    public byte[]? LastTransient { get; private set; }

    public void BindVertexBuffers(ReadOnlySpan<BufferBinding> bindings, VertexInputInfo input) =>
        Calls.Add($"bind_vertex {string.Join(",", bindings.ToArray().Select(b => $"{b.Handle:X}:{b.Offset:X}"))}");

    public void BindIndexBuffer(BufferBinding binding, GpuIndexType type) => Calls.Add($"bind_index {binding.Handle:X}:{binding.Offset:X} {type}");

    public bool FailPrepareBindings { get; set; }

    public Func<ShaderStageResources, Exception?>? PreparationFailure { get; set; }

    public IPreparedBindings PrepareBindings(in ShaderStageResources stage)
    {
        Assert.NotEqual(0, PreparationDepth);
        if (PreparationFailure?.Invoke(stage) is { } failure)
        {
            throw failure;
        }
        if (FailPrepareBindings)
        {
            throw Fatal($"The bindings cannot be prepared: stage={stage.Program?.Stage}.");
        }

        var id = _nextBindings++;
        Calls.Add($"prepare_bindings {stage.Program?.Stage} -> {id}");
        return new RecordedBindings(stage, id);
    }

    public void PrepareDeviceAddresses() => Calls.Add("prepare_device_addresses");

    public void BindResources(IPreparedBindings prepared) => Calls.Add($"bind_resources {((RecordedBindings)prepared).Id}");

    public void CommitBindings(GpuBindPoint bindPoint, in PipelineHandle pipeline, ReadOnlySpan<IPreparedBindings> stages)
    {
        Calls.Add($"commit {bindPoint} {pipeline.Pipeline:X} [{string.Join(",", stages.ToArray().Select(s => ((RecordedBindings)s).Id))}]");
        if (EndScopeOnBindingCommit)
        {
            Scope = default;
        }

        OnBindingCommit?.Invoke();
    }

    public void SetDynamicState(in DynamicDrawState state)
    {
        DynamicStates.Add(state);
        Calls.Add("dynamic_state");
    }

    public void BeginRendering(in RenderingState state)
    {
        BegunRenderings.Add(state);
        _renderingOpen = true;
        Calls.Add($"begin_rendering {state.Width}x{state.Height}x{state.Layers} colors={state.ColorAttachmentCount} samples={state.Samples}");
    }

    private bool _renderingOpen;
    private bool _passHasDraws;

    public bool RenderPassHasDraws => _renderingOpen && _passHasDraws;

    private void NoteDrawCall(string call)
    {
        _passHasDraws = _renderingOpen;
        Calls.Add(call);
    }

    public void EndRendering()
    {
        Calls.Add("end_rendering");
        if (_renderingOpen)
        {
            _renderingOpen = false;
            _passHasDraws = false;
            RenderPassSerial++;
        }
    }

    public bool DefersFragmentWritePassEnd { get; set; }

    public bool OrdersOwnPixelImageAccesses { get; set; }

    public long RenderPassSerial { get; set; }

    public uint RenderPassLayers { get; set; } = 1;

    public void BindPipeline(GpuBindPoint bindPoint, in PipelineHandle pipeline) => Calls.Add($"bind_pipeline {bindPoint} {pipeline.Pipeline:X}");

    public void Draw(uint vertexCount, uint instanceCount, uint firstVertex, uint firstInstance) =>
        NoteDrawCall($"draw {vertexCount} {instanceCount} {firstVertex} {firstInstance}");

    public void DrawIndexed(uint indexCount, uint instanceCount, uint firstIndex, int vertexOffset, uint firstInstance) =>
        NoteDrawCall($"draw_indexed {indexCount} {instanceCount} {firstIndex} {vertexOffset} {firstInstance}");

    public void PrepareIndirectDraw(in PipelineHandle pipeline, ulong argumentsAddress, BufferBinding arguments, bool indexed, uint indexLimit) =>
        Calls.Add($"prepare_indirect {argumentsAddress:X} {arguments.Handle:X}:{arguments.Offset:X} indexed={indexed} limit={indexLimit}");

    public bool GuardsIndirectArguments { get; set; }

    // Whether GPU work may have written a range the executor asks about (IRenderHost.MayHoldGpuWrites).
    public bool GpuWrittenRanges { get; set; } = true;

    public bool MayHoldGpuWrites(ulong address, ulong size) => GpuWrittenRanges;

    public bool ShareIndexedBindings { get; set; }

    // The answer CanShareIndexedBindings gives once an indexed guard pass ran: the presenter's guard ends the rendering
    // scope, which publishes a packed or mixed-sample attachment the draw reads.
    public bool? ShareIndexedBindingsAfterGuard { get; set; }

    public ulong GuardScratchHandle { get; set; } = 0x7700_0000;

    private ulong _guardScratchOffset;

    public bool CanShareIndexedBindings(IPreparedBindings stage, ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth) =>
        ShareIndexedBindings;

    public BufferBinding GuardIndirectIndexedDraw(BufferBinding arguments, uint boundIndexRange, ReadOnlySpan<uint> offsets)
    {
        var count = offsets.IsEmpty ? 1 : offsets.Length;
        var offset = _guardScratchOffset;
        _guardScratchOffset += (ulong)count * IndirectArgumentGuard.SlotBytes;
        Calls.Add($"guard_indexed bound={boundIndexRange} count={count} src={arguments.Handle:X}:{arguments.Offset:X} -> {GuardScratchHandle:X}:{offset:X}");
        if (ShareIndexedBindingsAfterGuard is { } after)
        {
            ShareIndexedBindings = after;
        }

        return new BufferBinding(GuardScratchHandle, offset);
    }

    // Whether a guard fits the open rendering scope (the presenter's batch), and whether a draw may keep its bindings.
    public bool GuardsInScope { get; set; }

    // AcceptDrawReplay for the guard's tests.
    public bool ReplaysDraws
    {
        get => AcceptDrawReplay;
        set => AcceptDrawReplay = value;
    }

    public bool TryGuardIndirectDrawInScope(BufferBinding arguments, bool indexed, uint boundIndexRange, ReadOnlySpan<uint> offsets,
        out BufferBinding guarded)
    {
        guarded = default;
        if (!GuardsInScope) return false;
        guarded = new BufferBinding(GuardScratchHandle, _guardScratchOffset);
        _guardScratchOffset += (ulong)(offsets.IsEmpty ? 1 : offsets.Length) * IndirectArgumentGuard.SlotBytes;
        Calls.Add($"guard_in_scope bound={boundIndexRange} src={arguments.Handle:X}:{arguments.Offset:X}");
        return true;
    }

    public BufferBinding GuardIndirectDraw(BufferBinding arguments)
    {
        var offset = _guardScratchOffset;
        _guardScratchOffset += IndirectArgumentGuard.SlotBytes;
        Calls.Add($"guard_draw src={arguments.Handle:X}:{arguments.Offset:X} -> {GuardScratchHandle:X}:{offset:X}");
        return new BufferBinding(GuardScratchHandle, offset);
    }

    private sealed class FetchedDispatchCounts : IIndirectDispatchArguments
    {
        public void Rebind()
        {
        }

        public void Dispose()
        {
        }
    }

    public IIndirectDispatchArguments PrepareFetchedDispatchArguments(byte[] words)
    {
        Calls.Add($"fetched_dispatch {BitConverter.ToUInt32(words, 0)} {BitConverter.ToUInt32(words, 4)} {BitConverter.ToUInt32(words, 8)}");
        return new FetchedDispatchCounts();
    }

    public BufferBinding GuardIndirectDispatch(IIndirectDispatchArguments? arguments, ulong argumentsAddress,
        ReadOnlySpan<int> physicalAxisOfLogical)
    {
        var offset = _guardScratchOffset;
        _guardScratchOffset += IndirectArgumentGuard.SlotBytes;
        Calls.Add($"guard_dispatch addr={argumentsAddress:X} axes={physicalAxisOfLogical[0]},{physicalAxisOfLogical[1]},{physicalAxisOfLogical[2]} -> {GuardScratchHandle:X}:{offset:X}");
        return new BufferBinding(GuardScratchHandle, offset);
    }

    public void DispatchIndirect(BufferBinding arguments)
    {
        Calls.Add($"dispatch_indirect {arguments.Handle:X}:{arguments.Offset:X}");
        DispatchOverlaps.Add(NextDispatchMayOverlap);
        NextDispatchMayOverlap = false;
    }

    public void DrawIndirect(BufferBinding arguments) =>
        NoteDrawCall($"draw_indirect {arguments.Handle:X}:{arguments.Offset:X}");

    public void DrawIndexedIndirect(BufferBinding arguments) =>
        NoteDrawCall($"draw_indexed_indirect {arguments.Handle:X}:{arguments.Offset:X}");

    /// <summary>Set to false for a backend that runs the program as a mesh pipeline.</summary>
    public bool IndirectDrawArgumentsTaken { get; set; } = true;

    public bool TakesIndirectDrawArguments(ShaderProgram vertexProgram, ulong argumentsAddress, ulong argumentsSize)
    {
        Calls.Add($"takes_indirect {vertexProgram.Id} {argumentsAddress:X} {argumentsSize}");
        return IndirectDrawArgumentsTaken;
    }

    /// <summary>Set to false for a backend that draws a rectangle list as patches.</summary>
    public bool TakesIndirectRectangleListArguments { get; set; } = true;

    public bool TakesTargetlessIndirectDrawArguments { get; set; }

    /// <summary>Whether no GPU work can still write a draw record (IRenderHost.TryReadFinalDrawCounts).</summary>
    public bool DrawCountsAreFinal { get; set; } = true;

    public bool TryReadFinalDrawCounts(ulong address, Span<byte> record) => DrawCountsAreFinal && GuestMemory.TryRead(address, record);

    public void NoteIndirectArgumentsReadOnCpu(ulong address, ulong size) => Calls.Add($"indirect_cpu {address:X} {size}");

    // A host that rewrites the vertex order of last-provoking draws on the CPU (Metal), and what NoteVertexOrderRead answers
    // (whether GPU work may still write the range).
    public bool RewritesVertexOrderOnCpu { get; set; }

    public bool VertexOrderReadPending { get; set; }

    public bool NoteVertexOrderRead(ulong address, ulong size, bool indirect)
    {
        Calls.Add($"vertex_order_read {address:X} {size} indirect={indirect}");
        return VertexOrderReadPending;
    }

    public void DrawMeshTasks(uint groupCountX, uint groupCountY, uint groupCountZ) =>
        NoteDrawCall($"draw_mesh {groupCountX} {groupCountY} {groupCountZ}");

    public void Dispatch(uint groupsX, uint groupsY, uint groupsZ)
    {
        Calls.Add($"dispatch {groupsX} {groupsY} {groupsZ}");
        DispatchOverlaps.Add(NextDispatchMayOverlap);
        NextDispatchMayOverlap = false;
    }

    /// <summary>The overlap mark each dispatch was recorded with (IRenderHost.NextDispatchMayOverlap).</summary>
    public List<bool> DispatchOverlaps { get; } = new();

    public bool NextDispatchMayOverlap { get; set; }

    /// <summary>The dispatch being resolved was given constants the host has yet to check.</summary>
    public bool ReadsConstantsAhead { get; set; }

    /// <summary>Dispatch resolutions begun and not ended, and all begun.</summary>
    public (int Open, int Begun) DispatchResolutions { get; private set; }

    public void BeginDispatchResolution() => DispatchResolutions = (DispatchResolutions.Open + 1, DispatchResolutions.Begun + 1);

    public void EndDispatchResolution() => DispatchResolutions = (DispatchResolutions.Open - 1, DispatchResolutions.Begun);

    /// <summary>What the bindless heap holds, for a dispatch that reads it; null: this host does not say.</summary>
    public HeapTextureSpans? Heap { get; init; }

    IHeapTextures? IRenderHost.HeapTextures => Heap;

    // The slots one binding holds (LocalDataShareSpill.Capacity of the device's maxStorageBufferRange).
    public uint LocalDataShareSpillCapacity { get; set; } = SharpEmu.ShaderCompiler.LocalDataShareSpill.MaxSlots;

    // Vulkan's minimum maxComputeWorkGroupCount.
    public (uint X, uint Y, uint Z) MaxComputeWorkGroupCount { get; set; } = (65535, 65535, 65535);

    // The Metal host's cap on the groups of an indirect record (IRenderHost.MaxIndirectWorkGroups).
    public ulong MaxIndirectWorkGroups { get; set; } = ulong.MaxValue;

    public uint ReserveLocalDataShareSpill(ulong groups)
    {
        var slots = SharpEmu.ShaderCompiler.LocalDataShareSpill.Slots(groups, LocalDataShareSpillCapacity);
        Calls.Add($"lds spill {groups} slots {slots}");
        return slots;
    }

    public void DispatchLocalDataShareSpillChunk(in SharpEmu.ShaderCompiler.LocalDataShareSpill.Chunk chunk, bool afterPrevious) =>
        Calls.Add($"dispatch_base {chunk.BaseX} {chunk.BaseY} {chunk.BaseZ} {chunk.GroupsX} {chunk.GroupsY} {chunk.GroupsZ}{(afterPrevious ? " after" : "")}");


    public void ShaderWriteBarrier(GpuPipelineStage sourceStages) => Calls.Add($"write_barrier {sourceStages}");

    public void ShaderWriteHazardBarrier() => Calls.Add("write_hazard_barrier");

    public void ShaderAccessBarrier() => Calls.Add("access_barrier");

    public bool DeferBarriers { get; set; }

    public long Promotions { get; set; }

    bool IRenderHost.TryDeferShaderAccessBarrier()
    {
        if (!DeferBarriers)
        {
            ShaderAccessBarrier();
            return false;
        }

        Calls.Add("defer_access_barrier");
        return true;
    }

    void IRenderHost.BeginCheckedDispatch()
    {
        if (DeferBarriers)
        {
            Calls.Add("checked_begin");
        }
    }

    void IRenderHost.EndCheckedDispatch()
    {
        if (DeferBarriers)
        {
            Calls.Add("checked_end");
        }
    }

    long IRenderHost.DeferredBarrierPromotions => Promotions;

    // The stream position of the item being recorded; zero keeps dispatches from sealing a replay basis.
    public long ItemSequence { get; set; }

    long IRenderHost.CurrentItemSequence => ItemSequence;

    public bool AcceptDispatchReplay { get; set; } = true;

    // Draw replay: off unless a test asks for it, so the draws of other tests take the full path as before.
    public bool AcceptDrawReplay { get; set; }

    // Whether a recorded draw may arm the repeat's template (the host cannot encode one: CheckDrawRepeat refuses).
    public bool AcceptDrawRepeat { get; set; }

    public bool ArmDrawRepeat(bool indexed) => AcceptDrawRepeat;

    public bool ReplaysTableDraws { get; set; }

    public bool ReplaysPointerReads { get; set; }

    // What CompareDrawReplay answers after ExpectDrawReplay took the draw (AcceptDrawReplay).
    public string? ReplayDifference { get; set; }

    bool IRenderHost.ExpectDrawReplay(in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive, bool vertexTable, bool pixelTable)
    {
        Calls.Add($"expect_replay vertex={vertexTable} pixel={pixelTable}");
        return AcceptDrawReplay;
    }

    string? IRenderHost.CompareDrawReplay(out bool compared)
    {
        Calls.Add("compare_replay");
        compared = true;
        return ReplayDifference;
    }

    void IRenderHost.SealDrawReplay() => Calls.Add("seal_draw");

    bool IRenderHost.TryReplayDraw(in PipelineHandle pipeline, in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive)
    {
        Calls.Add("replay_draw");
        return AcceptDrawReplay;
    }

    public bool RebindsReplayedStages { get; set; }

    public bool KeepsReboundDraw { get; set; }

    bool IRenderHost.RebindsReplayedStages(ShaderProgramInfo? program) => RebindsReplayedStages;

    bool IRenderHost.TryReplayDrawTables(in PipelineHandle pipeline, in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive,
        bool vertexTable, bool pixelTable)
    {
        Calls.Add($"replay_rebound vertex={vertexTable} pixel={pixelTable}");
        return AcceptDrawReplay;
    }

    // Draw recipes: off unless a test asks for them. What LoadDrawRecipe answers; Count loads it.
    public bool KeepsDrawRecipes { get; set; }

    public DrawRecipes.Refusal RecipeRefusal { get; set; } = DrawRecipes.Refusal.Count;

    public DrawRecipes.CaptureRefusal? RecipeCaptureRefusal { get; set; }

    bool IRenderHost.KeepsDrawRecipes => KeepsDrawRecipes;

    object? IRenderHost.KeepDrawRecipe(out DrawRecipes.CaptureRefusal refusal)
    {
        refusal = RecipeCaptureRefusal ?? DrawRecipes.CaptureRefusal.Count;
        Calls.Add($"keep_recipe {refusal}");
        return RecipeCaptureRefusal is null ? new object() : null;
    }

    DrawRecipes.Refusal IRenderHost.LoadDrawRecipe(object recipe)
    {
        Calls.Add($"load_recipe {RecipeRefusal}");
        return RecipeRefusal;
    }

    void IRenderHost.SealDispatchReplay() => Calls.Add("seal_dispatch");

    bool IRenderHost.TryReplayDispatch(in PipelineHandle pipeline, in ShaderStageResources stage, bool replaceTable)
    {
        Calls.Add($"replay_dispatch table={replaceTable}");
        return AcceptDispatchReplay;
    }

    public bool RetainTargetlessDraws { get; set; }

    public bool OrdersVertexWritesInsidePass { get; set; }

    public List<(RegisterBanks Banks, GraphicsPrograms Programs, TargetlessDrawArguments Arguments)> RetainedDraws { get; } = new();

    public void ClearColorTargets(ReadOnlySpan<ColorTargetState> targets, SolidColorClear clear) =>
        Calls.Add(FormattableString.Invariant(
            $"clear_targets {string.Join(",", targets.ToArray().Select(t => t.Slot))} {clear.Red},{clear.Green},{clear.Blue},{clear.Alpha}"));


    public bool TryRetainTargetlessDraw(RegisterBanks banks, GraphicsPrograms programs, in TargetlessDrawArguments arguments)
    {
        Calls.Add($"retain_targetless {arguments.SubmitId}");
        if (!RetainTargetlessDraws)
        {
            return false;
        }

        RetainedDraws.Add((banks, programs, arguments));
        return true;
    }

    public void MarkGpuWritten(ResourceSlotIdentifier image) => Calls.Add($"mark_written {image.Index}");

    public void ResolveImage(ResourceSlotIdentifier source, uint sourceMip, uint sourceLayer, ResourceSlotIdentifier destination, uint destinationMip, uint destinationLayer) =>
        Calls.Add($"resolve {source.Index}:{sourceMip}:{sourceLayer} -> {destination.Index}:{destinationMip}:{destinationLayer}");

    public void CopyDepthStencilImage(ResourceSlotIdentifier source, ResourceSlotIdentifier destination, in SubresourceRange range, in GpuExtent3D extent, GpuImageAspect aspects) =>
        Calls.Add($"copy_depth_stencil {source.Index} -> {destination.Index} {aspects}");

    public bool IsMetadata(ulong address)
    {
        Calls.Add($"is_metadata {address:X}");
        return MetadataHost?.IsMetadata(address) ?? MetadataAddresses.Contains(address);
    }

    public bool CoversMetadata(ulong address, ulong size)
    {
        Calls.Add($"covers_metadata {address:X} {size:X}");
        if (MetadataHost is not null)
        {
            return MetadataHost.CoversMetadata(address, size);
        }

        return MetadataAddresses.Contains(address) &&
            (!MetadataSizes.TryGetValue(address, out var surface) || size >= surface);
    }

    // The words of the fills that metadata clears came with.
    public List<uint?> MetadataClearWords { get; } = [];

    // The bytes of the same fills.
    public List<ulong> MetadataClearSizes { get; } = [];

    public bool ClearMetadata(ulong address, uint? word, ulong size)
    {
        Calls.Add($"clear_metadata {address:X}");
        MetadataClearWords.Add(word);
        MetadataClearSizes.Add(size);
        return MetadataHost?.ClearMetadata(address, word, size) ?? ClearableMetadata.Contains(address);
    }

    public void NoteConsumedWrites(ulong address, ulong size) => Calls.Add($"consumed_writes {address:X} {size:X}");

    // The fills that ran, and the bytes other dispatches stored into metadata.
    public List<(ulong Address, ulong Size, uint Word)> HtileFills { get; } = [];
    public List<(ulong Address, ulong Size)> HtileStores { get; } = [];

    public void NoteHtileFill(ulong address, ulong size, uint word) => HtileFills.Add((address, size, word));

    public bool NoteHtileWritten(ulong address, ulong size)
    {
        Calls.Add($"htile_written {address:X}");
        HtileStores.Add((address, size));
        return MetadataAddresses.Contains(address);
    }

    public void NoteHtileCleared(ulong address) => Calls.Add($"htile_cleared {address:X}");

    public bool ClearRewrittenHtile(ulong address, ulong size)
    {
        Calls.Add($"clear_rewritten_htile {address:X} {size:X}");
        return ClearableMetadata.Contains(address);
    }

    public bool TryClearImageFromBuffer(ulong address, ulong size, uint packedClear)
    {
        Calls.Add($"clear_image {address:X} {size:X} {packedClear:X8}");
        return ClearableImages.Contains(address);
    }

    public bool TryAbsorbDccFill(ulong address, ulong size, uint fillValue)
    {
        Calls.Add($"absorb_dcc {address:X} {size:X} {fillValue:X8}");
        return RegisteredDcc.Contains(address);
    }

    public bool TryFillDccMetadata(ulong address, ulong size, uint fillValue)
    {
        Calls.Add($"fill_dcc {address:X} {size:X} {fillValue:X8}");
        return RegisteredDcc.Contains(address) || HostFillableDcc.Contains(address);
    }

    public bool HostCopyAccepted { get; set; } = true;

    // Whether the recorder also offers this host the copies it would run as the guest's own dispatch (LargeLinearCopy).
    public bool TakesLargeWordCopies { get; set; }

    public bool TryCopyWordsOnHost(ulong destination, ulong source, ulong sourceWords, ulong words)
    {
        Calls.Add($"host_copy {destination:X} {source:X} {sourceWords} {words}");
        return HostCopyAccepted;
    }

    public bool KernelFillAccepted { get; set; }

    public bool TryClearImageFromKernelFill(ulong address, ulong size, ReadOnlySpan<uint> pattern)
    {
        Calls.Add($"kernel_fill {address:X} {size:X} {string.Join(',', pattern.ToArray().Select(word => word.ToString("X8")))}");
        return KernelFillAccepted;
    }

    public bool ImageFillAccepted { get; set; }

    public bool TakesImageFills { get; set; } = true;

    public bool TryClearImageFromImageFill(in ShaderStageResources stage, in ImageFillCandidate fill)
    {
        Calls.Add($"image_fill {fill.Width}x{fill.Height}x{fill.Layers} {fill.Component0:X8},{fill.Component1:X8},{fill.Component2:X8},{fill.Component3:X8}");
        return ImageFillAccepted;
    }

    public void NoteKernelFillFallback(string reason) => Calls.Add($"kernel_fill_fallback {reason}");

    public void NoteWholeWrite(ulong address, ulong size) => Calls.Add($"whole_write {address:X} {size:X}");

    public Exception Fatal(string message) => new RenderExecutorFatalException(message);
}

// Hands back the configured programs and records every pipeline request.
// A live switch at a value for the length of a test.
internal readonly struct SwitchValue : IDisposable
{
    private readonly SharpEmu.HLE.Diagnostics.LiveSwitch _item;
    private readonly int _initial;

    public SwitchValue(SharpEmu.HLE.Diagnostics.LiveSwitch item, int value)
    {
        _item = item;
        _initial = item.Value;
        item.SetNow(value);
    }

    public void Dispose() => _item.SetNow(_initial);
}

internal sealed class FakePipelineProvider : IShaderPipelineProvider
{
    internal Action<VertexStageRegisters>? BeforeGraphicsResolve { get; set; }
    public GraphicsPrograms Graphics { get; set; } = RenderExecutorFixtures.Programs();

    // What the program cache's stamp reads (IShaderPipelineProvider.ProgramState); a test moves it as a re-plan does.
    public ProgramStateStamp ProgramState { get; set; }

    // TryResolveGraphicsDelta: what it answers (null: refused as unsupported), and the bases it was asked with.
    internal Func<RegisterBanks, ResolveDeltaBase, GraphicsPrograms?>? Delta { get; set; }

    internal List<long> DeltasAsked { get; } = [];

    public GraphicsPrograms? TryResolveGraphicsDelta(RegisterBanks banks, ResolveDeltaBase last, out ResolveDeltaRefusal refusal)
    {
        DeltasAsked.Add(last.Index);
        refusal = ResolveDeltaRefusal.Unsupported;
        return Delta?.Invoke(banks, last);
    }

    // What a resolution with the pixel stage off returns, when it differs from Graphics.
    public GraphicsPrograms? GraphicsWithoutPixel { get; set; }

    // Whether the bound pixel program has a store instruction, and how often a draw asked.
    public bool PixelMayStore { get; set; } = true;

    public int PixelStoreQuestions { get; private set; }

    public bool PixelProgramMayStore(RegisterBanks banks)
    {
        PixelStoreQuestions++;
        return PixelMayStore;
    }

    // Stands in for a backend with mesh pipelines (Metal); Vulkan leaves it false.
    public bool SupportsPrimitiveShaderMeshPipelines { get; set; }

    public bool MeshShadersSupported { get; set; }

    public uint MeshPrimitiveType { get; private set; }

    public UserConfigRegisters? MeshUserConfig { get; private set; }

    public bool MeshDepthBound { get; private set; }

    public GraphicsPrograms GetMeshGraphicsPrograms(
        RegisterBanks banks,
        UserConfigRegisters userConfig,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound)
    {
        Calls.Add($"get_mesh_programs pixelActive={pixelActive}");
        MeshPrimitiveType = userConfig.PrimitiveType;
        MeshUserConfig = userConfig;
        MeshDepthBound = depthBound;
        return Graphics;
    }

    public ComputeProgram Compute { get; set; } = RenderExecutorFixtures.ComputeProgram();

    // ResolveComputeProgramAhead: what it hands back (Compute unless refused), run before it returns.
    internal ComputePrefetchRefusal AheadRefusal { get; set; }

    internal Action? BeforeComputeAhead { get; set; }

    public int ComputeAheadResolutions;

    public ComputeProgram? ResolveComputeProgramAhead(RegisterBanks banks, uint dispatchInitiator, uint dimensionX, uint dimensionY,
        uint dimensionZ, bool indirect, out ComputePrefetchRefusal refusal)
    {
        BeforeComputeAhead?.Invoke();
        Interlocked.Increment(ref ComputeAheadResolutions);
        refusal = AheadRefusal;
        return refusal == ComputePrefetchRefusal.None ? Compute : null;
    }

    // TryStartComputePipelineAhead: the programs a resolving thread started compiles for, with the thread each started on.
    public List<(ulong ProgramId, int Thread)> ComputeStartsAhead { get; } = new();

    public bool TryStartComputePipelineAhead(ComputeInputInfo input, ShaderProgram program)
    {
        lock (ComputeStartsAhead)
        {
            ComputeStartsAhead.Add((program.Id, Environment.CurrentManagedThreadId));
        }

        return true;
    }

    public List<string> Calls { get; } = new();

    public List<(VertexStageRegisters Vertex, ContextRegisters Context, UserConfigRegisters UserConfig,
        TargetlessDrawArguments Draw, DrawIndexedArguments? OriginalIndirect)> UnsupportedGraphics { get; } = new();

    public void RecordUnsupportedGraphics(VertexStageRegisters vertex, ContextRegisters context,
        UserConfigRegisters userConfig, in TargetlessDrawArguments draw,
        DrawIndexedArguments? originalIndirectIndexedDraw = null) =>
        UnsupportedGraphics.Add((vertex, context, userConfig, draw, originalIndirectIndexedDraw));

    // Runs inside a pipeline lookup.
    public Action? OnCreateGraphics { get; set; }

    public PipelineHandle GraphicsHandle { get; set; } = new(0xA1, 0xB1, false);

    public List<RenderingState> PipelineRenderings { get; } = new();

    public List<(GpuPrimitiveTopology Topology, bool Restart, bool PixelActive)> PipelineRequests { get; } = new();

    public bool LastDispatchThreadDimensions { get; private set; }

    public List<ColorComponentMap[]> ExportMappings { get; } = new();

    // Resolver shards (IShaderPipelineProvider.ResolveShardCount); ShardOf routes a job (shard 0 without it).
    public int ResolveShardCount { get; set; } = 1;

    internal Func<RegisterBanks, bool, int>? ShardOf { get; set; }

    public int ResolveShardOf(RegisterBanks banks, bool compute) => ShardOf?.Invoke(banks, compute) ?? 0;

    public GraphicsPrograms GetGraphicsPrograms(
        RegisterBanks banks,
        ReadOnlySpan<ColorComponentMap> targetExportMapping,
        bool pixelActive,
        bool depthBound,
        bool depthAspectBound,
        bool stencilAspectBound,
        bool triangleList,
        int startInstanceUserData)
    {
        BeforeGraphicsResolve?.Invoke(banks.Shader.Vertex);
        // Resolver shards call in from several threads at once.
        lock (Calls)
        {
            Calls.Add($"get_graphics_programs pixelActive={pixelActive}");
            ExportMappings.Add(targetExportMapping.ToArray());
        }

        return !pixelActive && GraphicsWithoutPixel is { } withoutPixel ? withoutPixel : Graphics;
    }

    public PipelineHandle CreateGraphicsPipeline(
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
        ShaderProgram pixelProgram)
    {
        Calls.Add($"create_graphics_pipeline colors={colors.Length} depth={depth.HasTarget} topology={topology} restart={primitiveRestartEnabled}");
        DisableBlendingRequests.Add(disableBlending);
        PipelineRenderings.Add(rendering);
        PipelineRequests.Add((topology, primitiveRestartEnabled, pixelInput is not null));
        AskedPipelines.Add(Describe(colors, in depth, pixelInput, in rendering, topology, primitiveRestartEnabled, disableBlending,
            vertexProgram, pixelProgram));
        OnCreateGraphics?.Invoke();
        return GraphicsHandle;
    }

    // Everything of a pipeline request that reaches the pipeline key and is not read from the context registers: what draws
    // asked for, and what was started ahead of them.
    public List<string> AskedPipelines { get; } = new();

    public List<(string Pipeline, int Distance)> AheadPipelines { get; } = new();

    private static string Describe(ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth, PixelInputInfo? pixelInput,
        in RenderingState rendering, GpuPrimitiveTopology topology, bool restart, bool disableBlending, ShaderProgram vertex, ShaderProgram pixel)
    {
        var targets = string.Join(",", colors.ToArray().Select(color => $"{color.Slot}:{color.Resolution.AttachmentFormat}"));
        var attachments = new List<string>();
        for (var index = 0; index < rendering.ColorAttachmentCount; index++)
        {
            attachments.Add($"{rendering.ColorAttachments[index].Format}");
        }

        ref readonly var plane = ref rendering.DepthStencilAttachment;
        return $"colors=[{targets}] attachments=[{string.Join(",", attachments)}] depth={depth.HasTarget} " +
            $"depth_format={(depth.HasTarget ? plane.Format : default)} planes={plane.HasDepth}/{plane.HasStencil} " +
            $"samples={rendering.Samples}/{rendering.ColorSamples}/{rendering.SubstitutedColorSamples} " +
            $"topology={topology} restart={restart} blend_off={disableBlending} vs={vertex.Id:X} ps={(pixelInput is null ? 0 : pixel.Id):X}";
    }

    public PipelineAheadResult StartGraphicsPipelineAhead(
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
        int distance)
    {
        AheadPipelines.Add((Describe(colors, in depth, pixelInput, in rendering, topology, primitiveRestartEnabled, disableBlending,
            vertexProgram, pixelProgram), distance));
        return PipelineAheadResult.Started;
    }

    public List<(ulong Program, int Distance)> AheadComputePipelines { get; } = new();

    // What is known of a queued dispatch's pipeline; null starts it.
    public PipelineAheadResult? KnownCompute { get; set; }

    public PipelineAheadResult? KnownComputePipeline(ShaderProgram program, int distance) => KnownCompute;

    public PipelineAheadResult StartComputePipelineAhead(ComputeInputInfo input, ShaderProgram program, int distance)
    {
        AheadComputePipelines.Add((program.Id, distance));
        return PipelineAheadResult.Started;
    }

    public List<bool> DisableBlendingRequests { get; } = new();

    // How many left-out-able graphics requests report "still compiling" before one is handed over.
    public int PendingGraphicsCompiles { get; set; }

    public bool TryCreateGraphicsPipeline(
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
        Calls.Add("try_create_graphics_pipeline");
        handle = default;
        if (PendingGraphicsCompiles > 0)
        {
            PendingGraphicsCompiles--;
            return false;
        }

        handle = CreateGraphicsPipeline(colors, in depth, vertexInput, pixelInput, context, in rendering, topology,
            primitiveRestartEnabled, disableBlending, vertexProgram, pixelProgram);
        return true;
    }

    // The retries the executor handed over, and whether the provider takes their kept program
    // back (standing in for ShaderPipelineCache, whose own tests check when it may).
    public List<ComputeProgramRetry> ComputeRetries { get; } = new();

    public bool ReuseRetries { get; set; }

    public ComputeProgram GetComputeProgram(ComputeStageRegisters compute, ShaderInterfaceRegisters shaderInterface, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ, ComputeProgramRetry retry)
    {
        ComputeRetries.Add(retry);
        if (ReuseRetries && retry.Program is { } kept)
        {
            retry.Reused = true;
            return kept;
        }

        retry.Reset();
        var prepared = GetComputeProgram(compute, shaderInterface, dispatchInitiator, dimensionX, dimensionY, dimensionZ);
        retry.Program = prepared;
        return prepared;
    }

    public (uint X, uint Y, uint Z) LastDispatchDimensions { get; private set; }

    public ComputeProgram GetComputeProgram(ComputeStageRegisters compute, ShaderInterfaceRegisters shaderInterface, uint dispatchInitiator, uint dimensionX, uint dimensionY, uint dimensionZ)
    {
        var dispatchThreadDimensions = (dispatchInitiator & (1u << 5)) != 0;
        Calls.Add($"get_compute_program threadDimensions={dispatchThreadDimensions}");
        LastDispatchThreadDimensions = dispatchThreadDimensions;
        LastDispatchDimensions = (dimensionX, dimensionY, dimensionZ);
        if (dispatchThreadDimensions)
        {
            Compute.Input.DispatchThreadsX = dimensionX;
            Compute.Input.DispatchThreadsY = dimensionY;
            Compute.Input.DispatchThreadsZ = dimensionZ;
        }

        return Compute;
    }

    public PipelineHandle CreateComputePipeline(ComputeInputInfo input, ShaderProgram program)
    {
        Calls.Add("create_compute_pipeline");
        return new PipelineHandle(0xC1, 0xD1, false);
    }

    public Task? PendingComputeCompletion { get; set; }
    public Action? CompletionRequested { get; set; }
    public int ComputePipelineAttempts { get; private set; }

    // Called with the number of each ask for a compute pipeline, as it is asked.
    public Action<int>? ComputePipelineAsked { get; set; }

    public Task? GetComputePipelineCompletion(ShaderProgram program)
    {
        CompletionRequested?.Invoke();
        return PendingComputeCompletion;
    }

    public HashSet<ulong> SlowLinkedPrograms { get; } = [];
    public List<(ulong Hash, bool Slow)> RecordedLinkedCompiles { get; } = [];

    public bool IsSlowLinkedCompile(ulong hash) => SlowLinkedPrograms.Contains(hash);

    public void RecordLinkedCompile(ulong hash, bool slow, long milliseconds) => RecordedLinkedCompiles.Add((hash, slow));

    public int ComputePipelineStarts { get; private set; }

    // Starts the compile as an asynchronous provider does: the attempt leaves it pending while PendingComputeCompletion runs.
    public void StartComputePipeline(ComputeInputInfo input, ShaderProgram program)
    {
        ComputePipelineStarts++;
        TryCreateComputePipeline(input, program, out _);
    }

    public bool TryCreateComputePipeline(ComputeInputInfo input, ShaderProgram program, out PipelineHandle handle)
    {
        ComputePipelineAttempts++;
        ComputePipelineAsked?.Invoke(ComputePipelineAttempts);
        if (PendingComputeCompletion is { } completion &&
            (ComputePipelineAttempts == 1 || !completion.IsCompletedSuccessfully))
        {
            handle = default;
            return false;
        }
        handle = CreateComputePipeline(input, program);
        return true;
    }
}

// Register banks and programs for a draw that renders into one 64x64 color target.
internal static class RenderExecutorFixtures
{
    public const ulong ColorBase = RecordingRenderHost.MemoryBase;
    public const ulong SecondColorBase = RecordingRenderHost.MemoryBase + 0x10_0000;
    public const ulong DepthBase = RecordingRenderHost.MemoryBase + 0x20_0000;
    public const ulong StencilBase = RecordingRenderHost.MemoryBase + 0x30_0000;
    public const ulong VertexBase = RecordingRenderHost.MemoryBase + 0x40_0000;
    public const ulong IndexBase = RecordingRenderHost.MemoryBase + 0x50_0000;
    public const ulong VertexShader = 0x2_0000_0000;
    public const ulong PixelShader = 0x2_0001_0000;
    public const ulong ComputeShader = 0x2_0002_0000;
    public const uint PrimitiveTriangleList = 4;
    public const uint PrimitiveTriangleStrip = 6;
    public const uint PrimitiveRectangleList = 7;

    private static Exception Fatal(string message) => new RenderExecutorFatalException(message);

    public static RegisterBanks Banks(uint primitiveType = PrimitiveTriangleList, bool withDepth = false, bool withPixel = true)
    {
        var banks = new RegisterBanks(Fatal);
        var context = banks.Context;
        context.ColorTargets[0] = RegisterWords.Color(ColorBase, 64, 64);
        context.RenderTargetMask = 0xF;
        context.ShaderInterface.ColorShaderMask = 0xF;
        context.ScreenViewport.Primary = new ViewportRegisters { XScale = 32, XOffset = 32, YScale = -32, YOffset = 32, ZScale = 0.5f, ZOffset = 0.5f, MaxDepth = 1 };
        if (withDepth)
        {
            context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64);
        }

        banks.Shader.Vertex.ExportAddress = VertexShader;
        banks.Shader.Pixel.Address = withPixel ? PixelShader : 0;
        banks.Shader.Compute.Address = ComputeShader;
        banks.Shader.Compute.ThreadsX = 64;
        banks.Shader.Compute.ThreadsY = 1;
        banks.Shader.Compute.ThreadsZ = 1;
        banks.UserConfig.PrimitiveType = primitiveType;
        return banks;
    }

    public static ShaderProgramInfo Program(ShaderStageKind stage, BufferResourceInfo[]? buffers = null, ImageResourceInfo[]? images = null, uint userDataBase = 0, bool usesDeviceAddresses = false, bool writesDeviceAddresses = false, bool exclusiveOr = false, int vertexOffsetScalar = ShaderProgramInfo.NoScalarRegister, int instanceOffsetScalar = ShaderProgramInfo.NoScalarRegister, uint parameterExportMask = 1, uint? constantStore = null, SharpEmu.ShaderCompiler.Resources.BindingLayout? bindings = null) =>
        new()
        {
            Stage = stage,
            Hash = 0x1234_5678_9ABC_DEF0,
            UserDataBase = userDataBase,
            ParameterExportMask = parameterExportMask,
            Buffers = buffers ?? [],
            Images = images ?? [],
            Bindings = bindings,
            UsesDeviceAddresses = usesDeviceAddresses,
            WritesDeviceAddresses = writesDeviceAddresses,
            HasBitwiseExclusiveOr = exclusiveOr,
            VertexOffsetScalarRegister = vertexOffsetScalar,
            InstanceOffsetScalarRegister = instanceOffsetScalar,
            ConstantStoreValue = constantStore,
        };

    public static ShaderStageResources Stage(ShaderProgramInfo program, uint[][]? buffers = null, uint[]? userData = null) =>
        new(program, new ResourceSnapshot { Buffers = buffers ?? [], UserData = userData ?? [] });

    public static GraphicsPrograms Programs(VertexInputBuffer[]? vertexBuffers = null, bool fetchEmbedded = false, ShaderStageResources? vertexStage = null, ShaderStageResources? pixelStage = null, uint pixelInputs = 1, VertexPositionStream? positionStream = null, SolidColorClear? solidClear = null) =>
        new()
        {
            Vertex = new ShaderProgram(0x11),
            Pixel = new ShaderProgram(0x22),
            VertexInput = new VertexInputInfo
            {
                Buffers = vertexBuffers ?? [],
                FetchEmbedded = fetchEmbedded,
                Stage = vertexStage ?? Stage(Program(ShaderStageKind.Vertex)),
            },
            PixelInput = new PixelInputInfo { InputCount = pixelInputs, Stage = pixelStage ?? Stage(Program(ShaderStageKind.Pixel)) },
            PositionStream = positionStream,
            SolidClear = solidClear,
        };

    public static uint[] BufferDescriptor(ulong address, uint stride, uint records, uint format = BufferDescriptorWords.Format32x4UInt, bool swizzle = false, uint indexStride = 0, bool addThreadId = false) =>
    [
        (uint)address,
        (uint)((address >> 32) & 0xFFFF) | (stride << 16) | (swizzle ? 1u << 31 : 0),
        records,
        4 | (format << 12) | (indexStride << 21) | (addThreadId ? 1u << 23 : 0),
    ];

    public static ComputeProgram ComputeProgram(ShaderStageResources? stage = null, bool threadDimensions = false, uint threadsX = 64, uint threadsY = 1, uint threadsZ = 1) =>
        new()
        {
            Program = new ShaderProgram(0x33),
            Input = new ComputeInputInfo
            {
                ThreadsX = threadsX,
                ThreadsY = threadsY,
                ThreadsZ = threadsZ,
                DispatchThreadDimensions = threadDimensions,
                GroupIdX = true,
                ThreadIdCount = 1,
                WaveSize = 64,
                Stage = stage ?? Stage(Program(ShaderStageKind.Compute)),
            },
        };

    public static DrawIndexedArguments Indexed(uint count, uint instances = 1, uint indexType = 0, int baseVertex = 0, uint firstInstance = 0, DrawOffsetSource source = DrawOffsetSource.Packet, ulong indexAddress = IndexBase) =>
        new(0, 0, count, indexAddress, indexType, instances, baseVertex, firstInstance, source);

    public static DrawAutoArguments Auto(uint count, uint instances = 1, uint firstVertex = 0, uint firstInstance = 0, DrawOffsetSource source = DrawOffsetSource.Packet) =>
        new(0, 0, count, instances, firstVertex, firstInstance, source);
}

// Check register-derived inputs while preserving the draw mode supplied by the packet.
internal sealed class InputsCheckingPrefetch(IRenderHost host) : IProgramPrefetch
{
    public List<string> Mismatches { get; } = new();

    public int Checks { get; private set; }

    public bool TryTakeGraphics(RegisterBanks banks, in GraphicsProgramInputs inputs, out GraphicsPrograms programs, DrawTakePath path = DrawTakePath.Other)
    {
        Checks++;
        var expected = RenderExecutor.ProgramInputsOf(banks, host.FormatSupport, host.Fatal, inputs.Indexed, inputs.StartInstanceUserData);
        if (!expected.Equals(inputs))
        {
            Mismatches.Add(
                $"draw pixelActive={inputs.PixelActive}/{expected.PixelActive} depthBound={inputs.DepthBound}/{expected.DepthBound} " +
                $"mapping=[{Describe(inputs.Mapping)}]/[{Describe(expected.Mapping)}]");
        }

        programs = null!;
        return false;
    }

    private static string Describe(ReadOnlySpan<ColorComponentMap> mapping) =>
        string.Join(",", mapping.ToArray().Select(map => map.Packed));
}
